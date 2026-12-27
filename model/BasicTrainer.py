import torch
import os
import time
import copy
import numpy as np
from lib.logger import get_logger
from lib.metrics import All_Metrics
from tqdm import tqdm
from lib.data_process import get_key_from_value
from analysis.compare import Acc


class Trainer(object):
    def __init__(self, model, loss, optimizer, train_dataloader, val_dataloader, test_dataloader, scaler_dict,
                 args, scheduler):
        super(Trainer, self).__init__()
        self.model = model
        self.args = args
        self.loss = loss
        self.optimizer = optimizer
        self.num_nodes_dict = args.num_nodes_dict
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.scaler_dict = scaler_dict
        self.scheduler = scheduler
        self.batch_seen = 0
        self.best_path = os.path.join(self.args.log_dir, self.args.save_pretrain_path)
        self.loss_figure_path = os.path.join(self.args.log_dir, 'loss.png')
        # log
        if os.path.isdir(args.log_dir) == False and not args.debug:
            os.makedirs(args.log_dir, exist_ok=True)
        self.logger = get_logger(args.log_dir, name=args.model, debug=args.debug)
        self.logger.info('Experiment log path in: {}'.format(args.log_dir))

    def multi_train(self):
        best_model = None
        best_loss = float('inf')
        not_improved_count = 0
        # train_loss_list = []
        val_loss_list = []

        for epoch in tqdm(range(self.args.epochs)):
            # Train
            # start_time = time.time()
            train_epoch_loss = self.multi_train_eps()
            # training_time = time.time() - start_time

            if train_epoch_loss > 1e6:
                self.logger.warning('Gradient explosion detected. Ending...')
                break

            if self.args.mode != 'pretrain' and self.args.val_ratio > 0:
                # Val
                val_epoch_loss = self.multi_val_epoch(epoch)
                # Best state and early stop epoch
                val_loss_list.append(val_epoch_loss)
                if val_epoch_loss < best_loss:
                    best_loss = val_epoch_loss
                    not_improved_count = 0
                    best_state = True
                else:
                    not_improved_count += 1
                    best_state = False

                # early stop
                if self.args.early_stop:
                    if not_improved_count == self.args.early_stop_patience:
                        self.logger.info("Validation performance didn\'t improve for {} epochs. "
                                         "Training stops.".format(self.args.early_stop_patience))
                        break

                # save the best state
                if best_state == True:
                    # self.test(self.model, self.args, self.scaler_dict, self.test_dataloader, self.logger)
                    best_model = copy.deepcopy(self.model.state_dict())
                    if self.args.save_model:
                        # benchmark: the best-validation model is the one tested; keep it in model_weights/<Model>/
                        os.makedirs(os.path.dirname(self.best_path), exist_ok=True)
                        torch.save(best_model, self.best_path)
                        self.logger.info('Current best model saved to {}'.format(self.best_path))
        # test
        if self.args.mode != 'pretrain' and self.args.val_ratio > 0:
            self.model.load_state_dict(best_model)
            self.test(self.model, self.args, self.scaler_dict, self.test_dataloader, self.logger)
        print("Pre-train finish.")


    def multi_train_eps(self):
        self.model.train()
        total_loss = 0
        step = 0
        for inputs, targets in self.train_dataloader:
            inputs, targets = inputs.squeeze(0).to(self.args.device), targets.squeeze(0).to(self.args.device)
            select_dataset = get_key_from_value(self.num_nodes_dict, inputs.shape[2])
            out = self.model(inputs, targets, select_dataset, batch_seen=None)
            self.optimizer.zero_grad()
            loss_pred = self.loss(out, targets[..., :self.args.output_dim], self.scaler_dict[select_dataset])
            loss = loss_pred
            loss.backward()

            # add max grad clipping
            if self.args.grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            self.optimizer.step()

            # learning rate decay
            if self.args.lr_decay:
                self.scheduler.step()
            total_loss += loss.item()
            step += 1
            if step % self.args.log_step == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(
                    "step:  " + str(step) + "  train loss is:  " + str(total_loss / step) + "  current_lr is:  " + str(
                        current_lr))
            # periodic snapshot only when there is no validation set to pick the best model (pretraining)
            if step % self.args.save_step == 0 and self.args.debug and self.args.save_model \
                    and not (self.args.mode != 'pretrain' and self.args.val_ratio > 0):
                best_model = copy.deepcopy(self.model.state_dict())
                torch.save(best_model, self.best_path)
                self.logger.info("Saving current best model to " + self.best_path)
        train_loss = total_loss / len(self.train_dataloader)
        return train_loss

    def multi_val_epoch(self, epoch):
        self.model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for inputs, targets in self.val_dataloader:
                inputs, targets = inputs.squeeze(0).to(self.args.device), targets.squeeze(0).to(self.args.device)
                select_dataset = get_key_from_value(self.num_nodes_dict, inputs.shape[2])
                out = self.model(inputs, targets, select_dataset, batch_seen=None)
                loss_pred = self.loss(out, targets[..., 0:self.args.output_dim], self.scaler_dict[select_dataset])
                if not torch.isnan(loss_pred):
                    total_val_loss += loss_pred.item()
                val_loss = total_val_loss / len(self.val_dataloader)
        self.logger.info('**********Val Epoch {}: average Loss: {:.6f}'.format(epoch, val_loss))
        return val_loss

    @staticmethod
    def test(model, args, scaler_dict, test_dataloader, logger, path=None):
        if path != None:
            if torch.cuda.device_count() > 1:
                model.load_state_dict(torch.load(path))
            else:
                model_weights = {k.replace('module.', ''): v for k, v in torch.load(path).items()}
                model.load_state_dict(model_weights)
            model.to(args.device)
        model.eval()

        with torch.no_grad():
            mae = 0
            rmse = 0
            mape = 0
            total_count = 0
            total_mape_count = 0
            total_batch = 0
            all_preds, all_trues = [], []   # benchmark: keep every test window's prediction
            for inputs, targets in test_dataloader:
                inputs, targets = inputs.squeeze(0).to(args.device), targets.squeeze(0).to(args.device)
                select_dataset = get_key_from_value(args.num_nodes_dict, inputs.shape[2])
                output = model(inputs, targets, select_dataset, batch_seen=None)
                if args.real_value == False:
                    output = scaler_dict[select_dataset].inverse_transform(output)
                    y_lbl = scaler_dict[select_dataset].inverse_transform(targets[..., :args.output_dim])
                else:
                    y_lbl = targets[..., :args.output_dim]
                all_preds.append(output[..., 0].float().cpu().numpy())
                all_trues.append(y_lbl[..., 0].float().cpu().numpy())
                batch_mae, batch_rmse, batch_mape, batch_mse, corr, mae_count, rmse_count, mse_count, mape_count = \
                    All_Metrics(output, y_lbl, args.mae_thresh, args.mape_thresh)
                mae += batch_mae * mae_count
                rmse += batch_mse * rmse_count
                mape += batch_mape * mape_count
                total_count += mae_count
                total_mape_count += mape_count
                total_batch += len(y_lbl)
                if args.model == 'OpenCity':
                    print(total_batch, batch_mae, batch_rmse, batch_mape, total_count, total_mape_count)
        mae /= total_count
        rmse = (rmse / total_count) ** 0.5
        mape /= total_mape_count
        print('last batch', output.shape, y_lbl.shape)
        median_ae, geometric_ae = median_and_geometric_mae(all_preds, all_trues, args.mae_thresh)
        print('windows: {} | points: {} (MAPE: {}) | Mean MAE: {:.3f} | Median MAE: {:.3f} | Geometric MAE: {:.3f}'.format(
            total_batch, total_count, total_mape_count, mae, median_ae, geometric_ae))

        logger.info("Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%, CORR:{:.4f}".format(
            mae, rmse, mape * 100, corr))
        save_predictions(args, all_preds, all_trues,
                         {'MAE': float(mae), 'RMSE': float(rmse), 'MAPE': float(mape)}, logger)


def median_and_geometric_mae(preds, trues, mae_thresh):
    """Median and geometric mean of the absolute errors, from float16 predictions as in analysis/compare.py."""
    acc, abs_err = Acc(), []
    for p, t in zip(preds, trues):
        p = p.astype(np.float16)
        acc.add(p, t, mae_thresh, mae_thresh)
        abs_err.append(np.abs(p.astype(np.float32) - t)[t > mae_thresh])
    return float(np.median(np.concatenate(abs_err))), float(acc.gmae())


def save_predictions(args, preds, trues, metrics, logger):
    """Benchmark: save every test window's prediction (real units, float16) and, once per split, the ground truth.

    results/<dataset>/<run_name>/predictions.npy           : [num_windows, pred_len, num_nodes] float16
    results/<dataset>/test_targets/his<h>_pred<p>_val<v>_test<t>.npy : the same shape, float32, shared by every run
        with that split (meta.json "targets_file" points to it). If a run's targets differ from the shared file,
        they are saved as <run_name>/targets.npy instead.
    Window i is the i-th test window in time order (its targets start i steps after the first target).
    """
    import json
    if len(args.dataset_use) != 1:
        logger.info('Predictions are saved only for single-dataset runs; skipped.')
        return
    run_name = args.run_name or (args.model if args.mode == 'ori' else
                                 '{}-{}-{}'.format(args.model, args.mode,
                                                   os.path.splitext(os.path.basename(args.load_pretrain_path))[0]))
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.log_dir)))   # log_dir = <repo>/model_weights/<model>
    out_dir = os.path.join(repo_dir, 'results', args.dataset_use[0], run_name)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'predictions.npy'), np.concatenate(preds).astype(np.float16))
    targets_file = save_targets_once(np.concatenate(trues).astype(np.float32), args, out_dir, logger)
    meta = {'run_name': run_name, 'model': args.model, 'mode': args.mode, 'dataset': args.dataset_use[0],
            'his': args.his, 'pred': args.pred, 'val_ratio': args.val_ratio, 'test_ratio': args.test_ratio,
            'epochs': args.epochs, 'batch_size': args.batch_size, 'seed': args.seed,
            'load_pretrain_path': args.load_pretrain_path if args.mode != 'ori' else None,
            'mae_thresh': args.mae_thresh, 'mape_thresh': args.mape_thresh,
            'targets_file': targets_file, 'predictions_dtype': 'float16',
            'average_horizon_metrics': metrics, 'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info('Saved test predictions to {}'.format(out_dir))


def save_targets_once(targets, args, out_dir, logger):
    """Write the test targets once per dataset + split; return the path relative to results/<dataset>/."""
    res_dir = os.path.dirname(out_dir)
    key = 'his{}_pred{}_val{}_test{}'.format(args.his, args.pred, args.val_ratio, args.test_ratio)
    shared = os.path.join(res_dir, 'test_targets', key + '.npy')
    os.makedirs(os.path.dirname(shared), exist_ok=True)
    if not os.path.isfile(shared):
        np.save(shared, targets)
        logger.info('Saved shared test targets to {}'.format(shared))
        return os.path.relpath(shared, res_dir)
    ref = np.load(shared, mmap_mode='r')
    if ref.shape == targets.shape and np.allclose(ref[::97], targets[::97], atol=1e-3):
        return os.path.relpath(shared, res_dir)
    logger.warning('Test targets differ from {}; saving them with this run instead'.format(shared))
    own = os.path.join(out_dir, 'targets.npy')
    np.save(own, targets)
    return os.path.relpath(own, res_dir)
