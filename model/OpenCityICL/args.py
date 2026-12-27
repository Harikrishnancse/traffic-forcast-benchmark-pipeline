import configparser

import torch

from lib.data_process import load_st_dataset
from model.OpenCity.args import parse_args as parse_opencity_args


def parse_args(parser, args_base):
    if args_base.mode != 'test':
        raise ValueError('OpenCityICL has nothing to train: use -mode test')
    if len(args_base.dataset_use) != 1:
        raise ValueError('OpenCityICL works on one dataset per run')
    if torch.cuda.device_count() > 1:
        raise ValueError('OpenCityICL needs a single GPU: set CUDA_VISIBLE_DEVICES')

    config = configparser.ConfigParser()
    config.read('../conf/OpenCityICL/OpenCityICL.conf')
    c = config['icl']
    parser.add_argument('--icl_memory', type=str, default=c['icl_memory'], choices=['static', 'rolling'])
    parser.add_argument('--icl_stride', type=int, default=c['icl_stride'])
    parser.add_argument('--icl_key_block', type=int, default=c['icl_key_block'])
    parser.add_argument('--icl_k', type=eval, default=c['icl_k'])
    parser.add_argument('--icl_tau', type=eval, default=c['icl_tau'])
    parser.add_argument('--icl_alpha', type=eval, default=c['icl_alpha'])
    args = parse_opencity_args(parser, args_base)

    # full series [T, N, value + time of day + day of week] in real units, to build the memory
    args.icl_series = load_st_dataset(args_base.dataset_use[0], args_base)
    args.icl_interval = args_base.interval
    args.icl_mae_thresh = args_base.mae_thresh
    return args
