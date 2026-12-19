import configparser


def parse_args(dataset_use, num_nodes_dict, parser):
    config = configparser.ConfigParser()
    config.read('../conf/Chronos/Chronos.conf')

    parser.add_argument('--num_nodes', type=int, default=num_nodes_dict[dataset_use[0]])
    parser.add_argument('--input_window', type=int, default=config['data']['input_window'])
    parser.add_argument('--output_window', type=int, default=config['data']['output_window'])
    parser.add_argument('--chronos_model', type=str, default=config['model']['chronos_model'])
    parser.add_argument('--chronos_multivariate', type=eval, default=config['model']['chronos_multivariate'])
    parser.add_argument('--chronos_batch_series', type=int, default=config['model']['chronos_batch_series'])
    parser.add_argument('--chronos_bf16', type=eval, default=config['model']['chronos_bf16'])
    parser.add_argument('--zero_as_missing', type=eval, default=config['model']['zero_as_missing'])
    parser.add_argument('--seed', type=int, default=config['train']['seed'])
    parser.add_argument('--seed_mode', type=eval, default=config['train']['seed_mode'])
    parser.add_argument('--xavier', type=eval, default=config['train']['xavier'])
    parser.add_argument('--loss_func', type=str, default=config['train']['loss_func'])
    args, _ = parser.parse_known_args()
    return args
