import configparser

from lib.graph_utils import load_adjacency, neighbour_mask


def parse_args(dataset_use, num_nodes_dict, parser):
    config = configparser.ConfigParser()
    config.read('../conf/CustomGNN/CustomGNN.conf')

    parser.add_argument('--num_nodes', type=int, default=num_nodes_dict[dataset_use[0]])
    parser.add_argument('--input_window', type=int, default=config['data']['input_window'])
    parser.add_argument('--output_window', type=int, default=config['data']['output_window'])
    parser.add_argument('--patch_len', type=int, default=config['model']['patch_len'])
    parser.add_argument('--hidden_dim', type=int, default=config['model']['hidden_dim'])
    parser.add_argument('--num_heads', type=int, default=config['model']['num_heads'])
    parser.add_argument('--num_layers', type=int, default=config['model']['num_layers'])
    parser.add_argument('--hops', type=int, default=config['model']['hops'])
    parser.add_argument('--adp_dim', type=int, default=config['model']['adp_dim'])
    parser.add_argument('--head_dim', type=int, default=config['model']['head_dim'])
    parser.add_argument('--dropout', type=float, default=config['model']['dropout'])
    parser.add_argument('--seed', type=int, default=config['train']['seed'])
    parser.add_argument('--seed_mode', type=eval, default=config['train']['seed_mode'])
    parser.add_argument('--xavier', type=eval, default=config['train']['xavier'])
    parser.add_argument('--loss_func', type=str, default=config['train']['loss_func'])
    args, _ = parser.parse_known_args()

    A = load_adjacency(dataset_use[0], args.num_nodes)
    args.neighbour_mask = neighbour_mask(A, hops=args.hops)
    return args
