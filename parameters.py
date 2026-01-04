"""
Unified configuration for L2S-FJSP project
"""
import argparse


def get_parser():
    parser = argparse.ArgumentParser(description='L2S-FJSP')

    # =========================
    # Environment Parameters
    # =========================
    env_group = parser.add_argument_group('Environment')
    env_group.add_argument('--n_jobs', type=int, default=10, help='Number of jobs')
    env_group.add_argument('--n_machines', type=int, default=5, help='Number of machines')
    env_group.add_argument('--pt_low', type=int, default=1, help='Processing time lower bound')
    env_group.add_argument('--pt_high', type=int, default=99, help='Processing time upper bound')
    env_group.add_argument('--op_per_job', type=int, default=0, help='Operations per job (0 = equal to n_machines)')
    env_group.add_argument('--reward_type', type=str, default='yaoxin', choices=['yaoxin', 'consecutive'], help='Reward function type')
    env_group.add_argument('--gamma', type=float, default=1.0, help='Discount factor')
    env_group.add_argument('--tabu', type=bool, default=False, help='Enable tabu list')
    env_group.add_argument('--init_method', type=str, default='DANIEL', choices=['DANIEL', 'RANDOM', 'SPT', 'FIFO', 'MWKR'],
                           help='Select initialization method')
    env_group.add_argument('--seed_train', type=int, default=300, help='Random seed for training')
    env_group.add_argument('--seed_test', type=int, default=50, help='Random seed for testing')

    # =========================
    # Model Architecture
    # =========================
    model_group = parser.add_argument_group('Model Architecture')
    model_group.add_argument('--in_x_dim', type=int, default=9,
                            help='Raw operation feature dimension')
    model_group.add_argument('--in_y_dim', type=int, default=4,
                            help='Raw machine feature dimension')
    model_group.add_argument('--hidden_dim', type=int, default=64, help='Hidden dimension')
    model_group.add_argument('--embedding_layers', type=int, default=4,
                            help='Number of embedding layers')
    model_group.add_argument('--policy_layers', type=int, default=4,
                            help='Number of policy layers')
    model_group.add_argument('--critic_layers', type=int, default=3,
                            help='Number of critic layers')
    model_group.add_argument('--num_heads', type=int, default=1,
                            help='Number of attention heads')
    model_group.add_argument('--dropout', type=float, default=0.0, help='Dropout rate')

    # =========================
    # Training Parameters
    # =========================
    train_group = parser.add_argument_group('Training')
    train_group.add_argument('--lr', type=float, default=5e-4, help='Learning rate')
    train_group.add_argument('--betas', type=float, nargs=2, default=[0.9, 0.999],
                            help='Adam beta parameters')
    train_group.add_argument('--eps_clip', type=float, default=0.2, help='PPO clipping parameter')
    train_group.add_argument('--k_epochs', type=int, default=3, help='PPO update epochs')
    train_group.add_argument('--adv_coeff', type=float, default=1.0,
                            help='Advantage coefficient')
    train_group.add_argument('--vf_coeff', type=float, default=0.5,
                            help='Value function loss coefficient')
    train_group.add_argument('--entropy_coeff', type=float, default=0.01,
                            help='Entropy regularization coefficient')

    train_group.add_argument('--n_step', type=int, default=10,
                            help='N-step return for advantage calculation')
    train_group.add_argument('--n_iterations', type=int, default=400,
                            help='Number of improvement iterations')
    train_group.add_argument('--batch_size', type=int, default=20, help='Training batch size')
    train_group.add_argument('--val_batch_size', type=int, default=16,
                            help='Validation batch size')
    train_group.add_argument('--val_data_scale', type=str, default='10x5+mix',
                             help='Validation data scale')
    train_group.add_argument('--total_episodes', type=int, default=20000,
                            help='Total training episodes')
    train_group.add_argument('--val_interval', type=int, default=5,
                            help='Validation interval (episodes)')
    train_group.add_argument('--data_refresh_interval', type=int, default=20,
                            help='Refresh training data every N episodes')

    train_group.add_argument('--n_processes', type=int, default=50,
                            help='Number of parallel action samples')
    train_group.add_argument('--device', type=str, default='cuda:0')

    # =========================
    # Memory Module
    # =========================
    memory_group = parser.add_argument_group('Memory Module')
    memory_group.add_argument('--memory_type', type=str, default='individual',
                              choices=['individual', 'shared'],
                              help='Aggregation method for similarity penalty')
    memory_group.add_argument('--memory_size', type=int, default=600,
                             help='Maximum memory size')
    memory_group.add_argument('--k', type=int, default=15,
                             help='K nearest neighbors for memory aggregation')
    memory_group.add_argument('--punishment', type=float, default=10.0,
                             help='Penalty coefficient for solution similarity')
    memory_group.add_argument('--punish_type', type=str, default='avg',
                             choices=['avg', 'max'],
                             help='Aggregation method for similarity penalty')

    # =========================
    # Data and Paths
    # =========================
    data_group = parser.add_argument_group('Data and Paths')
    data_group.add_argument('--dataset', type=str, default='SD2',
                           choices=['SD1', 'SD2', 'BenchData'],
                           help='Dataset type')
    data_group.add_argument('--data_scale', type=str, default=['10x5+mix'], choices=['Brandimarte', 'Hurink_edata'])
    data_group.add_argument('--model_dir', type=str, default='./checkpoints',
                           help='Directory to save/load models')
    data_group.add_argument('--log_dir', type=str, default='./logs',
                           help='Directory for logs')


    test_group = parser.add_argument_group('Testing')
    test_group.add_argument('--model_type', type=str, default='incumbent', help='Model type for testing')
    test_group.add_argument('--cover_flag', type=bool, default=True, help='Whether covering test results of the model')
    test_group.add_argument('--max_solve_time', type=int, default=1800, help='The maximum solving time of OR-Tools')
    test_group.add_argument('--rules_baseline_type', type=str, default='GD', help='Handcrafted-rules baseline for testing')
    return parser


def get_config():
    """Get configuration from command line arguments"""
    parser = get_parser()
    args = parser.parse_args()
    return args


# Make args accessible directly when importing this module
parser = get_parser()

try:
    args = parser.parse_args()
except SystemExit:
    args = parser.parse_args([])


if __name__ == '__main__':
    # Display default configuration
    args = get_config()
    print("Configuration:")
    print("-" * 50)
    for arg, value in sorted(vars(args).items()):
        print(f"{arg:25s}: {value}")
