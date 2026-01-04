from .main_model import *
from copy import deepcopy
from parameters import args
from argparse import Namespace


class PPO:
    def __init__(self, config):
        self.policy = DANIEL(config)
        self.policy.load_state_dict(torch.load(config.model_path, map_location= config.device))
        self.policy_old = deepcopy(self.policy)
        self.policy_old.load_state_dict(self.policy.state_dict())

def PPO_initialize():
    config = Namespace()
    config.device = args.device
    config.fea_j_input_dim = 10
    config.fea_m_input_dim = 8
    config.num_heads_OAB = [4, 4]
    config.num_heads_MAB = [4, 4]
    config.layer_fea_output_dim = [32, 8]
    config.dropout_prob = 0.0
    config.num_mlp_layers_actor = 3
    config.hidden_dim_actor = 64
    config.num_mlp_layers_critic = 3
    config.hidden_dim_critic = 64
    config.model_path = './checkpoints/daniel/10x5+mix.pth'

    ppo = PPO(config=config)
    return ppo
