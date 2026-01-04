"""
PPO Model for FJSP Local Search
"""
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.nn import Sequential, Linear, ReLU
from torch_geometric.nn import GINConv
from .gnn import HGATLayer, GATLayer
from torch_geometric.utils import add_self_loops

# ===========================
# Memory for PPO Training
# ===========================

class PPOMemory:
    """
    Stores trajectories for PPO training
    """
    def __init__(self):
        # PPO trajectory data
        self.logprobs = []           # Log probabilities of actions
        self.rewards = []            # Rewards
        self.is_terminals = []       # Terminal flags
        self.action_indexes = []     # Action indices

        # Graph state data
        self.x = []                  # Operation node features
        self.y = []                  # Machine node features
        self.edge_index_pc = []      # Precedence constraint edges
        self.edge_index_mc = []      # Machine constraint edges
        self.batch = []              # Batch indices
        self.mem_info = []           # Memory information (from history)
        self.feasible_actions = []   # Feasible action sets
        self.ope_mch_adj_matrix = [] # Operation-machine adjacency

    def clear_memory(self):
        """Clear all stored data"""
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.action_indexes[:]
        del self.x[:]
        del self.y[:]
        del self.edge_index_pc[:]
        del self.edge_index_mc[:]
        del self.batch[:]
        del self.mem_info[:]
        del self.feasible_actions[:]
        del self.ope_mch_adj_matrix[:]

class MLPCritic(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, output_dim):
        super(MLPCritic, self).__init__()

        self.linear_or_not = True  # default is linear model
        self.num_layers = num_layers

        if num_layers < 1:
            raise ValueError("number of layers should be positive!")
        elif num_layers == 1:
            # Linear model
            self.linear = nn.Linear(input_dim, output_dim)
        else:
            # Multi-layer model
            self.linear_or_not = False
            self.linears = torch.nn.ModuleList()
            '''
            self.batch_norms = torch.nn.ModuleList()
            '''

            self.linears.append(nn.Linear(input_dim, hidden_dim))
            for layer in range(num_layers - 2):
                self.linears.append(nn.Linear(hidden_dim, hidden_dim))
            self.linears.append(nn.Linear(hidden_dim, output_dim))
            '''
            for layer in range(num_layers - 1):
                self.batch_norms.append(nn.BatchNorm1d((hidden_dim)))
            '''

    def forward(self, x):
        if self.linear_or_not:
            # If linear model
            return self.linear(x)
        else:
            # If MLP
            h = x
            for layer in range(self.num_layers - 1):
                '''
                h = F.relu(self.batch_norms[layer](self.linears[layer](h)))
                '''
                h = torch.tanh(self.linears[layer](h))
                # h = F.relu(self.linears[layer](h))
            return self.linears[self.num_layers - 1](h)

# ===========================
# Main Network Architecture
# ===========================

class MHGNNScheduler(nn.Module):
    """
    Memory-enhance Heterogeneous Graph Neural Network for FJSP Scheduling
    """

    def __init__(self, in_x_dim, in_y_dim, hidden_dim,
                 embedding_layers=4, policy_layers=3, critic_layers=3,
                 num_heads=4, dropout=0.6):
        super(MHGNNScheduler, self).__init__()
        self.embedding_layers = embedding_layers
        self.policy_layers = policy_layers
        self.hidden_dim = hidden_dim
        self.in_x_dim = in_x_dim
        self.in_y_dim = in_y_dim

        # ===== Operation Node Embedding (GIN) =====
        self.operation_gin_layers = nn.ModuleList()

        # First GIN layer
        self.operation_gin_layers.append(GINConv(
            Sequential(
                Linear(in_x_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim)
            ),
            eps=0, train_eps=False, aggr='mean', flow="source_to_target"
        ))

        # Remaining GIN layers
        for _ in range(1, embedding_layers):
            self.operation_gin_layers.append(GINConv(
                Sequential(
                    Linear(hidden_dim, hidden_dim),
                    nn.BatchNorm1d(hidden_dim),
                    ReLU(),
                    Linear(hidden_dim, hidden_dim)
                ),
                eps=0, train_eps=False, aggr='mean', flow="source_to_target"
            ))

        # ===== Operation Node Embedding (GAT) =====
        self.operation_gat_layers = nn.ModuleList()

        # First GAT layer
        self.operation_gat_layers.append(
            GATLayer(in_x_dim, hidden_dim, dropout, concat=True, num_heads=num_heads)
        )

        # Middle GAT layers
        for _ in range(embedding_layers - 2):
            self.operation_gat_layers.append(
                GATLayer(num_heads * hidden_dim, hidden_dim, dropout, concat=True, num_heads=num_heads)
            )

        # Last GAT layer (average heads instead of concat)
        self.operation_gat_layers.append(
            GATLayer(num_heads * hidden_dim, hidden_dim, dropout, concat=False, num_heads=1)
        )

        # ===== Memory Information Embedding =====
        self.memory_linear = nn.Linear(3, hidden_dim)

        # ===== Machine Node Embedding (HGAT) =====
        self.machine_layers = nn.ModuleList()
        self.machine_layers.append(
            HGATLayer((in_x_dim, in_y_dim), hidden_dim, num_heads, dropout, dropout, activation=F.elu)
        )
        for _ in range(1, embedding_layers):
            self.machine_layers.append(
                HGATLayer((hidden_dim * 2, hidden_dim), hidden_dim, num_heads, dropout, dropout, activation=F.elu)
            )

        # ===== Critic Network =====
        self.critic = MLPCritic(critic_layers, hidden_dim * 4, hidden_dim, 1)

        # ===== Policy Network =====
        self.policy_mlp = nn.ModuleList()
        if policy_layers == 1:
            self.policy_mlp.append(Sequential(
                Linear(hidden_dim * 4, hidden_dim),
                nn.Tanh(),
                Linear(hidden_dim, hidden_dim)
            ))
        else:
            for layer_idx in range(policy_layers):
                if layer_idx == 0:
                    self.policy_mlp.append(Sequential(
                        Linear(hidden_dim * 4, hidden_dim),
                        nn.Tanh(),
                        Linear(hidden_dim, hidden_dim)
                    ))
                else:
                    self.policy_mlp.append(Sequential(
                        Linear(hidden_dim, hidden_dim),
                        nn.Tanh(),
                        Linear(hidden_dim, hidden_dim)
                    ))

    def _normalize_memory_info(self, mem_info, ope_mch_adj_matrix):
        """
        Normalize memory information by number of operations and machines
        """
        n_operations = ope_mch_adj_matrix.shape[1]
        n_machines = ope_mch_adj_matrix.shape[2]

        mem_info[:, :2] /= torch.tensor(n_operations, dtype=torch.float32)
        mem_info[:, 2] /= torch.tensor(n_machines, dtype=torch.float32)

    def _sample_actions(self, action_probs, n_processes, n_nodes_per_state, dfs):
        """
        Sample multiple diverse actions per instance (for parallel evaluation)
        """
        dist = Categorical(probs=action_probs)
        sampled_actions = []
        sampled_action_ids = []
        max_attempts = 60  # Maximum sampling attempts

        for instance_idx, df in enumerate(dfs):
            unique_actions = set()
            instance_actions = []
            instance_action_ids = []
            attempt_count = 0

            # Sample n_processes unique actions
            while len(unique_actions) < n_processes and attempt_count < max_attempts:
                action_id = dist.sample().squeeze()[instance_idx].item()
                attempt_count += 1

                if action_id not in unique_actions:
                    unique_actions.add(action_id)

                    # Convert flat action ID to [O_m, O_n, M_k] format
                    # O_m: operation to remove
                    # O_n: position to insert before
                    # M_k: machine index (retrieved from DataFrame)
                    O_m = action_id // n_nodes_per_state
                    O_n = action_id % n_nodes_per_state
                    M_k = df[(df['node_m'] == O_m) & (df['node_n'] == O_n)]['machine_k'].values[0]

                    instance_actions.append([O_m, O_n, M_k])
                    instance_action_ids.append(action_id)

            # If not enough unique actions, fill with duplicates
            if len(unique_actions) < n_processes:
                while len(instance_action_ids) < n_processes:
                    idx = random.randint(0, len(instance_action_ids) - 1)
                    instance_actions.append(instance_actions[idx])
                    instance_action_ids.append(instance_action_ids[idx])

            sampled_actions.append(instance_actions)
            sampled_action_ids.append(instance_action_ids)

        # Convert to tensor and compute log probabilities
        sampled_action_ids = torch.tensor(sampled_action_ids)
        log_probs = dist.log_prob(sampled_action_ids)

        return sampled_actions, log_probs, sampled_action_ids

    def _greedy_select_actions(self, action_probs, n_processes, n_nodes_per_state, dfs):
        """
        Greedily select top-k actions per instance
        """
        dist = Categorical(probs=action_probs)
        sampled_actions = []
        sampled_action_ids = []

        for instance_idx, df in enumerate(dfs):
            instance_actions = []
            instance_action_ids = []

            # Get top-k actions (k should not exceed number of feasible actions)
            k = min(n_processes, len(df))
            top_k_action_ids = torch.topk(action_probs[instance_idx], k).indices.squeeze().tolist()

            if not isinstance(top_k_action_ids, list):
                top_k_action_ids = [top_k_action_ids]

            for action_id in top_k_action_ids:
                # Convert to [O_m, O_n, M_k] format
                O_m = action_id // n_nodes_per_state
                O_n = action_id % n_nodes_per_state
                M_k = df[(df['node_m'] == O_m) & (df['node_n'] == O_n)]['machine_k'].values[0]

                instance_actions.append([O_m, O_n, M_k])
                instance_action_ids.append(action_id)

            # Fill if needed
            if len(instance_action_ids) < n_processes:
                while len(instance_action_ids) < n_processes:
                    idx = random.randint(0, len(instance_action_ids) - 1)
                    instance_actions.append(instance_actions[idx])
                    instance_action_ids.append(instance_action_ids[idx])

            sampled_actions.append(instance_actions)
            sampled_action_ids.append(instance_action_ids)

        sampled_action_ids = torch.tensor(sampled_action_ids)
        log_probs = dist.log_prob(sampled_action_ids)

        return sampled_actions, log_probs, sampled_action_ids

    def forward(self):
        """Forward method replaced by act() and evaluate()"""
        raise NotImplementedError("Use act() or evaluate() instead")

    def get_action_probabilities(self, batch_states, feasible_actions, ope_mch_adj_matrix, memories, is_training=False):
        """
        Encode graph and compute action probabilities
        """
        # Normalize memory information
        self._normalize_memory_info(batch_states.mem_info, ope_mch_adj_matrix)

        # Store data in memory during training
        if is_training:
            memories.x.append(copy.deepcopy(batch_states.x))
            memories.y.append(copy.deepcopy(batch_states.y))
            memories.edge_index_pc.append(copy.deepcopy(batch_states.edge_index_pc))
            memories.edge_index_mc.append(copy.deepcopy(batch_states.edge_index_mc))
            memories.batch.append(copy.deepcopy(batch_states.batch))
            memories.mem_info.append(copy.deepcopy(batch_states.mem_info))
            memories.feasible_actions.append(feasible_actions)
            memories.ope_mch_adj_matrix.append(copy.deepcopy(ope_mch_adj_matrix))

        # Prepare edges
        concatenated_mc = np.concatenate(
            [value[0] for value in batch_states.edge_index_mc.values()], axis=1
        )
        batch_states.edge_index_mc = torch.tensor(
            concatenated_mc, dtype=torch.long, device=batch_states.x.device
        )

        # Embed memory information
        history_features = self.memory_linear(batch_states.mem_info)

        # Prepare edge indices with self-loops
        edge_index_combined = add_self_loops(
            torch.cat([batch_states.edge_index_pc, batch_states.edge_index_mc], dim=-1)
        )[0]
        edge_index_pc = add_self_loops(batch_states.edge_index_pc)[0]
        edge_index_mc = add_self_loops(batch_states.edge_index_mc)[0]

        # Initial layer forward
        operation_features_pooled = 0
        machine_features = self.machine_layers[0](
            ope_mch_adj_matrix, (batch_states.x, batch_states.y)
        )
        o_gin_feature = self.operation_gin_layers[0](
            batch_states.x.reshape(-1, self.in_x_dim), edge_index_combined
        )
        o_gat_feature = self.operation_gat_layers[0](
            batch_states.x.reshape(-1, self.in_x_dim), edge_index_pc, edge_index_mc
        )
        operation_features_pooled += o_gin_feature

        # Remaining layers
        for layer_idx in range(1, self.embedding_layers):
            combined_op_features = torch.cat((o_gin_feature, o_gat_feature), dim=-1).reshape(
                len(feasible_actions), -1, 2 * self.hidden_dim
            )
            machine_features = self.machine_layers[layer_idx](
                ope_mch_adj_matrix, (combined_op_features, machine_features)
            )
            o_gat_feature = self.operation_gat_layers[layer_idx](o_gat_feature, edge_index_pc, edge_index_mc)
            o_gin_feature = self.operation_gin_layers[layer_idx](o_gin_feature, edge_index_combined)
            operation_features_pooled += o_gin_feature

        # Combine GIN and GAT features
        operation_features = torch.cat([operation_features_pooled, o_gat_feature], dim=-1)
        machine_features_pooled = machine_features.mean(dim=-2)

        # Get dimensions
        batch_size = len(feasible_actions)
        n_nodes_per_state = operation_features.shape[0] // batch_size
        n_machines_per_state = machine_features.shape[1]

        # Augment node features with machine and memory features
        node_features_augmented = torch.cat([
            operation_features,
            machine_features_pooled.repeat_interleave(repeats=n_nodes_per_state, dim=0),
            history_features.repeat_interleave(repeats=n_nodes_per_state, dim=0)
        ], dim=-1).reshape(batch_size, n_nodes_per_state, -1)

        # Forward through policy MLP
        for layer in range(self.policy_layers):
            node_features_augmented = self.policy_mlp[layer](node_features_augmented)

        # # Compute action scores
        # action_score_hidden = torch.einsum(
        #     'bij,bkj->bikj', node_features_augmented, node_features_augmented
        # )
        # action_scores = torch.einsum(
        #     'bikj,bmj->bikm', action_score_hidden, machine_features
        # )
        # # Create action mask
        # carries = np.arange(0, batch_size * n_nodes_per_state, n_nodes_per_state)
        # action_list = []
        # for i, actions in enumerate(feasible_actions):
        #     for action in actions:
        #         action_list.append([
        #             action[0] + carries[i], action[1], action[2]
        #         ])
        # action_array = np.array(action_list)
        # mask = torch.ones(
        #     size=[batch_size * n_nodes_per_state, n_nodes_per_state, n_machines_per_state],
        #     dtype=torch.bool, device=operation_features.device
        # )
        # mask[action_array[:, 0], action_array[:, 1], action_array[:, 2]] = False

        # Compute action scores (2D: operation to operation)
        action_scores = torch.bmm(node_features_augmented, node_features_augmented.transpose(-1, -2))

        # Create action mask and DataFrames for each instance
        carries = np.arange(0, batch_size * n_nodes_per_state, n_nodes_per_state)
        action_list = []
        dfs = []  # Store DataFrames for each instance to lookup machine_k later

        for i, actions in enumerate(feasible_actions):
            df_data = []
            for action in actions:
                # action format: [node_m, node_n, machine_k]
                action_list.append([action[0] + carries[i], action[1]])
                df_data.append(action)
            dfs.append(pd.DataFrame(df_data, columns=['node_m', 'node_n', 'machine_k']))

        action_array = np.array(action_list)

        mask = torch.ones(
            size=[batch_size * n_nodes_per_state, n_nodes_per_state],
            dtype=torch.bool, device=operation_features.device
        )
        mask[action_array[:, 0], action_array[:, 1]] = False
        mask = mask.resize_as_(action_scores)

        # Mask infeasible actions and compute probabilities
        action_scores.masked_fill_(mask, -np.inf)
        action_scores_flat = action_scores.reshape(batch_size, 1, -1)
        action_probs = F.softmax(action_scores_flat, dim=-1)

        return action_probs, dfs, n_nodes_per_state

    def act(self, batch_states, feasible_actions, n_processes,
           ope_mch_adj_matrix, memories, use_sampling=True, is_training=True):
        """
        Select actions for interaction with environment
        """
        # Get action probabilities
        action_probs, dfs, n_nodes = self.get_action_probabilities(
            batch_states, feasible_actions, ope_mch_adj_matrix, memories, is_training
        )

        # Sample or select actions greedily
        if use_sampling:
            actions, log_probs, action_ids = self._sample_actions(
                action_probs, n_processes, n_nodes, dfs
            )
        else:
            actions, log_probs, action_ids = self._greedy_select_actions(
                action_probs, n_processes, n_nodes, dfs
            )

        return actions, log_probs, action_ids

    def evaluate(self, batch_idx, iteration, x, y, edge_index_pc, edge_index_mc,
                mem_info, feasible_actions, ope_mch_adj_matrix, executed_actions, n_steps):
        """
        Evaluate actions for PPO update (used during training)
        """
        # Embed memory information
        history_features = self.memory_linear(mem_info)

        # Prepare edges
        edge_index_combined = add_self_loops(torch.cat([edge_index_pc, edge_index_mc], dim=-1))[0]
        edge_index_pc = add_self_loops(edge_index_pc)[0]
        edge_index_mc = add_self_loops(edge_index_mc)[0]

        # Encode operations and machines
        operation_features_pooled = 0
        machine_features = self.machine_layers[0](ope_mch_adj_matrix, (x, y))
        h_gin = self.operation_gin_layers[0](x.reshape(-1, self.in_x_dim), edge_index_combined)
        h_gat = self.operation_gat_layers[0](x.reshape(-1, self.in_x_dim), edge_index_pc, edge_index_mc)
        operation_features_pooled += h_gin

        for layer_idx in range(1, self.embedding_layers):
            combined_features = torch.cat((h_gin, h_gat), dim=-1).reshape(
                x.shape[0], -1, 2 * self.hidden_dim
            )
            machine_features = self.machine_layers[layer_idx](
                ope_mch_adj_matrix, (combined_features, machine_features)
            )
            h_gat = self.operation_gat_layers[layer_idx](h_gat, edge_index_pc, edge_index_mc)
            h_gin = self.operation_gin_layers[layer_idx](h_gin, edge_index_combined)
            operation_features_pooled += h_gin

        operation_features = torch.cat([operation_features_pooled, h_gat], dim=-1)
        machine_features_pooled = machine_features.mean(dim=-2)

        # Get dimensions
        device = operation_features.device
        batch_size = len(feasible_actions)
        n_nodes_per_state = operation_features.shape[0] // (batch_size * n_steps)

        # Augment features
        node_features_augmented = torch.cat([
            operation_features,
            machine_features_pooled.repeat_interleave(repeats=n_nodes_per_state, dim=0),
            history_features.repeat_interleave(repeats=n_nodes_per_state, dim=0)
        ], dim=-1).reshape(batch_size * n_steps, n_nodes_per_state, -1)

        state_features = node_features_augmented.mean(dim=-2)  # For critic

        # Forward through policy
        for layer in range(self.policy_layers):
            node_features_augmented = self.policy_mlp[layer](node_features_augmented)

        # Compute action scores (2D: operation to operation)
        action_scores = torch.bmm(node_features_augmented, node_features_augmented.transpose(-1, -2))

        # Create mask for feasible actions (2D)
        carries = np.arange(0, batch_size * n_steps * n_nodes_per_state, n_nodes_per_state * n_steps)
        action_list = []
        for i, instance_actions in enumerate(feasible_actions):
            for t, step_actions in enumerate(instance_actions):
                instance_offset = carries[i] + t * n_nodes_per_state
                for action in step_actions:
                    # action format: [node_m, node_n, machine_k]
                    # Only use first two elements for 2D mask
                    action_list.append([
                        action[0] + instance_offset, action[1]
                    ])

        action_array = np.array(action_list)
        mask = torch.ones(
            size=[batch_size * n_steps * n_nodes_per_state, n_nodes_per_state],
            dtype=torch.bool, device=device
        )
        mask[action_array[:, 0], action_array[:, 1]] = False
        mask = mask.resize_as_(action_scores)

        # Mask and compute probabilities
        action_scores.masked_fill_(mask, -np.inf)
        action_scores_flat = action_scores.reshape(batch_size * n_steps, 1, -1)
        action_probs = F.softmax(action_scores_flat, dim=-1)

        # Evaluate executed actions
        state_values = self.critic(state_features)
        dist = Categorical(action_probs.squeeze())
        action_log_probs = dist.log_prob(executed_actions)
        entropy = dist.entropy()

        return action_log_probs, state_values.squeeze().double(), entropy


# ===========================
# PPO Algorithm
# ===========================

class PPO:
    """
    Proximal Policy Optimization algorithm for training the scheduler
    """

    def __init__(self, model_config, train_config, num_envs):
        # Training hyperparameters
        self.lr = train_config["lr"]
        self.betas = train_config["betas"]
        self.gamma = train_config["gamma"]
        self.eps_clip = train_config["eps_clip"]
        self.k_epochs = train_config["K_epochs"]
        self.adv_coeff = train_config["A_coeff"]
        self.vf_coeff = train_config["vf_coeff"]
        self.entropy_coeff = train_config["entropy_coeff"]
        self.num_envs = num_envs
        self.device = model_config["device"]

        # Initialize policy network
        self.policy = MHGNNScheduler(
            model_config["in_x_dim"],
            model_config["in_y_dim"],
            model_config["hidden_dim"],
            model_config["embedding_l"],
            model_config["policy_l"],
            model_config["critic_l"],
            model_config["heads"],
            model_config["dropout"]
        ).to(self.device)

        # Copy to old policy for PPO
        self.policy_old = copy.deepcopy(self.policy)
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.lr, betas=self.betas
        )
        self.mse_loss = nn.MSELoss()

    def update(self, batch_idx, iteration, memory, device, n_steps):
        # Prepare data from memory
        # Shape transitions: (n_steps, num_envs, ...) -> (num_envs, n_steps, ...) -> (num_envs * n_steps, ...)
        old_x = torch.stack(memory.x, dim=0).transpose(0, 1).flatten(0, 1)
        old_y = torch.stack(memory.y, dim=0).transpose(0, 1).flatten(0, 1)

        old_edge_index_pc = []
        for edge_index in memory.edge_index_pc:
            instance_edges = torch.chunk(edge_index, self.num_envs, dim=1)
            old_edge_index_pc.append(torch.stack(instance_edges, dim=0))
        old_edge_index_pc = torch.stack(old_edge_index_pc, dim=1).flatten(0, 1).permute(1, 0, 2).flatten(1, 2)

        old_feasible_actions = [[] for _ in range(self.num_envs)]
        old_edge_index_mc_padded = []
        global_max_edges = 0
        # Number of machine constraint edges may differ
        for time_step in memory.edge_index_mc:
            max_edges_step = max(mc_edges[0].shape[1] for mc_edges in time_step.values())
            global_max_edges = max(global_max_edges, max_edges_step)
        # Pad edges to uniform size
        for t, time_step in enumerate(memory.edge_index_mc):
            mc_edges_batch = torch.full(
                (self.num_envs, 2, global_max_edges), -1, dtype=torch.long, device=device
            )
            for idx in range(self.num_envs):
                edge_tensor = torch.tensor(time_step[idx][0])
                mc_edges_batch[idx, :, :edge_tensor.shape[1]] = edge_tensor
                old_feasible_actions[idx].append(memory.feasible_actions[t][idx])
            old_edge_index_mc_padded.append(mc_edges_batch)

        old_edge_index_mc = torch.stack(old_edge_index_mc_padded, dim=1).flatten(0, 1)
        old_edge_index_mc = old_edge_index_mc.permute(1, 0, 2).flatten(1, 2)
        # Remove padding (-1 values)
        old_edge_index_mc = old_edge_index_mc[old_edge_index_mc != -1].view(2, -1).to(self.device)

        # Process other data
        old_mem_info = torch.stack(memory.mem_info, dim=0).transpose(0, 1).flatten(0, 1)
        old_ope_mch_adj = torch.stack(memory.ope_mch_adj_matrix, dim=0).transpose(0, 1).flatten(0, 1)
        memory_rewards = torch.stack(memory.rewards, dim=0).transpose(0, 1)
        old_log_probs = torch.stack(memory.logprobs, dim=0).transpose(0, 1).flatten(0, 1).squeeze()
        old_action_ids = torch.stack(memory.action_indexes, dim=0).transpose(0, 1).flatten(0, 1).squeeze()

        # Compute discounted rewards
        rewards_per_env = []
        total_discounted_reward = 0

        for env_idx in range(self.num_envs):
            rewards = []
            discounted_reward = 0

            # Compute discounted rewards backward
            for reward in reversed(memory_rewards[env_idx]):
                discounted_reward = reward + (self.gamma * discounted_reward)
                rewards.insert(0, discounted_reward)

            total_discounted_reward += discounted_reward

            # Normalize rewards
            rewards = torch.tensor(rewards, dtype=torch.float64).to(device)
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
            rewards_per_env.append(rewards)

        rewards_per_env = torch.cat(rewards_per_env)

        # PPO update for K epochs
        total_loss = 0
        for _ in range(self.k_epochs):
            # Evaluate actions with current policy
            log_probs, state_values, entropy = self.policy.evaluate(
                batch_idx, iteration, old_x, old_y, old_edge_index_pc, old_edge_index_mc,
                old_mem_info, old_feasible_actions, old_ope_mch_adj, old_action_ids, n_steps
            )

            # Compute PPO loss
            ratios = torch.exp(log_probs - old_log_probs.detach())
            advantages = rewards_per_env - state_values.detach()

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            loss = (
                - self.adv_coeff * torch.min(surr1, surr2)
                + self.vf_coeff * self.mse_loss(state_values, rewards_per_env)
                - self.entropy_coeff * entropy
            )

            total_loss += loss.mean().detach()

            # Update policy
            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()

        # Update old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Return average loss and reward
        avg_loss = total_loss / self.k_epochs
        avg_reward = total_discounted_reward / self.num_envs

        return avg_loss, avg_reward
