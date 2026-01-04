"""
Training script for L2S-FJSP
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import copy
import time
import numpy as np
import torch
from torch_geometric.data.batch import Batch
from torch_geometric.utils import from_networkx

from parameters import get_config
from src.utils.common import setup_seed, sample_action, greedy_select_action, heuristic_select_action
from src.utils.data_loader import sample_training_instances, load_instances_from_directory
from src.models.ppo_model import PPO, PPOMemory
from src.envs.environment import FJSPNopt2, BatchGraph, delete_node_v, insert_v_before
from src.envs.fjsp_env_same_op_nums import FJSPEnvForSameOpNums

# ===========================
# Training Agent Class
# ===========================

class TrainingAgent:
    """Training agent that manages environments, models, and training loop"""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.delete_node_v = delete_node_v
        self.insert_v_before = insert_v_before

        # Memory parameters
        memory_params = {
            'memory_type': args.memory_type,
            'memory_size': args.memory_size,
            'k': args.k,
        }

        # Initialize environments
        self.env_training = FJSPNopt2(
            n_job=args.n_jobs,
            n_mch=args.n_machines,
            low=args.pt_low,
            high=args.pt_high,
            tabu=args.tabu,
            reward_type=args.reward_type,
            memory_params=memory_params,
            testing=False
        )

        self.env_validation = FJSPNopt2(
            n_job=args.n_jobs,
            n_mch=args.n_machines,
            low=args.pt_low,
            high=args.pt_high,
            tabu=args.tabu,
            reward_type=args.reward_type,
            memory_params=memory_params,
            testing=True
        )

        # Initialize FJSP env for DANIEL initialization
        self.init_env = FJSPEnvForSameOpNums(args.n_jobs, args.n_machines)

        # Load DANIEL for initial solution
        if args.init_method == "DANIEL":
            from src.models.daniel.PPO import PPO_initialize
            self.ppo_daniel = PPO_initialize()

        # Load validation data
        args.validate_data_path = f'./data/data_vali/{args.val_data_scale}'
        self.validation_data = load_instances_from_directory(args.validate_data_path)
        self.best_validation_result = np.inf
        self.current_validation_result = np.inf

        # Initialize PPO model
        model_params = {
            "device": self.device,
            "in_x_dim": args.in_x_dim,
            "in_y_dim": args.in_y_dim,
            "hidden_dim": args.hidden_dim,
            "embedding_l": args.embedding_layers,
            "policy_l": args.policy_layers,
            "critic_l": args.critic_layers,
            "heads": args.num_heads,
            "dropout": args.dropout,
        }

        train_params = {
            "lr": args.lr,
            "betas": args.betas,
            "gamma": args.gamma,
            "eps_clip": args.eps_clip,
            "K_epochs": args.k_epochs,
            "A_coeff": args.adv_coeff,
            "vf_coeff": args.vf_coeff,
            "entropy_coeff": args.entropy_coeff,
            "steps_learn": args.n_step,
        }

        self.memories = PPOMemory()
        self.model = PPO(model_params, train_params, args.batch_size)
        self.batch_data = BatchGraph(self.device)

        print(f"PyTorch device: {self.device}")

    def change_nxgraph_topology(self, action, graph, mc_graph, duration,
                                n_operations, ops_job_mapping, origin_proc_times, machine_sequences):
        """
        Modify graph topology based on action [O_m, O_n, M_k]

        Args:
            action: [O_m, O_n, M_k] - move operation O_m to insert before O_n on machine M_k
            graph: Main precedence graph
            mc_graph: Machine constraint graph
            duration: Operation durations
            n_operations: Number of operations
            ops_job_mapping: Job assignments for operations
            origin_proc_times: Original processing times matrix
            machine_sequences: Current machine processing sequences

        Returns:
            graph_copy: Modified precedence graph
            mc_graph_copy: Modified machine constraint graph
        """
        graph_copy = copy.deepcopy(graph)
        mc_graph_copy = copy.deepcopy(mc_graph)

        # Skip dummy action (no topology change)
        if action == [0, 0, 0]:
            return graph_copy, mc_graph_copy

        O_m, O_n, M_k = action

        # Step 1: Remove operation O_m from its current position
        self.delete_node_v(O_m, graph_copy, mc_graph_copy, n_operations,
                          duration, ops_job_mapping)

        # Step 2: Insert operation O_m before O_n on machine M_k
        self.insert_v_before(O_m, O_n, M_k, graph_copy, mc_graph_copy,
                           origin_proc_times, n_operations, machine_sequences, ops_job_mapping)

        return graph_copy, mc_graph_copy

    def evaluate_and_select_best_action(self, env, actions, n_processes):
        """
        Evaluate all candidate actions and select the best one for each instance

        Args:
            env: Environment instance
            actions: List of candidate actions for each instance [batch_size, n_processes, 3]
            n_processes: Number of candidate actions per instance

        Returns:
            selected_actions: Best action for each instance
            actions_idx: Indices of selected actions
        """
        batch_size = len(actions)
        graphs_for_eval = [[] for _ in range(batch_size)]

        # Prepare durations array for all candidate actions
        durations_for_eval = np.repeat(env.durations, n_processes, axis=0)

        # Copy environment state
        current_graphs = copy.deepcopy(env.current_graphs)
        machine_subgraphs = copy.deepcopy(env.sub_graphs_mc)
        durations = copy.deepcopy(env.durations)
        ops_job_mapping = copy.deepcopy(env.opes_appertain_batch)
        origin_proc_times = copy.deepcopy(env.origin_proc_times_batch)
        machine_sequences = copy.deepcopy(env.process_lists)

        # Apply each candidate action and collect resulting graphs
        for instance_idx, (instance_actions, graph, mc_graph, duration,
                          ops_mapping, proc_times, seq_list) in enumerate(
            zip(actions, current_graphs, machine_subgraphs, durations,
                ops_job_mapping, origin_proc_times, machine_sequences)
        ):
            eval_start_idx = instance_idx * n_processes

            for action_idx, action in enumerate(instance_actions):
                # Apply action to get modified graph
                graph_copy, _ = self.change_nxgraph_topology(
                    action, graph, mc_graph, duration, env.n_oprs,
                    ops_mapping, proc_times, seq_list
                )
                graphs_for_eval[instance_idx].append(graph_copy)

                # Update duration if action modified the graph
                if action != [0, 0, 0]:
                    O_m, _, M_k = action
                    durations_for_eval[eval_start_idx + action_idx, O_m] = (
                        origin_proc_times[instance_idx, O_m - 1, M_k]
                    )

        # Evaluate makespans for all candidate solutions
        durations_tensor = torch.from_numpy(durations_for_eval.reshape(-1, 1))
        pyg_batch = Batch.from_data_list([
            from_networkx(graph)
            for instance_graphs in graphs_for_eval
            for graph in instance_graphs
        ])

        _, _, _, makespans = env.eva.forward(
            pyg_batch.edge_index, duration=durations_tensor, num_opes=env.n_oprs
        )
        makespans = makespans.cpu().numpy()

        # Select action with minimum makespan for each instance
        actions_idx = [
            np.argmin(makespans[i * n_processes: (i + 1) * n_processes])
            for i in range(batch_size)
        ]
        selected_actions = [actions[i][idx] for i, idx in enumerate(actions_idx)]

        return selected_actions, actions_idx

    def get_initial_solution(self, dataset_job_lengths, dataset_op_pts, method="DANIEL", is_training=True):
        """
        Generating initial solutions.
        """
        if method == "DANIEL":
            # DANIEL initialization
            makespans = self.get_initial_solution_with_daniel(dataset_job_lengths, dataset_op_pts, is_training)
            return makespans
        elif method in ["RANDOM", "SPT", "FIFO", "MWKR"]:
            # heuristic initialization
            makespans = self.get_initial_solution_with_heuristic(dataset_job_lengths, dataset_op_pts, method)
            return makespans
        else:
            raise ValueError(f"Unknown initialization method: {method}")

    def get_initial_solution_with_daniel(self, dataset_job_lengths, dataset_op_pts, is_training=True):
        """
        Use DANIEL to generate initial solutions
        """
        self.init_env.set_initial_data(dataset_job_lengths, dataset_op_pts)
        self.ppo_daniel.policy.eval()

        state = self.init_env.reset()

        while True:
            with torch.no_grad():
                pi, _ = self.ppo_daniel.policy(
                    fea_j=state.fea_j_tensor,
                    op_mask=state.op_mask_tensor,
                    candidate=state.candidate_tensor,
                    fea_m=state.fea_m_tensor,
                    mch_mask=state.mch_mask_tensor,
                    comp_idx=state.comp_idx_tensor,
                    dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                    fea_pairs=state.fea_pairs_tensor
                )

            # Sample or greedy action selection
            if is_training:
                action, _ = sample_action(pi)
            else:
                action = greedy_select_action(pi)

            state, _, done = self.init_env.step(action.cpu().numpy())

            if done.all():
                break

        return self.init_env.current_makespan

    def get_initial_solution_with_heuristic(self, dataset_job_length, dataset_op_pt, heuristic):
        """
        Heuristic initialization method (non-DANIEL)
        """
        self.init_env.set_initial_data(dataset_job_length, dataset_op_pt)

        while True:
            actions = []
            for i in range(len(dataset_job_length)):
                action = heuristic_select_action(heuristic, self.init_env, instance_idx=i)
                actions.append(action)

            actions = np.array(actions)
            _, _, done = self.init_env.step(actions)

            if done.all():
                break
        return self.init_env.current_makespan

    def validate(self, n_processes, init_method):
        """ Run validation on validation dataset"""
        setup_seed(self.args.seed_test)

        with torch.no_grad():
            validation_start = time.time()

            # Get initial solutions
            initial_makespans = self.get_initial_solution(
                self.validation_data[0][:self.args.val_batch_size],
                self.validation_data[1][:self.args.val_batch_size],
                init_method,
                is_training=False
            )
            states, feasible_actions, _ = self.env_validation.reset(init_env=self.init_env)

            while self.env_validation.itr < self.args.n_iterations:
                env = self.env_validation
                ope_mch_adj_matrix = torch.tensor(env.ope_mch_adj_matrix, dtype=torch.float32)
                self.batch_data.wrapper(*states)

                actions, _, _ = self.model.policy_old.act(
                    self.batch_data, feasible_actions, n_processes,
                    ope_mch_adj_matrix, self.memories, use_sampling=True, is_training=False
                )

                selected_actions, _ = self.evaluate_and_select_best_action(env, actions, n_processes)
                states, _, feasible_actions, _ = self.env_validation.step(selected_actions, n_processes)

            validation_result_incumbent = self.env_validation.incumbent_objs.mean().cpu().item()
            validation_result_current = self.env_validation.current_objs.mean().cpu().item()

            if validation_result_incumbent < self.best_validation_result:
                print('Find better model w.r.t incumbent objs, saving model...')
                save_path = os.path.join(
                    self.args.model_dir,
                    f'incumbent_{self.args.n_jobs}x{self.args.n_machines}.pth'
                )
                torch.save(self.model.policy_old.state_dict(), save_path)
                self.best_validation_result = validation_result_incumbent

            if validation_result_current < self.current_validation_result:
                print('Find better model w.r.t final step objs, saving model...')
                save_path = os.path.join(
                    self.args.model_dir,
                    f'last-step_{self.args.n_jobs}x{self.args.n_machines}.pth'
                )
                torch.save(self.model.policy_old.state_dict(), save_path)
                self.current_validation_result = validation_result_current

            validation_end = time.time()
            print(f'Validation - Incumbent: {validation_result_incumbent:.2f}, '
                  f'Final: {validation_result_current:.2f}, '
                  f'Time: {validation_end - validation_start:.2f}s')

            return validation_result_incumbent, validation_result_current


def main():
    args = get_config()

    # Setup directories
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Setup random seed
    setup_seed(args.seed_train)

    print("=" * 60)
    print("L2S-FJSP Training")
    print("=" * 60)
    print(f"Problem size: {args.n_jobs}x{args.n_machines}")
    print(f"Dataset: {args.dataset}")
    print(f"Device: {args.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Total episodes: {args.total_episodes}")
    print(f"Improvement iterations: {args.n_iterations}")
    print(f"Number of processes: {args.n_processes}")
    print("=" * 60)

    # Initialize agent
    agent = TrainingAgent(args)

    training_log = []
    validation_log = []
    reward_log = []
    loss_log = []

    device = agent.device
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    else:
        torch.set_default_tensor_type('torch.FloatTensor')
    print("\nStarting training...")

    # Training loop
    for episode in range(1, args.total_episodes // args.batch_size + 1):
        # Clear memory
        agent.memories.clear_memory()
        episode_rewards = []
        episode_losses = []

        # Sample new training instances periodically
        if (episode - 1) % args.data_refresh_interval == 0:
            dataset_job_lengths, dataset_op_pts = sample_training_instances(
                args.batch_size, args.n_jobs, args.n_machines,
                args.pt_low, args.pt_high, args.dataset
            )

        # Start episode timing
        t_start = time.time()

        # Generate initial solutions with DANIEL
        initial_makespans = agent.get_initial_solution(
            dataset_job_lengths, dataset_op_pts, args.init_method, is_training=True
        )
        print(f"Episode {episode} - Initial mean makespan: {np.mean(initial_makespans):.2f}")

        # Reset environment with initial solutions
        states, feasible_actions, dones = agent.env_training.reset(init_env=agent.init_env)

        # Improvement loop
        while agent.env_training.itr < args.n_iterations:
            env = agent.env_training
            ope_mch_adj_matrix = torch.tensor(env.ope_mch_adj_matrix, dtype=torch.float32)
            agent.batch_data.wrapper(*states)

            # Sample actions from policy
            actions, log_probs, action_ids = agent.model.policy_old.act(
                agent.batch_data, feasible_actions, args.n_processes,
                ope_mch_adj_matrix, agent.memories, use_sampling=True, is_training=True
            )

            # Evaluate all candidate actions and select the best
            selected_actions, best_action_indices = agent.evaluate_and_select_best_action(
                env, actions, args.n_processes
            )

            # Gather log probs and action IDs for selected actions
            best_action_indices_tensor = torch.tensor(best_action_indices)
            best_action_ids = action_ids.gather(1, best_action_indices_tensor.unsqueeze(-1))
            best_log_probs = log_probs.gather(1, best_action_indices_tensor.unsqueeze(-1))

            # Execute selected actions
            states, rewards_dict, feasible_actions, dones = env.step(selected_actions, args.n_processes)

            # Compute rewards with memory penalty
            if args.punish_type == 'avg':
                rewards = rewards_dict['reward'] + args.punishment * rewards_dict['avg_dist']
            elif args.punish_type == 'max':
                rewards = rewards_dict['reward'] + args.punishment * rewards_dict['min_dist']
            else:
                rewards = rewards_dict['reward']

            # Store trajectory data
            agent.memories.logprobs.append(best_log_probs)
            agent.memories.action_indexes.append(best_action_ids)
            agent.memories.rewards.append(rewards.to(device))

            # Update policy every n steps
            if env.itr % args.n_step == 0:
                print("学了啊啊啊啊啊啊啊啊")
                mean_loss, mean_reward = agent.model.update(
                    episode, env.itr, agent.memories, device, args.n_step
                )
                episode_rewards.append(mean_reward)
                episode_losses.append(mean_loss)
                agent.memories.clear_memory()

        # Episode statistics
        t_end = time.time()
        reward_log.append(torch.sum(torch.stack(episode_rewards)).mean().item() if episode_rewards else 0)
        loss_log.append(torch.sum(torch.stack(episode_losses)).mean().item() if episode_losses else 0)
        training_log.append(agent.env_training.current_objs.mean().cpu().item())

        print(f'Episode {episode}/{args.total_episodes // args.batch_size} - '
              f'Time: {t_end - t_start:.2f}s, '
              f'Current: {agent.env_training.current_objs.cpu().mean().item():.2f}, '
              f'Best: {agent.env_training.incumbent_objs.cpu().mean().item():.2f}')

        # Validation
        if episode % args.val_interval == 0:
            val_incumbent, val_current = agent.validate(args.n_processes, args.init_method)
            validation_log.append([val_incumbent, val_current])

            np.save(os.path.join(args.log_dir, f'training_log_{args.n_jobs}x{args.n_machines}.npy'), np.array(training_log))
            np.save(os.path.join(args.log_dir, f'validation_log_{args.n_jobs}x{args.n_machines}.npy'), np.array(validation_log))
            np.save(os.path.join(args.log_dir, f'reward_log_{args.n_jobs}x{args.n_machines}.npy'), np.array(reward_log))
            np.save(os.path.join(args.log_dir, f'loss_log_{args.n_jobs}x{args.n_machines}.npy'), np.array(loss_log))


if __name__ == '__main__':
    main()
