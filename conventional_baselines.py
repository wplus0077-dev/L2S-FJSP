import sys
import time
import copy
import random
import numpy as np
import torch
from tqdm import tqdm
from torch_geometric.utils import from_networkx
from torch_geometric.data.batch import Batch

from src.envs.environment import FJSPNopt2, delete_node_v, insert_v_before
from src.envs.fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from src.models.daniel.PPO import PPO_initialize
from src.utils.common import setup_seed
from parameters import get_config
from src.utils.data_loader import load_instances_from_directory
from test import change_nxgraph_topology, generate_initial_solution


class LongTermMem:
    def __init__(self, mem_size):
        self.mem_size = mem_size
        self.mem = []

    def add_ele(self, element):
        if len(self.mem) < self.mem_size:
            self.mem.append(element)
        else:
            self.mem.pop(0)
            self.mem.append(element)

    def sample_ele(self):
        return random.choice(self.mem)

    def clean_mem(self):
        self.mem = []


def BI_rule(env, feasible_actions, batch_memory):
    graphs_for_eval = [[] for _ in range(len(feasible_actions))]
    next_G_count = [len(fea_a) for fea_a in feasible_actions]
    
    dur_for_find_move = copy.deepcopy(env.durations)
    dur_for_find_move = np.repeat(dur_for_find_move, next_G_count, axis=0)
    current_graphs = copy.deepcopy(env.current_graphs)
    machine_subgraphs = copy.deepcopy(env.sub_graphs_mc)
    durations = copy.deepcopy(env.durations)
    opes_appertain_batch = copy.deepcopy(env.opes_appertain_batch)
    origin_proc_times = copy.deepcopy(env.origin_proc_times_batch)
    process_lists = copy.deepcopy(env.process_lists)
    
    for idx_ins, (fea_a, G, G_mc, duration, opes_appertain, old_proc_times, process_list) in enumerate(zip(feasible_actions, current_graphs, machine_subgraphs, durations, opes_appertain_batch, origin_proc_times, process_lists)):
        start_idx = sum(next_G_count[:idx_ins])
        for j, a in enumerate(fea_a):
            G_copy, G_mc_copy = change_nxgraph_topology(a, G, G_mc, duration, env.n_oprs, opes_appertain, old_proc_times, process_list, delete_node_v, insert_v_before)
            graphs_for_eval[idx_ins].append(G_copy)
            if a != [0, 0, 0]:
                dur_for_find_move[start_idx + j, a[0]] = copy.deepcopy(env.origin_proc_times_batch[idx_ins, a[0] - 1, a[2]])
                batch_memory[idx_ins].add_ele([G_copy, G_mc_copy, copy.deepcopy(a), copy.deepcopy(duration), copy.deepcopy(process_list), copy.deepcopy(env.mch_mat_batch[idx_ins]), copy.deepcopy(env.ope_mch_adj_matrix[idx_ins])])
    dur_for_find_move = torch.from_numpy(dur_for_find_move.reshape(-1, 1))
    pyg_one_step_fwd = Batch.from_data_list([from_networkx(G) for ii in range(len(feasible_actions)) for G in graphs_for_eval[ii]])
    _, _, _, make_span_for_find_moves = env.eva.forward(pyg_one_step_fwd.edge_index, duration=dur_for_find_move, num_opes=env.n_oprs)
    make_span_for_find_moves = make_span_for_find_moves.cpu().numpy()
    
    min_make_span_idx_for_find_moves = [np.argmin(make_span_for_find_moves[start:end]) for start, end in zip(np.cumsum([0] + next_G_count[:-1]), np.cumsum(next_G_count))]
    min_make_span_for_find_moves = [ms[idx] for ms, idx in zip([make_span_for_find_moves[start:end] for start, end in
                                         zip(np.cumsum([0] + next_G_count[:-1]), np.cumsum(next_G_count))], min_make_span_idx_for_find_moves)]
    
    flag_need_restart = (env.incumbent_objs < torch.tensor(min_make_span_for_find_moves, device=env.incumbent_objs.device).reshape(-1, 1)).squeeze().cpu().numpy()
    selected_actions = [fea_a[idx] for fea_a, idx in zip(feasible_actions, min_make_span_idx_for_find_moves)]
    
    return selected_actions, flag_need_restart


def FI_rule(env, feasible_actions, batch_memory):
    graphs_for_eval = [[] for _ in range(len(feasible_actions))]
    next_G_count = [len(fea_a) for fea_a in feasible_actions]
    
    dur_for_find_move = copy.deepcopy(env.durations)
    dur_for_find_move = np.repeat(dur_for_find_move, next_G_count, axis=0)
    current_graphs = copy.deepcopy(env.current_graphs)
    machine_subgraphs = copy.deepcopy(env.sub_graphs_mc)
    durations = copy.deepcopy(env.durations)
    opes_appertain_batch = copy.deepcopy(env.opes_appertain_batch)
    origin_proc_times = copy.deepcopy(env.origin_proc_times_batch)
    process_lists = copy.deepcopy(env.process_lists)
    
    for idx_ins, (fea_a, G, G_mc, duration, opes_appertain, old_proc_times, process_list) in enumerate(zip(feasible_actions, current_graphs, machine_subgraphs, durations, opes_appertain_batch, origin_proc_times, process_lists)):
        start_idx = sum(next_G_count[:idx_ins])
        for j, a in enumerate(fea_a):
            G_copy, G_mc_copy = change_nxgraph_topology(a, G, G_mc, duration, env.n_oprs, opes_appertain, old_proc_times, process_list, delete_node_v, insert_v_before)
            graphs_for_eval[idx_ins].append(G_copy)
            if a != [0, 0, 0]:
                dur_for_find_move[start_idx + j, a[0]] = copy.deepcopy(env.origin_proc_times_batch[idx_ins, a[0] - 1, a[2]])
                batch_memory[idx_ins].add_ele([G_copy, G_mc_copy, copy.deepcopy(a), copy.deepcopy(duration), copy.deepcopy(process_list), copy.deepcopy(env.mch_mat_batch[idx_ins]), copy.deepcopy(env.ope_mch_adj_matrix[idx_ins])])
    
    dur_for_find_move = torch.from_numpy(dur_for_find_move.reshape(-1, 1))
    pyg_one_step_fwd = Batch.from_data_list([from_networkx(G) for ii in range(len(feasible_actions)) for G in graphs_for_eval[ii]])
    _, _, _, make_span_for_find_moves = env.eva.forward(pyg_one_step_fwd.edge_index, duration=dur_for_find_move, num_opes=env.n_oprs)
    make_span_for_find_moves = make_span_for_find_moves.cpu().numpy().reshape(-1)
    
    splited_make_span_for_find_moves = [make_span_for_find_moves[start:end] for start, end in zip(np.cumsum([0] + next_G_count[:-1]), np.cumsum(next_G_count))]
    first_smaller_idx = [np.argmax(ms < target) for ms, target in zip(splited_make_span_for_find_moves, env.incumbent_objs.numpy())]
    first_smaller_make_span = [ms[idx] for ms, idx in zip(splited_make_span_for_find_moves, first_smaller_idx)]
    
    flag_need_restart = (env.incumbent_objs < torch.tensor(first_smaller_make_span, device=env.incumbent_objs.device).reshape(-1, 1)).squeeze().cpu().numpy()
    selected_actions = [fea_a[idx] for fea_a, idx in zip(feasible_actions, first_smaller_idx)]
    
    return selected_actions, flag_need_restart


def GD_rule(env, feasible_actions):
    graphs_for_eval = []
    next_state_count = [len(fea_a) for fea_a in feasible_actions]
    
    dur_for_find_move = env.durations
    dur_for_find_move = np.repeat(dur_for_find_move, next_state_count, axis=0)
    
    Gs = copy.deepcopy(env.current_graphs)
    G_mcs = copy.deepcopy(env.sub_graphs_mc)
    durations = copy.deepcopy(env.durations)
    opes_appertain_batch = copy.deepcopy(env.opes_appertain_batch)
    old_proc_times_batch = copy.deepcopy(env.origin_proc_times_batch)
    process_lists = copy.deepcopy(env.process_lists)
    
    for ins_idx, (fea_a, G, G_mc, duration, opes_appertain, old_proc_times, process_list) in enumerate(zip(feasible_actions, Gs, G_mcs, durations, opes_appertain_batch, old_proc_times_batch, process_lists)):
        start_idx = sum(next_state_count[:ins_idx])
        for j, a in enumerate(fea_a):
            if a != [0, 0, 0]:
                dur_for_find_move[start_idx + j, a[0]] = copy.deepcopy(env.origin_proc_times_batch[ins_idx, a[0] - 1, a[2]])
            G_copy, G_mc_copy = change_nxgraph_topology(a, G, G_mc, duration, env.n_oprs, opes_appertain, old_proc_times, process_list, delete_node_v, insert_v_before)
            graphs_for_eval.append(G_copy)
    
    dur_for_find_move = torch.from_numpy(dur_for_find_move.reshape(-1, 1))
    pyg_one_step_fwd = Batch.from_data_list([from_networkx(G) for G in graphs_for_eval])
    _, _, _, make_span = env.eva.forward(pyg_one_step_fwd.edge_index, duration=dur_for_find_move, num_opes=env.n_oprs)
    make_span = make_span.cpu().numpy()
    
    actions_idx = [np.argmin(make_span[start:end]) for start, end in zip(np.cumsum([0] + next_state_count[:-1]), np.cumsum(next_state_count))]
    selected_actions = [fea_a[idx] for fea_a, idx in zip(feasible_actions, actions_idx)]
    
    return selected_actions, None


def main():
    args = get_config()
    setup_seed(args.seed_test)
    
    test_dataset = 'SD2'
    test_subdata = '10x5+mix'
    test_data_path = f'./data/{test_dataset}/{test_subdata}/'
    
    print("=" * 60)
    print("Conventional Baselines Testing")
    print("=" * 60)
    print(f"Baseline type: {args.rules_baseline_type}")
    print(f"Initialization method: {args.init_method}")
    print(f"Dataset: {test_dataset}/{test_subdata}")
    test_job_lengths, test_op_pts = load_instances_from_directory(test_data_path)
    print(f"Loaded {len(test_job_lengths)} test instances")
    
    cap_horizon = 400
    performance_milestones = [50, 100, 200, 400]
    sample_times = 20
    sample_times_init = 100
    
    ppo_daniel = None
    if args.init_method == "DANIEL":
        ppo_daniel = PPO_initialize()
    memory_params = {
        'memory_type': args.memory_type,
        'memory_size': args.memory_size,
        'k': args.k
    }

    best_results_each_ins, inference_time_each_ins, init_results_each_ins = [], [], []
    baseline_type = args.rules_baseline_type
    
    # ========== Run Selected Baseline ==========
    if baseline_type == 'BI':
        print("Running Best Improvement Baseline")
        print("=" * 60)
        
        for inst_idx, (job_length, op_pt) in tqdm(enumerate(zip(test_job_lengths, test_op_pts)), total=len(test_job_lengths), file=sys.stdout, desc="Testing BI", colour='blue'):
            test_best_result, test_time, best_init = [], [], []
            n_jobs, n_machines, n_opes = job_length.shape[0], op_pt.shape[1], op_pt.shape[0]
            job_lengths_batch = np.tile(np.expand_dims(job_length, axis=0), (sample_times_init, 1))
            op_pts_batch = np.tile(np.expand_dims(op_pt, axis=0), (sample_times_init, 1, 1))
            init_env = FJSPEnvForSameOpNums(n_jobs, n_machines)
            env_test = FJSPNopt2(n_job=n_jobs, n_mch=n_machines, low=args.pt_low, high=args.pt_high, tabu=args.tabu, reward_type=args.reward_type, memory_params=memory_params, testing=True)
            makespans, top_indices = generate_initial_solution(job_lengths_batch, op_pts_batch, init_env=init_env, ppo_daniel=ppo_daniel, method=args.init_method, sample_times=sample_times)
            best_init.append(np.min(makespans))
            print(f"\nInstance {inst_idx + 1} - Initial best performance: {np.min(makespans):.2f}")
            states, feasible_actions, _ = env_test.reset(init_env=init_env, instance_idx=top_indices)
            batch_memory = [LongTermMem(mem_size=1000) for _ in range(sample_times)]
            start_time = time.time()
            while env_test.itr < cap_horizon:
                selected_actions, flag_need_restart = BI_rule(env_test, feasible_actions, batch_memory)
                _, feasible_actions = env_test.step_for_rules(selected_actions, flag_need_restart, batch_memory)
                
                for log_horizon in performance_milestones:
                    if env_test.itr == log_horizon:
                        DRL_result_best = env_test.incumbent_objs.squeeze().numpy().min()
                        test_best_result.append(DRL_result_best)
                        test_time.append((time.time() - start_time) / sample_times)
                        print(f"Steps: {env_test.itr:4d}  Best: {DRL_result_best:7.2f}  Time: {test_time[-1]:.6f}s")
            
            best_results_each_ins.append(np.stack(test_best_result))
            inference_time_each_ins.append(np.stack(test_time))
            init_results_each_ins.append(np.stack(best_init))
            print(f"Tested {inst_idx + 1} instances, Mean init results: {np.mean(init_results_each_ins, axis=0)}, Mean testing results: {np.mean(np.stack(best_results_each_ins, axis=0), axis=0)}")
            print(f"Mean testing times: {np.mean(np.stack(inference_time_each_ins, axis=0), axis=0)}")
    
    elif baseline_type == 'FI':
        print("Running First Improvement Baseline")
        print("=" * 60)
        
        for inst_idx, (job_length, op_pt) in tqdm(enumerate(zip(test_job_lengths, test_op_pts)), total=len(test_job_lengths), file=sys.stdout, desc="Testing FI", colour='blue'):
            test_best_result, test_time, best_init = [], [], []
            n_jobs, n_machines, n_opes = job_length.shape[0], op_pt.shape[1], op_pt.shape[0]
            job_lengths_batch = np.tile(np.expand_dims(job_length, axis=0), (sample_times_init, 1))
            op_pts_batch = np.tile(np.expand_dims(op_pt, axis=0), (sample_times_init, 1, 1))
            init_env = FJSPEnvForSameOpNums(n_jobs, n_machines)
            env_test = FJSPNopt2(n_job=n_jobs, n_mch=n_machines, low=args.pt_low, high=args.pt_high, tabu=args.tabu, reward_type=args.reward_type, memory_params=memory_params, testing=True)
            makespans, top_indices = generate_initial_solution(job_lengths_batch, op_pts_batch, init_env=init_env, ppo_daniel=ppo_daniel, method=args.init_method, sample_times=sample_times)
            best_init.append(np.min(makespans))
            print(f"\nInstance {inst_idx + 1} - Initial best performance: {np.min(makespans):.2f}")
            states, feasible_actions, _ = env_test.reset(init_env=init_env, instance_idx=top_indices)
            batch_memory = [LongTermMem(mem_size=1000) for _ in range(sample_times)]
            start_time = time.time()
            while env_test.itr < cap_horizon:
                selected_actions, flag_need_restart = FI_rule(env_test, feasible_actions, batch_memory)
                _, feasible_actions = env_test.step_for_rules(selected_actions, flag_need_restart, batch_memory)
                
                for log_horizon in performance_milestones:
                    if env_test.itr == log_horizon:
                        DRL_result_best = env_test.incumbent_objs.squeeze().numpy().min()
                        test_best_result.append(DRL_result_best)
                        test_time.append((time.time() - start_time) / sample_times)
                        print(f"Steps: {env_test.itr:4d}  Best: {DRL_result_best:7.2f}  Time: {test_time[-1]:.6f}s")
            
            best_results_each_ins.append(np.stack(test_best_result))
            inference_time_each_ins.append(np.stack(test_time))
            init_results_each_ins.append(np.stack(best_init))
            print(f"Tested {inst_idx + 1} instances, Mean init results: {np.mean(init_results_each_ins, axis=0)}, Mean testing results: {np.mean(np.stack(best_results_each_ins, axis=0), axis=0)}")
            print(f"Mean testing times: {np.mean(np.stack(inference_time_each_ins, axis=0), axis=0)}")
    
    elif baseline_type == 'GD':
        print("Running Greedy Descent Baseline")
        print("=" * 60)
        
        for inst_idx, (job_length, op_pt) in tqdm(enumerate(zip(test_job_lengths, test_op_pts)), total=len(test_job_lengths), file=sys.stdout, desc="Testing GD", colour='blue'):
            test_best_result, test_time, best_init = [], [], []
            n_jobs, n_machines, n_opes = job_length.shape[0], op_pt.shape[1], op_pt.shape[0]
            job_lengths_batch = np.tile(np.expand_dims(job_length, axis=0), (sample_times_init, 1))
            op_pts_batch = np.tile(np.expand_dims(op_pt, axis=0), (sample_times_init, 1, 1))
            init_env = FJSPEnvForSameOpNums(n_jobs, n_machines)
            env_test = FJSPNopt2(n_job=n_jobs, n_mch=n_machines, low=args.pt_low, high=args.pt_high, tabu=args.tabu, reward_type=args.reward_type, memory_params=memory_params, testing=True)
            makespans, top_indices = generate_initial_solution(job_lengths_batch, op_pts_batch, init_env=init_env, ppo_daniel=ppo_daniel, method=args.init_method, sample_times=sample_times)
            best_init.append(np.min(makespans))
            print(f"\nInstance {inst_idx + 1} - Initial best performance: {np.min(makespans):.2f}")
            states, feasible_actions, _ = env_test.reset(init_env=init_env, instance_idx=top_indices)
            
            start_time = time.time()
            while env_test.itr < cap_horizon:
                selected_actions, _ = GD_rule(env_test, feasible_actions)
                _, feasible_actions = env_test.step_for_rules(selected_actions, None, None)
                
                for log_horizon in performance_milestones:
                    if env_test.itr == log_horizon:
                        DRL_result_best = env_test.incumbent_objs.squeeze().numpy().min()
                        test_best_result.append(DRL_result_best)
                        test_time.append((time.time() - start_time) / sample_times)
                        print(f"Steps: {env_test.itr:4d}  Best: {DRL_result_best:7.2f}  Time: {test_time[-1]:.6f}s")
            
            best_results_each_ins.append(np.stack(test_best_result))
            inference_time_each_ins.append(np.stack(test_time))
            init_results_each_ins.append(np.stack(best_init))
            print(f"Tested {inst_idx + 1} instances, Mean init results: {np.mean(init_results_each_ins, axis=0)}, Mean testing results: {np.mean(np.stack(best_results_each_ins, axis=0), axis=0)}")
            print(f"Mean testing times: {np.mean(np.stack(inference_time_each_ins, axis=0), axis=0)}")
    
    else:
        raise ValueError(f"Unknown baseline type: {baseline_type}. Choose from 'BI', 'FI', 'GD'")
    
    # ========== Print Final Results ==========
    print("\n" + "=" * 60)
    print("Testing Completed!")
    print("=" * 60)
    print(f"Final Results for {baseline_type} Baseline:")
    print(f"  Mean initial makespan: {np.mean(init_results_each_ins, axis=0)}")
    print(f"  Mean final makespan: {np.mean(np.stack(best_results_each_ins, axis=0), axis=0)}")
    print(f"  Mean inference time: {np.mean(np.stack(inference_time_each_ins, axis=0), axis=0)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
