import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import copy
import time
import numpy as np
import torch
from tqdm import tqdm
from parameters import get_config
from src.utils.common import setup_seed
from src.utils.data_loader import load_instances_from_directory
from src.models.ppo_model import PPO, PPOMemory
from src.models.daniel.PPO import PPO_initialize
from src.envs.fjsp_env_same_op_nums import FJSPEnvForSameOpNums
from src.utils.common import greedy_select_action, heuristic_select_action, sample_action
from src.envs.environment import FJSPNopt2, BatchGraph, delete_node_v, insert_v_before
from torch_geometric.data.batch import Batch
from torch_geometric.utils import from_networkx


def setup_params(args):
    memory_params = {
        'memory_type': args.memory_type,
        'memory_size': args.memory_size,
        'k': args.k
    }
    
    model_params = {
        "device": args.device,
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
    
    return memory_params, model_params, train_params


def change_nxgraph_topology(action, graph, mc_graph, duration, n_operations, ops_job_mapping, origin_proc_times, machine_sequences, delete_node_v, insert_v_before):
    graph_copy = copy.deepcopy(graph)
    mc_graph_copy = copy.deepcopy(mc_graph)
    if action != [0, 0, 0]:
        O_m, O_n, M_k = action
        delete_node_v(O_m, graph_copy, mc_graph_copy, n_operations,duration, ops_job_mapping)
        insert_v_before(O_m, O_n, M_k, graph_copy, mc_graph_copy,origin_proc_times, n_operations, machine_sequences, ops_job_mapping)
    
    return graph_copy, mc_graph_copy


def generate_initial_solution(job_lengths_batch, op_pts_batch,init_env, ppo_daniel=None, method="DANIEL", sample_times=1):
    init_env.set_initial_data(job_lengths_batch, op_pts_batch)
    
    if method == "DANIEL":
        if ppo_daniel is None:
            raise ValueError("ppo_daniel is required for DANIEL initialization")

        ppo_daniel.policy.eval()
        state = init_env.reset()
        
        while True:
            with torch.no_grad():
                pi, _ = ppo_daniel.policy(
                    fea_j=state.fea_j_tensor,
                    op_mask=state.op_mask_tensor,
                    candidate=state.candidate_tensor,
                    fea_m=state.fea_m_tensor,
                    mch_mask=state.mch_mask_tensor,
                    comp_idx=state.comp_idx_tensor,
                    dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                    fea_pairs=state.fea_pairs_tensor
                )

            action, _ = sample_action(pi)
            state, _, done = init_env.step(action.cpu().numpy())
            
            if done.all():
                break

        makespans = init_env.current_makespan
        top_indices = np.argsort(makespans)[:sample_times]
        return makespans, top_indices

    elif method in ["RANDOM", "SPT", "FIFO", "MWKR"]:
        while True:
            actions = []
            for i in range(len(job_lengths_batch)):
                action = heuristic_select_action(method, init_env, instance_idx=i)
                actions.append(action)
            actions = np.array(actions)
            state, _, done = init_env.step(actions)
            
            if done.all():
                break
        
        makespans = init_env.current_makespan
        top_indices = np.argsort(makespans)[:sample_times]
        return makespans, top_indices
    
    else:
        raise ValueError(f"Unknown initialization method: {method}")


def evaluate_actions(env, actions, n_processes):
    batch_size = len(actions)
    graphs_for_eval = [[] for _ in range(batch_size)]
    durations_for_eval = np.repeat(env.durations, n_processes, axis=0)
    current_graphs = copy.deepcopy(env.current_graphs)
    machine_subgraphs = copy.deepcopy(env.sub_graphs_mc)
    durations = copy.deepcopy(env.durations)
    ops_job_mapping = copy.deepcopy(env.opes_appertain_batch)
    origin_proc_times = copy.deepcopy(env.origin_proc_times_batch)
    machine_sequences = copy.deepcopy(env.process_lists)
    for instance_idx, (instance_actions, graph, mc_graph, duration, ops_mapping, proc_times, seq_list) in enumerate(zip(actions, current_graphs, machine_subgraphs, durations, ops_job_mapping, origin_proc_times, machine_sequences)):
        eval_start_idx = instance_idx * n_processes
        for action_idx, action in enumerate(instance_actions):
            graph_copy, _ = change_nxgraph_topology(
                action, graph, mc_graph, duration, env.n_oprs,
                ops_mapping, proc_times, seq_list,
                delete_node_v, insert_v_before
            )
            graphs_for_eval[instance_idx].append(graph_copy)

            if action != [0, 0, 0]:
                O_m, _, M_k = action
                durations_for_eval[eval_start_idx + action_idx, O_m] = origin_proc_times[instance_idx, O_m - 1, M_k]
    durations_tensor = torch.from_numpy(durations_for_eval.reshape(-1, 1))
    pyg_batch = Batch.from_data_list([from_networkx(graph) for instance_graphs in graphs_for_eval for graph in instance_graphs])
    _, _, _, makespans = env.eva.forward(pyg_batch.edge_index, duration=durations_tensor, num_opes=env.n_oprs)
    makespans = makespans.cpu().numpy()
    actions_idx = [np.argmin(makespans[i * n_processes: (i + 1) * n_processes]) for i in range(batch_size)]
    selected_actions = [actions[i][idx] for i, idx in enumerate(actions_idx)]
    return selected_actions, actions_idx




def main():
    args = get_config()
    setup_seed(args.seed_test)

    model_j = 10  
    model_m = 5
    pretrained_model = f'./checkpoints/{args.model_type}_{model_j}x{model_m}.pth'
    n_processes = args.n_processes
    cap_horizon = 400
    performance_milestones = [10, 50, 100, 200, 400]
    memory_params, model_params, train_params = setup_params(args)
    sample_times = 20
    sample_times_init = 100

    print("=" * 60)
    print("L2S-FJSP Testing")
    print("=" * 60)
    print(f"Device: {args.device}")
    print(f"Number of processes: {n_processes}")
    print(f"Improvement iterations: {cap_horizon}")
    print(f"Loading model: {pretrained_model}")
    test_dataset = 'SD2'  # 'SD1', 'SD2', 'BenchData'
    test_subdata = '10x5+mix'  # e.g., '10x5+mix', '15x10+mix', 'Hurink_rdata'
    test_data_path = os.path.join('data', test_dataset, test_subdata)
    print(f"Test dataset: {test_dataset}/{test_subdata}")
    test_job_lengths, test_op_pts = load_instances_from_directory(test_data_path)
    print(f"Loaded {len(test_job_lengths)} test instances")
    print("=" * 60)

    if args.init_method == "DANIEL":
        ppo_daniel = PPO_initialize()
    else:
        ppo_daniel = None
    model = PPO(model_params, train_params, num_envs=sample_times)
    memories = PPOMemory()
    model.policy.load_state_dict(torch.load(pretrained_model, map_location=args.device))
    model.policy_old.load_state_dict(torch.load(pretrained_model, map_location=args.device))
    batch_data = BatchGraph(args.device)
    
    print("\nStarting testing...") 
    best_results_each_ins, inference_time_each_ins, init_results_each_ins = [], [], []
    # pro_all_itr_res, pro_all_itr_time = [], [] 

    for inst_idx, (job_length, op_pt) in tqdm(enumerate(zip(test_job_lengths, test_op_pts)), total=len(test_job_lengths), file=sys.stdout, desc="Testing progress", colour='blue'):
        test_best_result, test_time, best_init = [], [], []
        n_jobs, n_machines, n_opes = job_length.shape[0], op_pt.shape[1], op_pt.shape[0]
        job_lengths_batch = np.tile(np.expand_dims(job_length, axis=0), (sample_times_init, 1))
        op_pts_batch = np.tile(np.expand_dims(op_pt, axis=0), (sample_times_init, 1, 1))
        init_env = FJSPEnvForSameOpNums(n_jobs, n_machines)
        env_test = FJSPNopt2(n_job=n_jobs, n_mch=n_machines, low=args.pt_low, high=args.pt_high, tabu=args.tabu, reward_type=args.reward_type, memory_params=memory_params, testing=True)
        makespans, top_indices = generate_initial_solution(job_lengths_batch, op_pts_batch, init_env=init_env, ppo_daniel=ppo_daniel, method=args.init_method, sample_times=sample_times)
        best_init.append(np.min(makespans))
        print("\nInitial best Performance:{}".format(np.min(makespans)))
        states, feasible_actions, _ = env_test.reset(init_env=init_env, instance_idx=top_indices)
        # pro_each_itr_res, pro_each_itr_time = [np.min(makespans)], [0]
        start_time = time.time()
        with torch.no_grad():
            while env_test.itr < cap_horizon:
                ope_mch_adj_matrix = torch.tensor(copy.deepcopy(env_test.ope_mch_adj_matrix), dtype=torch.float32)
                batch_data.wrapper(*states)
                actions, _, _ = model.policy.act(batch_data, feasible_actions, n_processes, ope_mch_adj_matrix, memories, use_sampling=True, is_training=False)
                selected_actions, _ = evaluate_actions(env_test, actions, n_processes)
                states, _, feasible_actions, _ = env_test.step(selected_actions, n_processes)
                
                DRL_result_best = env_test.incumbent_objs.squeeze().numpy().min()
                # pro_each_itr_res.append(DRL_result_best)
                # pro_each_itr_time.append((time.time() - start_time) / sample_times)
                for log_horizon in performance_milestones:
                    if env_test.itr == log_horizon:
                        test_best_result.append(DRL_result_best)
                        test_time.append((time.time() - start_time) / sample_times)
                        print(f"For testing steps: {env_test.itr}    DRL best results: {DRL_result_best}    DRL results takes: {((time.time() - start_time) / sample_times):.6f} per instance.")
                

        # pro_all_itr_res.append(np.stack(pro_each_itr_res))
        # pro_all_itr_time.append(np.stack(pro_each_itr_time))

        best_results_each_ins.append(np.stack(test_best_result))
        inference_time_each_ins.append(np.stack(test_time))
        init_results_each_ins.append(np.stack(best_init))
        print(f"Tested {inst_idx + 1} instances, Mean init results: {np.mean(init_results_each_ins, axis=0)}, Mean testing results: {np.mean(np.stack(best_results_each_ins, axis=0), axis=0)}")
        print(f"Mean testing times: {np.mean(np.stack(inference_time_each_ins, axis=0), axis=0)}")
        # np.save("mean_result_{}pro_{}x{}.npy".format(num_processes, p_j,p_m), np.mean(np.stack(pro_all_itr_res), axis=0))
        # np.save("mean_time_{}pro_{}x{}.npy".format(num_processes, p_j,p_m), np.mean(np.stack(pro_all_itr_time), axis=0))

if __name__ == '__main__':
    main()
