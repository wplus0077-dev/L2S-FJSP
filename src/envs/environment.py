import copy
import os
import sys
import random
import torch.nn.functional as F
from .memory import Memory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
import networkx as nx
from .message_passing_evl import Evaluator
import matplotlib.pyplot as plt


class BatchGraph:
    def __init__(self, dev):
        self.x = None
        self.y = None
        self.edge_index_pc = None
        self.edge_index_mc = None
        self.batch = None
        self.mem_info = None
        self.device = torch.device(dev)

    def wrapper(self, x, y, edge_index_pc, edge_index_mc, batch, mem_info):
        device = self.device
        self.x = x.clone().to(device)
        self.y = y.clone().to(device)
        self.edge_index_pc = torch.from_numpy(np.copy(edge_index_pc)).to(device)
        self.edge_index_mc = edge_index_mc
        self.batch = torch.from_numpy(np.copy(batch)).to(device)
        self.mem_info = torch.from_numpy(np.copy(mem_info)).to(device)

    def clean(self):
        self.x = None
        self.y = None
        self.edge_index_pc = None
        self.edge_index_mc = None
        self.batch = None
        self.mem_info = None


def delete_node_v(v, G, G_mc, n_operations, duration, opes_appertain):
    S = [s for s in G_mc.predecessors(v) if s != 0]  # Possibly on the same job
    T = [t for t in G_mc.successors(v) if t != n_operations + 1]
    s = S[0] if len(S) != 0 else None
    t = T[0] if len(T) != 0 else None
    if s is not None:
        # Remove the machine-precedence constraint; but if it is also the job precedence, do not remove it from G
        G_mc.remove_edge(s, v)
        if opes_appertain[s - 1] != opes_appertain[v - 1]:
            G.remove_edge(s, v)
        if opes_appertain[s - 1] == opes_appertain[v - 1] and abs(s - v) != 1:
            G.remove_edge(s, v)
    else:
        pass
    if t is not None:
        G_mc.remove_edge(v, t)
        if opes_appertain[t - 1] != opes_appertain[v - 1]:
            G.remove_edge(v, t)
        if opes_appertain[t - 1] == opes_appertain[v - 1] and abs(t - v) != 1:
            G.remove_edge(v, t)
    else:
        pass
    if (s is not None) and (t is not None):  # Add edge from s to t
        G_mc.add_edge(s, t, weight=np.take(duration, s))
        G.add_edge(s, t, weight=np.take(duration, s))
    return

def insert_v_before(v, node, machine_k, G, G_mc, origin_proc_times, n_operations, process_list, opes_appertain):
    # Insert to the end of the machine sequence
    if node == n_operations + 1:
        if len(process_list[machine_k]) == 0:
            return
        last_node_inK = process_list[machine_k][-1] + 1
        G.add_edge(last_node_inK, v, weight=origin_proc_times[last_node_inK - 1][machine_k].item())
        G_mc.add_edge(last_node_inK, v, weight=origin_proc_times[last_node_inK - 1][machine_k].item())
        return

    S = [s for s in G_mc.predecessors(node) if s != 0]
    s = S[0] if len(S) != 0 else None
    G.add_edge(v, node, weight=origin_proc_times[v - 1][machine_k].item())
    G_mc.add_edge(v, node, weight=origin_proc_times[v - 1][machine_k].item())
    if s is not None:
        G.add_edge(s, v, weight=origin_proc_times[s - 1][machine_k].item())
        G_mc.add_edge(s, v, weight=origin_proc_times[s - 1][machine_k].item())
        G_mc.remove_edge(s, node)
        if opes_appertain[s - 1] != opes_appertain[node - 1]:  # Job predecessor cannot be removed
            G.remove_edge(s, node)
        if opes_appertain[s - 1] == opes_appertain[node - 1] and abs(s - node) != 1:  # Although in the same job, if not adjacent, remove the edge
            G.remove_edge(s, node)
    return


class FJSPNopt2:
    def __init__(self, n_job, n_mch, low, high, tabu=False, memory_params=None, testing=True, reward_type='yaoxin', fea_norm_const=1000):
        self.n_job = n_job
        self.n_mch = n_mch
        self.n_oprs = None
        self.sequce_norm_const = None
        self.low = low
        self.high = high
        self.instances = None
        self.adj_mat_pc = None   # Precedence constraint adjacency matrix within jobs.
        self.adj_mat_mc = None   # Processing order adjacency matrix on machines.
        self.durations = None    # Processing time of each operation (including dummy nodes).
        self.itr = 0
        self.sub_graphs_mc = None   # Machine constraint subgraphs.
        self.current_graphs = None  # Constraint graph of current schedule solution.
        self.current_objs = None
        self.incumbent_objs = None
        self.TM_batch = None     # Tabu matrix.
        self.tabu = tabu
        self.reward_type = reward_type
        self.fea_norm_const = fea_norm_const
        self.memory_params = memory_params
        self.memory = None
        self.testing = testing
        self.eva = Evaluator()


    def _adj_mat_pc(self,num_ope_biases_batch, end_ope_biases_batch):
        """
        Create adjacent matrix for precedence constraints
        """
        adj_mat_pc = np.eye(self.n_oprs, k=-1, dtype=int)
        num_ope_biases = num_ope_biases_batch[0]
        end_ope_biases = end_ope_biases_batch[0]
        adj_mat_pc[num_ope_biases] = 0
        adj_mat_pc = np.pad(adj_mat_pc, 1, 'constant', constant_values=0)
        adj_mat_pc[[i+1 for i in num_ope_biases], 0] = 1
        adj_mat_pc[-1, [i+1 for i in end_ope_biases]] = 1
        adj_mat_pc = np.transpose(adj_mat_pc)
        return adj_mat_pc


    def _gen_moves(self, G, G_mc, mch_mat, duration, opes_appertain, origin_ope_ma_adj,
                   process_list, head_time, tail_time, TM=None):
        """
        Generate feasible moves using k-insertions neighborhood (N-opt2).
        """
        # Extract critical path (excluding virtual start and end nodes)
        critical_path = nx.dag_longest_path(G)[1:-1]
        critical_operations = np.array(critical_path)

        all_moves = []

        # Iterate over each critical operation
        for v in critical_operations:
            fv = []  # All feasible moves for operation v

            # Get feasible machines for operation v
            feasible_machines = np.where(origin_ope_ma_adj[v - 1] == 1)[0]

            for machine_k in feasible_machines:
                # Skip current machine (N-opt2: only consider re-insertion to different machines)
                if machine_k == mch_mat[v - 1]:
                    continue

                fvk = []
                machine_sequence = process_list[machine_k]
                # Find feasible insertion positions using binary search
                pos_l_r = self.findLandR(v, machine_sequence, head_time, tail_time, G, G_mc, opes_appertain, duration)
                # Get candidate target nodes for insertion
                insertion_targets = self.get_pairs_right(machine_sequence, pos_l_r)[0]

                # Generate moves and filter by tabu list
                for target_node in insertion_targets:
                    if not self.tabu or TM[v - 1][target_node - 1] <= self.itr:
                        fvk.append([v, target_node, machine_k])

                fv.append(fvk)

            all_moves.append(fv)

        flattened_moves = [move for v_moves in all_moves for machine_moves in v_moves for move in machine_moves]
        return flattened_moves

    def show_state(self, G, batch_idx):
        G_tmp = G.copy()
        x_ops = np.pad(np.tile(np.arange(1, self.n_mch + 1, 1), self.n_job), (1, 1), 'constant', constant_values=[0, self.n_mch + 1])
        y_ops = np.pad(np.arange(self.n_job, 0, -1).repeat(self.n_mch), (1, 1), 'constant', constant_values=np.median(np.arange(self.n_job, 0, -1)))
        pos = dict((n, (x, y)) for n, x, y in zip(G_tmp.nodes(), x_ops, y_ops))

        machine_y = self.n_job + 2
        for m in range(self.n_mch):
            machine_id = f"M{m + 1}"
            machine_x = m + 1
            pos[machine_id] = (machine_x, machine_y)
            first_op = self.process_lists[batch_idx][m][0]+1
            G_tmp.add_edge(machine_id, first_op)

        plt.figure(figsize=(15, 10))
        plt.tight_layout()
        nx.draw_networkx_edge_labels(G_tmp, pos=pos)
        nx.draw(G_tmp, pos=pos, with_labels=True, arrows=True, connectionstyle='arc3, rad = 0.1')
        plt.show()



    def dag2pyg(self, nx_graphs, actions):
        n_operations = self.n_oprs
        edge_indices_pc = []
        edge_indices_mc = []
        edge_mc_dict = {i: [] for i in range(len(actions))}
        adj_mat_mc_batch = []

        for i, G_mc in enumerate(nx_graphs):
            adj_mat_mc = nx.adjacency_matrix(G_mc, weight=None).todense()
            adj_mat_mc_batch.append(adj_mat_mc)
            edge_indices_pc.append(np.vstack(np.nonzero(self.adj_mat_pc)) + (n_operations + 2) * i)
            edge_indices_mc.append(np.vstack(np.nonzero(adj_mat_mc)) + (n_operations + 2) * i)
            edge_mc_dict[i].append(np.vstack(np.nonzero(adj_mat_mc)) + (n_operations + 2) * i)

        edge_indices_pc = np.concatenate(edge_indices_pc, axis=-1)
        edge_indices_mc = np.concatenate(edge_indices_mc, axis=-1)
        adj_mat_mc_batch = np.stack(adj_mat_mc_batch, axis=0)

        for i in range(self.batch_size):
            if actions[i] == [0, 0, 0]:
                continue
            self.durations[i, actions[i][0]] = copy.deepcopy(self.origin_proc_times_batch[i, actions[i][0] - 1, actions[i][2]])
        durations = self.durations.reshape(-1, 1)
        est, lst, tail_time, make_span = self.eva.forward(edge_index=np.concatenate([edge_indices_pc, edge_indices_mc], axis=-1), duration=durations, num_opes=self.n_oprs)

        x = torch.cat([torch.tensor(durations, device=est.device) / self.high, est / self.fea_norm_const, lst / self.fea_norm_const], dim=-1)
        batch = np.repeat(np.arange(self.batch_size, dtype=np.int64), repeats=self.n_oprs + 2)
        head_time = est.reshape(self.batch_size, -1)
        tail_time = tail_time.reshape(self.batch_size, -1)

        return x, edge_indices_pc, batch, make_span, edge_mc_dict, head_time, tail_time, adj_mat_mc_batch

    def change_nxgraph_topology(self, actions, plot=False):
        """
        Update the nx graph topology according to the actions.
        """
        for i, (action, G, G_mc, opes_appertain, duration, origin_proc_times, process_list) in enumerate(zip(actions, self.current_graphs, self.sub_graphs_mc, self.opes_appertain_batch, self.durations, self.origin_proc_times_batch, self.process_lists)):
            if action == [0, 0, 0]:
                continue
            # Remove operation v
            delete_node_v(action[0], G, G_mc, self.n_oprs, duration,opes_appertain)
            # Insert operation v
            insert_v_before(action[0], action[1],action[2], G, G_mc,origin_proc_times,self.n_oprs,process_list,opes_appertain)
            if plot:
                self.show_state(G, i)

    def step(self, actions, n_processes, plot=False):
        """
        Execute actions and update environment state
        """
        # Save current solution to memory
        self.memory.save_in_memory(self.incidence_matrix_L, actions)

        # Apply actions to modify graph topology
        self.change_nxgraph_topology(actions, plot)

        # Convert graphs to PyG format and compute makespan
        x, edge_indices_pc, batch, makespan, edge_mc_dict, head_time, tail_time, adj_mc_batch = self.dag2pyg(
            self.sub_graphs_mc, actions
        )

        # ========== Compute Rewards ==========
        if self.reward_type == 'consecutive':
            # Reward based on improvement from previous makespan
            reward = self.current_objs - makespan
        elif self.reward_type == 'yaoxin':
            # Reward based on improvement from best makespan (0 if worse)
            reward = torch.where(
                self.incumbent_objs - makespan > 0,
                self.incumbent_objs - makespan,
                torch.tensor(0, dtype=torch.float32, device=makespan.device)
            )
        else:
            raise ValueError(f'Invalid reward_type: {self.reward_type}. Must be "yaoxin" or "consecutive".')

        # Update best and current makespans
        self.incumbent_objs = torch.where(makespan < self.incumbent_objs, makespan, self.incumbent_objs)
        self.current_objs = makespan

        # ========== Update Tabu List ==========
        if self.tabu:
            for batch_idx, (action, tabu_matrix, graph, ope_machine_adj) in enumerate(
                zip(actions, self.TM_batch, self.current_graphs, self.origin_ope_ma_adj_batch)
            ):
                if action == [0, 0, 0]:
                    continue

                O_m, O_n, _ = action
                critical_path_length = len(nx.dag_longest_path(graph))
                num_available_machines = np.sum(ope_machine_adj[O_m - 1])
                tabu_tenure = (self.itr + critical_path_length + num_available_machines) // n_processes
                tabu_matrix[O_m - 1][O_n - 1] = tabu_tenure

        # ========== Update Environment State ==========
        self.adj_mat_mc = adj_mc_batch
        self.head_time_batch = head_time
        self.tail_time_batch = tail_time

        for batch_idx, action in enumerate(actions):
            if action != [0, 0, 0]:
                O_m, _, M_k = action
                # Update operation duration on new machine
                self.durations[batch_idx, O_m] = self.origin_proc_times_batch[batch_idx, O_m - 1, M_k]
                # Update operation-machine adjacency and process lists
                self.change_adj_matrix_and_process_lists(batch_idx=batch_idx, actions=actions)
                # Update machine assignment
                self.mch_mat_batch[batch_idx][O_m - 1] = M_k

        # Recompute incidence_matrix_L after updating all process_lists
        self.incidence_matrix_L = self.compute_incidence_matrix()

        self.itr += 1

        # ========== Compute Memory Penalty ==========
        mem_info, avg_similarity, max_similarity = self.memory.get_knn(
            self.incidence_matrix_L
        )

        # ========== Prepare Next State ==========
        # Compute feasible actions for next step
        feasible_actions, done_flags = self.feasible_actions()

        # Compute node features
        proc_times_batch = self.origin_proc_times_batch * self.ope_mch_adj_matrix[:, 1:-1, :]
        sequence_features, job_time_features = self.get_dynamic_x_feature(
             proc_times_batch, self.opes_appertain_batch, x.device
        )

        x = torch.cat([
            x,
            sequence_features / self.sequce_norm_const,
            job_time_features / self.fea_norm_const,
            self.static_feature_x[0] / self.high,
            self.static_feature_x[1] / self.high,
            self.static_feature_x[2] / self.high,
            self.static_feature_x[3]
        ], dim=-1).reshape(self.batch_size, self.n_oprs + 2, -1).float()

        y = self.calculate_machine_features(
            self.ope_mch_adj_matrix[:, 1:-1, :],
            self.current_objs,
            self.current_graphs,
            x.device
        )

        # Prepare return values
        states = (x, y, edge_indices_pc, edge_mc_dict, batch, mem_info)
        rewards_dict = {
            'reward': reward,
            'avg_dist': (1 - avg_similarity)[:, None],
            'min_dist': (1 - max_similarity)[:, None]
        }

        return states, rewards_dict, feasible_actions, ~done_flags

    def step_for_rules(self, actions, flag_need_restart, batch_memory, plot=False):
        self.change_nxgraph_topology(actions, plot)
    
        if flag_need_restart is not None and batch_memory is not None:
            for i, flag in enumerate(flag_need_restart):
                if flag:  # random restart from long-term memory
                    self.current_graphs[i], self.sub_graphs_mc[i], actions[i], self.durations[i], self.process_lists[i], self.mch_mat_batch[i], self.ope_mch_adj_matrix[i]= copy.deepcopy(random.choice(batch_memory[i].mem))
        
        x, edge_indices_pc, batch, makespan, edge_mc_dict, head_time, tail_time, adj_mc_batch = self.dag2pyg(self.sub_graphs_mc, actions)
        self.incumbent_objs = torch.where(makespan < self.incumbent_objs, makespan, self.incumbent_objs)
        self.current_objs = makespan
        self.adj_mat_mc = adj_mc_batch
        self.head_time_batch = head_time
        self.tail_time_batch = tail_time
        
        for batch_idx, action in enumerate(actions):
            if action != [0, 0, 0]:
                O_m, _, M_k = action
                self.durations[batch_idx, O_m] = self.origin_proc_times_batch[batch_idx, O_m - 1, M_k]
                self.change_adj_matrix_and_process_lists(batch_idx=batch_idx, actions=actions)
                self.mch_mat_batch[batch_idx][O_m - 1] = M_k

        self.itr += 1
        feasible_actions, done_flags = self.feasible_actions()

        states = (x, edge_indices_pc, edge_mc_dict, batch)
        return states, feasible_actions

    def reset(self, init_env, instance_idx=None, plot=False):
        self.n_oprs = init_env.number_of_ops
        self.sequce_norm_const = self.n_oprs // self.n_mch

        if instance_idx is None:
            # Training mode
            self.batch_size = init_env.number_of_envs
            self.adj_mat_pc = self._adj_mat_pc(init_env.job_first_op_id, init_env.job_last_op_id)  # Precedence constraint adjacency matrix of jobs
            self.origin_proc_times_batch = init_env.true_op_pt  # Processing time matrix between operations and machines
            self.origin_ope_ma_adj_batch = init_env.process_relation  # boolean
            self.opes_appertain_batch = init_env.opes_appertain_batch
            self.process_lists = copy.deepcopy(init_env.process_list)  # Processing sequence of operations on each machine for all instances (excluding virtual nodes)
            true_process_relation = init_env.true_process_relation
            job_first_op_id = init_env.job_first_op_id
        else:
            # Testing mode: select specific instances
            self.batch_size = instance_idx.shape[0]
            self.adj_mat_pc = self._adj_mat_pc(init_env.job_first_op_id[instance_idx],init_env.job_last_op_id[instance_idx])
            self.origin_proc_times_batch = init_env.true_op_pt[instance_idx]
            self.origin_ope_ma_adj_batch = init_env.process_relation[instance_idx]
            self.opes_appertain_batch = init_env.opes_appertain_batch[instance_idx]
            self.process_lists = copy.deepcopy([init_env.process_list[i] for i in instance_idx])
            true_process_relation = init_env.true_process_relation[instance_idx]
            job_first_op_id = init_env.job_first_op_id[instance_idx]

        (x, y, edge_indices_pc, edge_mc_dict, batch), current_graphs, sub_graphs_mc, make_span, durations, head_time, tail_time, adj_mat_mc_batch, mch_mat_batch, static_feature = self._rules_solver(true_process_relation, job_first_op_id, plot=plot)
        self.static_feature_x = static_feature
        # The following will change in each step
        self.durations = copy.deepcopy(durations)
        self.head_time_batch = copy.deepcopy(head_time)
        self.tail_time_batch = copy.deepcopy(tail_time)
        self.mch_mat_batch = copy.deepcopy(mch_mat_batch)
        self.sub_graphs_mc = copy.deepcopy(sub_graphs_mc)
        self.current_graphs = copy.deepcopy(current_graphs)
        self.current_objs = make_span
        self.incumbent_objs = make_span
        self.itr = 0
        self.adj_mat_mc = copy.deepcopy(adj_mat_mc_batch)
        zero_row = np.zeros((self.batch_size, 1, self.n_mch))
        self.ope_mch_adj_matrix = np.concatenate(
            (zero_row, true_process_relation, zero_row), 
            axis=1
        )
        
        # Initialize a tabu matrix for each instance
        # Each TM has shape (num_ops, num_ops + 1): each row represents each operation (excluding start/end nodes), and each column represents each operation (excluding start node)
        self.TM_batch = [[[-1 for _ in range(self.n_oprs + 1)] for _ in range(self.n_oprs)] for _ in
                         range(self.batch_size)]
        self.incidence_matrix_L = self.compute_incidence_matrix()

        feasible_actions, flag = self.feasible_actions()

        # Initialize memory
        self.memory = Memory(
            num_node=self.n_oprs,
            num_mch=self.n_mch,
            k=self.memory_params['k'],
            memory_size=self.memory_params['memory_size'],
            memory_type=self.memory_params['memory_type']
        )

        # Initialize memory info, stores aggregated info of the top-k most similar actions in memory
        mem_info = np.zeros((self.batch_size, 3), dtype=np.float32)
        return (x, y, edge_indices_pc, edge_mc_dict, batch, mem_info), feasible_actions, ~flag

    def _rules_solver(self, ope_ma_adj_batch, num_ope_biases_batch, plot=False):
        """
        Parse the initial scheduling solution and return a series of feature information
        """
        proc_time_batch = self.origin_proc_times_batch * ope_ma_adj_batch
        edge_indices_pc = []
        edge_indices_mc = []
        edge_mc_dict = {i: [] for i in range(self.batch_size)}
        durations = []
        current_graphs = []
        sub_graphs_mc = []
        adj_mat_mc_batch = []
        mch_mat_batch = []
        for i, matrix_proc_time in enumerate(proc_time_batch):
            mch_mat = np.argmax(matrix_proc_time, axis=1)
            mch_mat_batch.append(mch_mat)
            adj_mat_mc = np.zeros(shape=[self.n_oprs, self.n_oprs], dtype=int)
            opIDsOnMchs = self.process_lists[i]
            # Build adjacency matrix on machines
            for machine_op_ids in opIDsOnMchs:
                for m in range(len(machine_op_ids) - 1):
                    current_op = machine_op_ids[m]
                    next_op = machine_op_ids[m + 1]
                    adj_mat_mc[next_op, current_op] = 1

            # prepare augmented adj, augmented dur, and G
            adj_mat_mc = np.pad(adj_mat_mc, ((1, 1), (1, 1)), 'constant', constant_values=0)
            adj_mat_mc = np.transpose(adj_mat_mc)  # convert input adj from column pointing to row, to, row pointing to column
            adj_mat_mc_batch.append(adj_mat_mc)
            # adj_all = self.adj_mat_pc + adj_mat_mc  # Combine job precedence constraints and machine constraints
            adj_all = np.maximum(self.adj_mat_pc, adj_mat_mc)  # Ensures no value becomes 2

            dur_mat = np.max(matrix_proc_time, axis=1, keepdims=True)
            dur_mat = np.pad(dur_mat, ((1, 1), (0, 0)), 'constant', constant_values=0).repeat(self.n_oprs + 2, axis=1)
            edge_weight = np.multiply(adj_all, dur_mat)
            G = nx.from_numpy_array(edge_weight, parallel_edges=False, create_using=nx.DiGraph)  # create nx.DiGraph
            G.add_weighted_edges_from([(0, k + 1, 0) for k in num_ope_biases_batch[i]])
            current_graphs.append(G)
            G_mc = nx.from_numpy_array(adj_mat_mc, parallel_edges=False, create_using=nx.DiGraph)
            sub_graphs_mc.append(G_mc)

            if plot:
                self.show_state(G, i)

            # Extract precedence edges into indices, each index is offset by instance index to form a global graph
            edge_indices_pc.append(np.vstack(np.nonzero(self.adj_mat_pc)) + (self.n_oprs + 2) * i)
            edge_indices_mc.append(np.vstack(np.nonzero(adj_mat_mc)) + (self.n_oprs + 2) * i)
            edge_mc_dict[i].append(np.vstack(np.nonzero(adj_mat_mc)) + (self.n_oprs + 2) * i)
            durations.append(dur_mat[:, 0])

        edge_indices_pc = np.concatenate(edge_indices_pc, axis=-1)
        edge_indices_mc = np.concatenate(edge_indices_mc, axis=-1)
        durations = np.concatenate(durations, axis=0).reshape(-1, 1)
        adj_mat_mc_batch = np.stack(adj_mat_mc_batch, axis=0)
        mch_mat_batch = np.stack(mch_mat_batch, axis=0)
        # Compute earliest start time, latest start time, tail time, and makespan via message passing evaluator
        est, lst, tail_time, make_span = self.eva.forward(edge_index=np.concatenate([edge_indices_pc, edge_indices_mc], axis=-1), duration=durations, num_opes=self.n_oprs)

        squence_on_mch, op_match_job_time = self.get_dynamic_x_feature(proc_time_batch, self.opes_appertain_batch, est.device)
        static_feature = self.get_static_x_feature(est.device)  # (min_proc_time, avg_proc_time, span_proc_time, schedulable_machine_ratio)
        x = torch.cat([torch.tensor(durations, device=est.device) / self.high, est / self.fea_norm_const, lst / self.fea_norm_const, squence_on_mch/self.sequce_norm_const, op_match_job_time/self.fea_norm_const,
                       static_feature[0]/self.high, static_feature[1]/self.high, static_feature[2]/self.high, static_feature[3]], dim=-1).reshape(self.batch_size, self.n_oprs +2, -1).float()
        batch = np.repeat(np.arange(self.batch_size, dtype=np.int64), repeats=self.n_oprs + 2)
        durations = durations.reshape(self.batch_size, -1)
        head_time = est.reshape(self.batch_size, -1)
        tail_time = tail_time.reshape(self.batch_size, -1)

        y = self.calculate_machine_features(ope_ma_adj_batch, make_span, current_graphs, est.device)
        return (x, y, edge_indices_pc, edge_mc_dict, batch), current_graphs, sub_graphs_mc, make_span, durations, head_time, tail_time, adj_mat_mc_batch, mch_mat_batch, static_feature

    def feasible_actions(self):
        """
        Compute feasible action lists
        """
        actions = []
        feasible_actions_flag = []
        mch_mat_batch = self.mch_mat_batch  # Nopt2 will modify the machine assignment
        origin_ope_ma_adj_batch = self.origin_ope_ma_adj_batch
        opes_appertain_batch = self.opes_appertain_batch
        durations = self.durations
        process_lists = self.process_lists
        head_time_batch = self.head_time_batch
        tail_time_batch = self.tail_time_batch
        for i, (G,G_mc, mch_mat, duration, opes_appertain, origin_ope_ma_adj, process_list, head_time, tail_time, TM) in enumerate(zip(self.current_graphs,self.sub_graphs_mc, mch_mat_batch, durations,opes_appertain_batch,origin_ope_ma_adj_batch, process_lists,head_time_batch,tail_time_batch,self.TM_batch)):
            action = self._gen_moves(G=G,G_mc=G_mc, mch_mat=mch_mat, duration=duration, opes_appertain=opes_appertain, origin_ope_ma_adj=origin_ope_ma_adj, process_list=process_list, head_time=head_time, tail_time=tail_time, TM=TM)
            if len(action) != 0:
                actions.append(action)
                feasible_actions_flag.append(True)
            else:
                actions.append([[0, 0, 0]])
                feasible_actions_flag.append(False)

        return actions, np.array(feasible_actions_flag)[:, None]

    def findLandR(self, v, Q_k, head_time,tail_time, G, G_mc, opes_appertain, duration):
        """
        Identify the optimal insertion interval boundaries [L, R] for inserting
        operation v into the machine sequence Q_k using binary search.

        This method follows the k-insertion neighbourhood definition introduced in:

            Monaldo Mastrolilli and Luca Maria Gambardella.
            Effective neighbourhood functions for the flexible job shop problem.
            Journal of Scheduling, 2000.

        - The Rk contains operations x satisfying:   s(x) + p(x) > s(v)^-
        - The Lk contains operations x satisfying:   p(x) + t(x) > t(v)^-
          where s(v)^- and t(v)^- denote the head and tail times of v in the
          reduced graph G⁻ (i.e., the graph obtained after removing operation v).
        """
        v_s_, v_t_ = self.update_st_for_v(v, G,G_mc, opes_appertain,duration,head_time,tail_time)
        # pos_l_r[0]: index of the last operation in L_k  (−1 if L_k is empty)
        # pos_l_r[1]: index of the first operation in R_k (len(Q_k) if R_k is empty)
        pos_l_r = [None, None]
        if len(Q_k) > 0:
            # Find L_k
            low, high = 0, len(Q_k) - 1
            pos_l_r[0] = -1
            while low <= high:
                mid = (low + high) // 2
                if v_t_ < duration[Q_k[mid] + 1] + tail_time[Q_k[mid] + 1]:
                    pos_l_r[0] = mid
                    low = mid + 1
                else:
                    high = mid -1

            # Find R_k
            low, high = 0, len(Q_k) - 1
            pos_l_r[1] = len(Q_k)
            while low <= high:
                mid = (low + high) // 2
                if v_s_ >= head_time[Q_k[mid] + 1] + duration[Q_k[mid] + 1]:
                    low = mid + 1
                else:
                    pos_l_r[1] = mid
                    high = mid - 1
        return pos_l_r

    def update_st_for_v(self, v, G,G_mc, opes_appertain,duration,head_time,tail_time):
        """
        Compute the head and tail times of operation v in the reduced graph G^-
        """
        PJ = [s for s in G.predecessors(v) if s != 0 and opes_appertain[s - 1] == opes_appertain[v - 1]]  # Job predecessors of v
        # If multiple predecessors on the same job found (possible when one is a machine predecessor and another is a job predecessor),
        # remove those that are machine predecessors
        if len(PJ) > 1:
            PJ_machine = [s for s in G_mc.predecessors(v)]
            PJ = [x for x in PJ if x not in PJ_machine]
        SJ = [t for t in G.successors(v) if t != self.n_oprs + 1 and opes_appertain[t - 1] == opes_appertain[v - 1]]  # Job successors of v
        if len(SJ) > 1:
            SJ_machine = [t for t in G_mc.successors(v)]
            SJ = [x for x in SJ if x not in SJ_machine]

        pj = PJ[0] if len(PJ) != 0 else None
        sj = SJ[0] if len(SJ) != 0 else None
        if pj is None:  # pj is dummy start
            pj = 0
        if sj is None: # sj is dummy end
            sj = self.n_oprs + 1
        # Processing times of predecessor and successor
        p_pj, p_sj = duration[pj], duration[sj]
        # Head time of predecessor and tail time of successor
        s_pj, t_sj = head_time[pj],tail_time[sj]

        v_s_ = s_pj + p_pj
        v_t_ = p_sj + t_sj
        return v_s_, v_t_

    def get_pairs_right(self,Q_k, pos_l_r):
        """
         Compute the feasible insertion-target node list.
         v can be inserted after all the operations of Lk\Rk and before all the operations of Rk\Lk.
        """
        # Build the machine sequence with dummy node
        augmented_sequence = np.array(Q_k, dtype=int) + 1
        augmented_sequence = np.concatenate([[0], augmented_sequence, [self.n_oprs + 1]])

        if pos_l_r == [None, None]: # insert v at the end of the machine sequence — i.e., before the dummy T
            return [np.array([self.n_oprs + 1])]

        L_aug = pos_l_r[0] + 1
        R_aug = pos_l_r[1] + 1
        seq_len = len(augmented_sequence)

        # Target nodes are determined based on the action definition: v is inserted *before* these nodes.
        if R_aug == seq_len - 1:     # Rk is empty
            insertion_targets = augmented_sequence[L_aug + 1:]
        elif L_aug == 0:          # Lk is empty
            insertion_targets = augmented_sequence[1:R_aug + 1]
        elif L_aug < R_aug:
            insertion_targets = augmented_sequence[L_aug + 1:R_aug + 1]
        elif L_aug > R_aug:
            insertion_targets = augmented_sequence[R_aug:L_aug + 2]
        else:
            insertion_targets = augmented_sequence[L_aug:R_aug + 2]

        return [insertion_targets]
    def compute_incidence_matrix(self):
        incidence_matrix_L = np.zeros((self.batch_size, self.n_oprs, self.n_mch), dtype=np.float32)

        for batch_idx in range(self.batch_size):
            for machine_idx in range(self.n_mch):
                ops = self.process_lists[batch_idx][machine_idx]
                if len(ops) > 0:
                    positions = np.arange(1, len(ops) + 1, dtype=np.float32)
                    incidence_matrix_L[batch_idx, ops, machine_idx] = positions
        return incidence_matrix_L

    def change_adj_matrix_and_process_lists(self, batch_idx, actions):
        O_m, O_n, dst_machine = actions[batch_idx]
        adj_matrix = self.ope_mch_adj_matrix[batch_idx]
        src_machine = np.where(adj_matrix[O_m] == 1)[0].item()
        adj_matrix[O_m, src_machine] = 0  # Remove O_m from its old machine
        adj_matrix[O_m, dst_machine] = 1  # Assign O_m to the new machine

        process_list = self.process_lists[batch_idx]
        process_list[src_machine].remove(O_m - 1)  # Remove O_m from the old machine's list
        if actions[batch_idx][1] == self.n_oprs + 1:
            process_list[dst_machine].append(O_m - 1)  # If O_n is the dummy T, append to the end
        else:
            insert_pos = process_list[dst_machine].index(O_n - 1)
            process_list[dst_machine].insert(insert_pos, O_m - 1)

    def get_static_x_feature(self, device):
        origin_proc_times_batch = torch.tensor(self.origin_proc_times_batch, dtype=torch.float32, device=device)
        non_zero_mask = origin_proc_times_batch != 0

        min_proc_time = torch.min(origin_proc_times_batch.masked_fill(origin_proc_times_batch == 0, float('inf')),dim=-1).values

        sum_proc_time = torch.sum(origin_proc_times_batch * non_zero_mask, dim=-1)
        num_non_zero_machines = torch.sum(non_zero_mask, dim=-1).float()
        avg_proc_time = sum_proc_time / num_non_zero_machines

        max_proc_time = torch.max(origin_proc_times_batch, dim=-1).values
        span_proc_time = max_proc_time - min_proc_time

        num_schedulable_machines = torch.sum(non_zero_mask, dim=-1)
        total_machines = origin_proc_times_batch.shape[-1]
        schedulable_machine_ratio = num_schedulable_machines / total_machines

        min_proc_time = F.pad(min_proc_time, (1, 1), "constant", 0).reshape(-1,1)
        avg_proc_time = F.pad(avg_proc_time, (1, 1), "constant", 0).reshape(-1,1)
        span_proc_time = F.pad(span_proc_time, (1, 1), "constant", 0).reshape(-1,1)
        schedulable_machine_ratio = F.pad(schedulable_machine_ratio, (1, 1), "constant", 0).reshape(-1,1)

        return (min_proc_time, avg_proc_time, span_proc_time, schedulable_machine_ratio)

    def get_dynamic_x_feature(self, proc_times_batch, opes_appertain_batch, device):
        seq_on_mch = self.get_seq_on_mch(device)

        job_total_times_per_operation = self.compute_job_total_times(
            proc_times_batch,
            opes_appertain_batch,
            device
        )
        return seq_on_mch, job_total_times_per_operation
    def compute_job_total_times(self, proc_times_batch, opes_appertain_batch, device):
        """
         Compute total processing time of parent job.
        """
        valid_proc_times = np.max(proc_times_batch, axis=-1)  # (batch, n_ops)

        # Total processing time per job
        job_total_times = np.zeros((self.batch_size, self.n_job), dtype=np.float32)
        np.add.at(
            job_total_times,
            (np.arange(self.batch_size)[:, None], opes_appertain_batch),
            valid_proc_times
        )
        job_total_times = torch.tensor(job_total_times, dtype=torch.float32, device=device)

        # For each operation, retrieve its parent job’s total processing time
        job_total_times_per_operation = job_total_times[
            torch.arange(self.batch_size).unsqueeze(1),
            opes_appertain_batch
        ]

        # Pad with dummy nodes
        job_total_times_per_operation = F.pad(
            job_total_times_per_operation,
            (1, 1),
            "constant",
            0
        ).reshape(-1, 1)

        return job_total_times_per_operation

    def get_seq_on_mch(self, dev):
        """
        Compute the scheduling order on Machine
        """
        seq_order = torch.zeros((self.batch_size, self.n_oprs + 2), device=dev)

        for b in range(self.batch_size):
            machine_operation_counts = []
            for m in range(self.n_mch):
                ops_on_machine = self.process_lists[b][m]

                for order_idx, op_id in enumerate(ops_on_machine, start=1):
                    seq_order[b, op_id + 1] = order_idx

                machine_operation_counts.append(len(ops_on_machine))

            # End dummy node
            seq_order[b, -1] = max(machine_operation_counts) + 1
        return seq_order.reshape(-1, 1)

    def calculate_machine_features(self, ope_ma_adj_batch, make_span, current_graphs, dev):
        utilization = self.calculate_utilization(ope_ma_adj_batch, make_span, dev)
        critical_ratio = self.calculate_critical_ratio(current_graphs, dev)
        used_capacity = self.calculate_used_capacity(dev)
        processing_efficiency = self.calculate_machine_processing_efficiency(ope_ma_adj_batch, dev)
        machine_features = torch.stack([utilization, critical_ratio, used_capacity, processing_efficiency], dim=-1).float()

        return machine_features

    def calculate_utilization(self, ope_ma_adj_batch, make_span, dev):
        actual_proc_times = self.origin_proc_times_batch*ope_ma_adj_batch
        total_processing_time_per_machine = np.sum(actual_proc_times, axis=1)
        utilization = torch.tensor(total_processing_time_per_machine, device=dev) / make_span
        return utilization

    def calculate_critical_ratio(self, current_graphs, dev):
        critical_ratios = []

        for instance, G in zip(self.process_lists, current_graphs):
            critical_path_ops = np.array(nx.dag_longest_path(G)[1:-1]) - 1
            critical_path_bool = np.zeros(self.n_oprs, dtype=bool)
            critical_path_bool[critical_path_ops] = True

            instance_ratios = [
                critical_path_bool[machine_ops].mean() if len(machine_ops) > 0 else 0.0
                for machine_ops in instance
            ]

            critical_ratios.append(instance_ratios)

        return torch.tensor(critical_ratios, device=dev, dtype=torch.float32)

    def calculate_used_capacity(self, dev):
        available_capacity_per_machine = np.sum(self.origin_proc_times_batch > 0, axis=1)
        available_capacity_per_machine = np.where(available_capacity_per_machine == 0, 1e-8, available_capacity_per_machine)
        used_capacity_per_machine = np.array([list(map(len, instance)) for instance in self.process_lists])
        used_capacity_ratio = used_capacity_per_machine / available_capacity_per_machine
        return torch.from_numpy(used_capacity_ratio).to(dev)

    def calculate_machine_processing_efficiency(self, ope_ma_adj_batch, dev):
        actual_proc_times = self.origin_proc_times_batch * ope_ma_adj_batch
        total_processing_time_per_machine = np.sum(actual_proc_times, axis=1)
        num_operations_per_machine = np.sum(ope_ma_adj_batch, axis=1)
        processing_efficiency = np.where(
            num_operations_per_machine > 0,
            total_processing_time_per_machine / num_operations_per_machine,
            np.zeros_like(total_processing_time_per_machine)
        )
        min_efficiency = np.min(processing_efficiency, axis=1, keepdims=True)
        max_efficiency = np.max(processing_efficiency, axis=1, keepdims=True)

        normalized_processing_efficiency = (processing_efficiency - min_efficiency) / (max_efficiency - min_efficiency)
        return torch.from_numpy(normalized_processing_efficiency).to(dev)