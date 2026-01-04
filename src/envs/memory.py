"""
Memory module for storing and retrieving state-action pairs using k-NN.

Reference:
    MARCO: A Memory-Augmented Reinforcement Framework for Combinatorial Optimization
    Andoni I. Garmendia, Quentin Cappart, Josu Ceberio, Alexander Mendiburu
    Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence (IJCAI-24)
"""
import torch
import numpy as np


class Memory:
    def __init__(self, num_node, num_mch, k, memory_size=100000, memory_type='individual', device='cpu'):
        """
        Memory that saves State-Action pairs and returns aggregated actions from k-nearest neighbors

        Args:
            num_node: Number of operation nodes (excluding virtual nodes)
            num_mch: Number of machines
            k: Number of nearest neighbors for k-NN aggregation
            memory_size: Maximum number of states to store in memory
            memory_type: 'shared' (single memory for all instances) or 'individual' (one per instance)
            device: Device for tensor operations
        """
        self.memory_size = memory_size
        self.memory_type = memory_type
        self.k = k
        self.device = device
        self.num_nodes = num_node  # Number of operations (excluding virtual nodes)
        self.num_nodes_with_virtual = num_node + 2  # Include start and end virtual nodes
        self.num_machines = num_mch

        # Initialize memory storage based on type
        if memory_type == 'shared':
            # Single shared memory for all instances
            # Store incidence_matrix_L: (num_operations, num_machines)
            self.state_memory = np.zeros((0, self.num_nodes, self.num_machines))
            self.action_memory = np.zeros((0, 3), dtype=np.float32)
        else:
            # Separate memory for each instance (initialized dynamically)
            self.state_memory = []
            self.action_memory = []

        self.used_memory = 0

    def save_in_memory(self, incidence_matrices, actions):
        """
        Save state-action pairs to memory

        Args:
            incidence_matrices: Operation position matrices [batch_size, num_operations, num_machines]
            actions: List of actions [[O_m, O_n, M_k], ...] for each instance
        """
        batch_size = incidence_matrices.shape[0]
        action_array = np.array(actions, dtype=np.float32)

        if self.memory_type == 'shared':
            # ========== Shared Memory ==========
            if self.used_memory >= self.memory_size:
                # Memory full: remove oldest batch
                self.state_memory = np.roll(self.state_memory, -batch_size, axis=0)
                self.state_memory[-batch_size:] = incidence_matrices
                self.action_memory = np.roll(self.action_memory, -batch_size, axis=0)
                self.action_memory[-batch_size:] = action_array
            else:
                # Memory not full: append
                self.state_memory = np.concatenate([self.state_memory, incidence_matrices], axis=0)
                self.action_memory = np.concatenate([self.action_memory, action_array], axis=0)
                self.used_memory += batch_size

        else:
            # ========== Individual Memory ==========
            # Initialize memory banks on first call
            if not self.state_memory:
                self.state_memory = [
                    np.zeros((0, self.num_nodes, self.num_machines))
                    for _ in range(batch_size)
                ]
                self.action_memory = [np.zeros((0, 3), dtype=np.float32) for _ in range(batch_size)]

            for instance_idx in range(batch_size):
                if self.used_memory >= self.memory_size:
                    # Memory full: remove oldest entry
                    self.state_memory[instance_idx] = np.roll(self.state_memory[instance_idx], -1, axis=0)
                    self.state_memory[instance_idx][-1] = incidence_matrices[instance_idx]
                    self.action_memory[instance_idx] = np.roll(self.action_memory[instance_idx], -1, axis=0)
                    self.action_memory[instance_idx][-1] = action_array[instance_idx]
                else:
                    # Memory not full: append
                    self.state_memory[instance_idx] = np.concatenate([
                        self.state_memory[instance_idx],
                        incidence_matrices[instance_idx][None, :]
                    ], axis=0)
                    self.action_memory[instance_idx] = np.concatenate([
                        self.action_memory[instance_idx],
                        action_array[instance_idx][None, :]
                    ], axis=0)

            if self.used_memory < self.memory_size:
                self.used_memory += 1

    def get_knn(self, current_incidence_matrices):
        """
        Get k-nearest neighbors and aggregate their actions using soft voting

        Args:
            current_incidence_matrices: Current operation position matrices [batch_size, num_operations, num_machines]

        Returns:
            aggregated_actions: Aggregated actions [batch_size, 3] where each action is [O_m, O_n, M_k]
            avg_similarity: Average similarity to k-NN [batch_size]
            max_similarity: Max similarity to k-NN [batch_size]
        """
        batch_size = current_incidence_matrices.shape[0]
        k = min(self.used_memory, self.k)

        aggregated_actions = np.zeros((batch_size, 3), dtype=np.float32)
        avg_similarity = np.zeros(batch_size, dtype=np.float32)
        max_similarity = np.zeros(batch_size, dtype=np.float32)

        if self.memory_type == 'shared':
            # ========== Shared Memory ==========
            # Compute similarities: [batch_size, memory_size]
            similarities = np.sum(
                current_incidence_matrices[:, None, :, :] * self.state_memory[None, :, :, :],
                axis=(2, 3)
            )

            # Get top-k indices and similarities
            top_k_indices = np.argsort(-similarities, axis=1)[:, :k]  # [batch_size, k]
            top_k_similarities = np.take_along_axis(similarities, top_k_indices, axis=1)  # [batch_size, k]

            # Normalize similarities
            normalization_factor = float(self.num_nodes * self.num_machines)
            avg_similarity = np.mean(top_k_similarities, axis=1) / normalization_factor
            max_similarity = top_k_similarities[:, 0] / normalization_factor

            # Get k-nearest actions: [batch_size, k, 3]
            nearest_actions = self.action_memory[top_k_indices]

            # Soft voting aggregation
            weights = np.exp(top_k_similarities - np.max(top_k_similarities, axis=1, keepdims=True))
            weights /= np.sum(weights, axis=1, keepdims=True)

            # Weighted voting for each action component
            vote_O_m = np.zeros((batch_size, self.num_nodes_with_virtual), dtype=np.float32)
            vote_O_n = np.zeros((batch_size, self.num_nodes_with_virtual), dtype=np.float32)
            vote_M_k = np.zeros((batch_size, self.num_machines), dtype=np.float32)

            for instance_idx in range(batch_size):
                np.add.at(vote_O_m[instance_idx], nearest_actions[instance_idx, :, 0].astype(int), weights[instance_idx])
                np.add.at(vote_O_n[instance_idx], nearest_actions[instance_idx, :, 1].astype(int), weights[instance_idx])
                np.add.at(vote_M_k[instance_idx], nearest_actions[instance_idx, :, 2].astype(int), weights[instance_idx])

            aggregated_actions = np.stack([
                np.argmax(vote_O_m, axis=1),
                np.argmax(vote_O_n, axis=1),
                np.argmax(vote_M_k, axis=1)
            ], axis=1).astype(np.float32)

        else:
            # ========== Individual Memory ==========
            for instance_idx in range(batch_size):
                # Compute similarities to all states in this instance's memory
                similarities = np.sum(
                    current_incidence_matrices[instance_idx] * self.state_memory[instance_idx],
                    axis=(1, 2)
                )

                # Get top-k
                top_k_indices = np.argsort(-similarities)[:k]
                top_k_similarities = similarities[top_k_indices]

                # Normalize
                avg_similarity[instance_idx] = np.mean(top_k_similarities) / float(self.num_nodes_with_virtual)
                max_similarity[instance_idx] = top_k_similarities[0] / float(self.num_nodes_with_virtual)

                # Get k-nearest actions
                nearest_actions = self.action_memory[instance_idx][top_k_indices]  # [k, 3]

                # Soft voting aggregation
                weights = np.exp(top_k_similarities - np.max(top_k_similarities))
                weights /= np.sum(weights)

                # Weighted voting
                vote_O_m = np.zeros(self.num_nodes_with_virtual, dtype=np.float32)
                vote_O_n = np.zeros(self.num_nodes_with_virtual, dtype=np.float32)
                vote_M_k = np.zeros(self.num_machines, dtype=np.float32)

                for action, weight in zip(nearest_actions, weights):
                    vote_O_m[int(action[0])] += weight
                    vote_O_n[int(action[1])] += weight
                    vote_M_k[int(action[2])] += weight

                aggregated_actions[instance_idx] = np.array([
                    np.argmax(vote_O_m),
                    np.argmax(vote_O_n),
                    np.argmax(vote_M_k)
                ], dtype=np.float32)

        return aggregated_actions, avg_similarity, max_similarity
