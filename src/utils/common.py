import json
import random
import sys
import numpy as np
import torch
from torch.distributions.categorical import Categorical



def sample_action(policy_probs):
    """
    Sample an action from a probability distribution

    Args:
        policy_probs: Action probability distribution

    Returns:
        action: Sampled action index
        log_prob: Log probability of the sampled action
    """
    dist = Categorical(policy_probs)
    action = dist.sample()
    log_prob = dist.log_prob(action)
    return action, log_prob


def greedy_select_action(policy_probs):
    """
    Select action greedily (highest probability)

    Args:
        policy_probs: Action probability distribution

    Returns:
        action: Action with highest probability
    """
    _, action = torch.max(policy_probs, dim=1)
    return action


def min_element_indices(array):
    """
    Get indices of minimum elements in array

    Args:
        array: Input array

    Returns:
        indices: Indices where array equals minimum value
    """
    min_val = np.min(array)
    indices = np.where(array == min_val)
    return indices


def max_element_indices(array):
    """
    Get indices of maximum elements in array

    Args:
        array: Input array

    Returns:
        indices: Indices where array equals maximum value
    """
    max_val = np.max(array)
    indices = np.where(array == max_val)
    return indices


def get_available_machines_for_job(job_idx, env, instance_idx):
    """
    Get machines that can immediately process the chosen job

    Args:
        job_idx: Selected job index
        env: Environment instance
        instance_idx: Instance index in batch

    Returns:
        chosen_machines: List of available machine indices
    """
    # Get machines that can process this job
    machine_mask = ~env.candidate_process_relation[instance_idx, job_idx]
    available_machines = np.where(machine_mask == True)[0]

    machine_free_time = env.mch_free_time[instance_idx][available_machines]
    job_free_time = env.candidate_free_time[instance_idx][job_idx]

    # Case 1: Job ready before all machines
    if (job_free_time < machine_free_time).all():
        chosen_machines = available_machines[min_element_indices(machine_free_time)]
    # Case 2: Some machines already free
    else:
        chosen_machines = available_machines[np.where(machine_free_time <= job_free_time)]

    return chosen_machines


def heuristic_select_action(heuristic_name, env, instance_idx):
    """
    Select action using heuristic rules

    Available heuristics:
        - FIFO: First In First Out
        - RANDOM: Random selection
        - MOR: Most Operations Remaining
        - SPT: Shortest Processing Time
        - MWKR: Most Work Remaining

    Args:
        heuristic_name: Name of heuristic method
        env: Environment instance
        instance_idx: Instance index in batch

    Returns:
        action: Selected action index
    """
    # Get available jobs (not done and ready to process)
    job_mask = (env.mask[instance_idx] == 0)
    process_ready = (env.candidate_free_time[instance_idx] <= env.next_schedule_time[instance_idx])
    job_mask = process_ready & job_mask
    available_jobs = np.where(job_mask == True)[0]

    if len(available_jobs) == 0:
        raise ValueError("No available jobs to schedule")

    available_ops = env.candidate[instance_idx][available_jobs]

    chosen_job = -1
    chosen_machine = -1

    if heuristic_name == 'FIFO':
        # Select earliest ready job
        job_ready_times = env.candidate_free_time[instance_idx][available_jobs]
        chosen_job = np.random.choice(available_jobs[min_element_indices(job_ready_times)])

        # Select earliest ready machine
        machine_mask = ~env.candidate_process_relation[instance_idx, chosen_job]
        available_machines = np.where(machine_mask == True)[0]
        machine_free_times = env.mch_free_time[instance_idx][available_machines]
        chosen_machine = np.random.choice(available_machines[min_element_indices(machine_free_times)])

    elif heuristic_name == 'RANDOM':
        chosen_job = np.random.choice(available_jobs)
        machine_mask = ~env.candidate_process_relation[instance_idx, chosen_job]
        available_machines = np.where(machine_mask == True)[0]
        chosen_machine = np.random.choice(available_machines)

    elif heuristic_name == 'MOR':
        # Select job with most operations remaining
        remaining_ops = env.op_match_job_left_op_nums[instance_idx][available_ops]
        chosen_job = np.random.choice(available_jobs[max_element_indices(remaining_ops)])
        chosen_machines = get_available_machines_for_job(chosen_job, env, instance_idx)
        chosen_machine = np.random.choice(chosen_machines)

    elif heuristic_name == 'SPT':
        # Select operation-machine pair with shortest processing time
        temp_pt = env.candidate_pt[instance_idx].copy()
        temp_pt[env.dynamic_pair_mask[instance_idx]] = float("inf")
        pt_flat = temp_pt.reshape(-1)
        min_pt_indices = np.where(pt_flat == np.min(pt_flat))[0]
        return np.random.choice(min_pt_indices)

    elif heuristic_name == 'MWKR':
        # Select job with most work remaining
        job_remaining_work = env.op_match_job_remain_work[instance_idx][available_ops]
        chosen_job = available_jobs[np.random.choice(max_element_indices(job_remaining_work)[0])]
        chosen_machines = get_available_machines_for_job(chosen_job, env, instance_idx)
        chosen_machine = np.random.choice(chosen_machines)

    else:
        raise ValueError(f"Unknown heuristic method: {heuristic_name}")

    if chosen_job == -1 or chosen_machine == -1:
        raise ValueError(f"Invalid action selection: job={chosen_job}, machine={chosen_machine}")

    action = chosen_job * env.number_of_machines + chosen_machine
    return action



def nonzero_averaging(features):
    """
    Compute mean of non-zero feature vectors
    (Used to aggregate node features, ignoring deleted/zero nodes)

    Args:
        features: Feature tensor with shape [batch_size, num_nodes, feature_dim]

    Returns:
        mean_features: Mean tensor with shape [batch_size, feature_dim]
    """
    feature_sum = features.sum(dim=-2)
    nonzero_counts = torch.count_nonzero(features, dim=-1)
    valid_counts = (nonzero_counts != 0).sum(dim=-1, keepdim=True)

    # Avoid division by zero
    inverse_counts = 1.0 / valid_counts
    inverse_counts[valid_counts == 0] = 0

    mean_features = torch.mul(inverse_counts, feature_sum)
    return mean_features



def setup_seed(seed):
    """
    Set random seeds for reproducibility

    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


