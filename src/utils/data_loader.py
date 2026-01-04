import numpy as np
import os
import re
import random


def generate_sd2_instance(n_jobs, n_machines, pt_low, pt_high,
                         op_per_job=None, data_suffix='mix'):
    """
    Generate FJSP instance using SD2 method

    Args:
        n_jobs: Number of jobs
        n_machines: Number of machines
        pt_low: Minimum processing time
        pt_high: Maximum processing time
        op_per_job: Operations per job (None = n_machines)
        data_suffix: 'mix' for flexible, 'nf' for non-flexible

    Returns:
        job_length: Operations per job array [n_jobs]
        op_pt: Processing time matrix [n_operations, n_machines]
        op_per_mch: Average compatible machines per operation
    """
    if op_per_job is None or op_per_job == 0:
        op_per_job = n_machines

    # Determine machine compatibility
    op_per_mch_min = 1
    if data_suffix == "nf":
        op_per_mch_max = 1  # Non-flexible: each op on 1 machine
    elif data_suffix == "mix":
        op_per_mch_max = n_machines  # Fully flexible
    else:
        op_per_mch_max = n_machines

    if op_per_mch_min < 1 or op_per_mch_max > n_machines:
        raise ValueError(f"Invalid machine compatibility range: [{op_per_mch_min}, {op_per_mch_max}]")

    # Generate instance
    n_operations = n_jobs * op_per_job
    job_length = np.full(n_jobs, op_per_job, dtype=int)

    # Each operation can use a random number of machines
    op_use_mch = np.random.randint(op_per_mch_min, op_per_mch_max + 1, size=n_operations)
    op_per_mch = np.mean(op_use_mch)

    # Generate processing times
    op_pt = np.random.randint(pt_low, pt_high + 1, size=(n_operations, n_machines))

    # Set incompatible machine-operation pairs to 0
    for i, num_compatible in enumerate(op_use_mch):
        if num_compatible < n_machines:
            # Randomly select machines that cannot process this operation
            incompatible = np.random.choice(n_machines, n_machines - num_compatible, replace=False)
            op_pt[i, incompatible] = 0

    return job_length, op_pt, op_per_mch


class SD1InstanceGenerator:
    """
    Generator for SD1-style FJSP instances
    Based on methodology from songwenas12/fjsp-drl
    """

    def __init__(self, n_jobs, n_machines, opes_per_job_min, opes_per_job_max,
                 nums_ope=None, pt_min=1, pt_max=20, pt_dev=0.2):
        """
        Initialize SD1 instance generator

        Args:
            n_jobs: Number of jobs
            n_machines: Number of machines
            opes_per_job_min: Minimum operations per job
            opes_per_job_max: Maximum operations per job
            nums_ope: Predefined operations per job (None = random)
            pt_min: Minimum average processing time
            pt_max: Maximum average processing time
            pt_dev: Processing time deviation (±20%)
        """
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.opes_per_job_min = opes_per_job_min
        self.opes_per_job_max = opes_per_job_max
        self.nums_ope = nums_ope if nums_ope is not None else []

        self.mas_per_ope_min = 1
        self.mas_per_ope_max = n_machines

        self.pt_min = pt_min
        self.pt_max = pt_max
        self.pt_dev = pt_dev

    def generate(self):
        """
        Generate SD1 instance

        Returns:
            job_length: Operations per job
            op_pt: Processing time matrix
            avg_machines: Average compatible machines per operation
        """
        # Generate operations per job if not provided
        if not self.nums_ope:
            self.nums_ope = [random.randint(self.opes_per_job_min, self.opes_per_job_max)
                            for _ in range(self.n_jobs)]

        n_operations = sum(self.nums_ope)

        # Compatible machines per operation
        nums_option = [random.randint(self.mas_per_ope_min, self.mas_per_ope_max)
                      for _ in range(n_operations)]

        # Build processing time matrix
        op_pt = np.zeros((n_operations, self.n_machines), dtype=int)

        for op_idx, n_compatible in enumerate(nums_option):
            # Select compatible machines
            compatible_machines = sorted(random.sample(range(self.n_machines), n_compatible))

            # Generate average processing time for this operation
            avg_pt = random.randint(self.pt_min, self.pt_max)

            # Generate processing times with deviation
            pt_low = max(self.pt_min, round(avg_pt * (1 - self.pt_dev)))
            pt_high = min(self.pt_max, round(avg_pt * (1 + self.pt_dev)))

            for machine_idx in compatible_machines:
                op_pt[op_idx, machine_idx] = random.randint(pt_low, pt_high)

        job_length = np.array(self.nums_ope, dtype=int)
        avg_machines = sum(nums_option) / n_operations

        return job_length, op_pt, avg_machines



def matrix_to_text(job_length, op_pt, avg_machines_per_op):
    """
    Convert matrix format to standard text format

    Args:
        job_length: Operations per job [n_jobs]
        op_pt: Processing time matrix [n_operations, n_machines]
        avg_machines_per_op: Average compatible machines

    Returns:
        text_lines: List of text lines in standard format
    """
    n_jobs = len(job_length)
    n_operations, n_machines = op_pt.shape

    text_lines = [f'{n_jobs}\t{n_machines}\t{avg_machines_per_op:.2f}']

    op_idx = 0
    for job_idx in range(n_jobs):
        line_parts = [str(job_length[job_idx])]

        for _ in range(job_length[job_idx]):
            # Find compatible machines (non-zero processing time)
            compatible_mchs = np.where(op_pt[op_idx] != 0)[0]
            line_parts.append(str(len(compatible_mchs)))

            for mch_idx in compatible_mchs:
                # Machine index (1-indexed) and processing time
                line_parts.append(str(mch_idx + 1))
                line_parts.append(str(op_pt[op_idx, mch_idx]))

            op_idx += 1

        text_lines.append(' '.join(line_parts))

    return text_lines


def text_to_matrix(text_lines):
    """
    Convert text format to matrix format

    Args:
        text_lines: List of text lines in standard format

    Returns:
        job_length: Operations per job [n_jobs]
        op_pt: Processing time matrix [n_operations, n_machines]
    """
    # Parse header
    header = re.findall(r'\d+\.?\d*', text_lines[0])
    n_jobs = int(header[0])
    n_machines = int(header[1])

    job_length = np.zeros(n_jobs, dtype=int)
    op_pt_list = []

    for job_idx in range(n_jobs):
        numbers = [int(s) for s in re.findall(r'\d+', text_lines[job_idx + 1])]
        job_length[job_idx] = numbers[0]

        idx = 1
        for _ in range(job_length[job_idx]):
            op_pt_row = np.zeros(n_machines, dtype=int)
            n_compatible = numbers[idx]
            idx += 1

            for _ in range(n_compatible):
                machine_idx = numbers[idx] - 1  # Convert to 0-indexed
                processing_time = numbers[idx + 1]
                op_pt_row[machine_idx] = processing_time
                idx += 2

            op_pt_list.append(op_pt_row)

    op_pt = np.array(op_pt_list, dtype=int)
    return job_length, op_pt


def load_instances_from_directory(directory):
    """
    Load all FJSP instances from a directory

    Args:
        directory: Path to directory containing .fjs files

    Returns:
        job_lengths: List of job_length arrays
        op_pts: List of op_pt matrices
    """
    if not os.path.exists(directory):
        return [], []

    job_lengths = []
    op_pts = []

    for root, dirs, files in os.walk(directory):
        # Sort files numerically
        files = [f for f in files if f.endswith('.fjs') or f.endswith('.txt')]
        files.sort(key=lambda s: [int(x) for x in re.findall(r'\d+', s)])

        for filename in files:
            filepath = os.path.join(root, filename)
            with open(filepath, 'r') as f:
                lines = f.readlines()

            job_length, op_pt = text_to_matrix(lines)
            job_lengths.append(job_length)
            op_pts.append(op_pt)

    return job_lengths, op_pts


def save_instance_to_file(job_length, op_pt, avg_machines, filepath):
    """
    Save instance to file in standard text format

    Args:
        job_length: Operations per job
        op_pt: Processing time matrix
        avg_machines: Average compatible machines
        filepath: Output file path
    """
    text_lines = matrix_to_text(job_length, op_pt, avg_machines)

    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, 'w') as f:
        for line in text_lines:
            f.write(line + '\n')


def generate_and_save_dataset(n_instances, output_dir, n_jobs, n_machines,
                              pt_low, pt_high, dataset_type='SD2',
                              data_suffix='mix', seed=None):
    """
    Generate and save a dataset of instances

    Args:
        n_instances: Number of instances to generate
        output_dir: Output directory
        n_jobs: Number of jobs
        n_machines: Number of machines
        pt_low: Min processing time
        pt_high: Max processing time
        dataset_type: 'SD1' or 'SD2'
        data_suffix: Instance variant suffix
        seed: Random seed (optional)
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)

    for idx in range(n_instances):
        if dataset_type == 'SD2':
            job_length, op_pt, avg_machines = generate_sd2_instance(
                n_jobs, n_machines, pt_low, pt_high, data_suffix=data_suffix
            )
        elif dataset_type == 'SD1':
            op_per_job_min = int(0.8 * n_machines)
            op_per_job_max = int(1.2 * n_machines)
            generator = SD1InstanceGenerator(n_jobs, n_machines,
                                            op_per_job_min, op_per_job_max)
            job_length, op_pt, avg_machines = generator.generate()
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        filename = f'{n_jobs}x{n_machines}_{str(idx+1).zfill(3)}.fjs'
        filepath = os.path.join(output_dir, filename)
        save_instance_to_file(job_length, op_pt, avg_machines, filepath)

    print(f"Generated {n_instances} instances in {output_dir}")


def sample_training_instances(batch_size, n_jobs, n_machines, pt_low, pt_high,
                              dataset_type='SD2', data_suffix='mix'):
    """
    Sample a batch of training instances

    Args:
        batch_size: Number of instances to sample
        n_jobs: Number of jobs
        n_machines: Number of machines
        pt_low: Min processing time
        pt_high: Max processing time
        dataset_type: 'SD1' or 'SD2'
        data_suffix: Instance variant

    Returns:
        job_lengths: List of job_length arrays
        op_pts: List of op_pt matrices
    """
    job_lengths = []
    op_pts = []

    if dataset_type == 'SD1':
        op_per_job_min = int(0.8 * n_machines)
        op_per_job_max = int(1.2 * n_machines)
        # Pre-generate operation counts for consistency
        nums_ope = [random.randint(op_per_job_min, op_per_job_max) for _ in range(n_jobs)]

    for _ in range(batch_size):
        if dataset_type == 'SD2':
            job_length, op_pt, _ = generate_sd2_instance(
                n_jobs, n_machines, pt_low, pt_high, data_suffix=data_suffix
            )
        elif dataset_type == 'SD1':
            generator = SD1InstanceGenerator(
                n_jobs, n_machines, op_per_job_min, op_per_job_max, nums_ope=nums_ope
            )
            job_length, op_pt, _ = generator.generate()
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

        job_lengths.append(job_length)
        op_pts.append(op_pt)

    return job_lengths, op_pts


def pack_data_from_config(data_source, test_data):
    """
        load multiple data (specified by the variable 'test_data')load_data_from_files
        of the specified data source.
    :param data_source: the source of data (SD1/SD2/BenchData)
    :param test_data: the list of data's name
    :return: a list of data (matrix form) and its name
    """
    data_list = []
    for data_name in test_data:
        data_path = f'./data/{data_source}/{data_name}'
        data_list.append((load_data_from_files(data_path), data_name))
    return data_list

def load_data_from_files(directory):
    """
        load all files within the specified directory
    :param directory: the directory of files
    :return: a list of data (matrix form) in the directory
    """
    if not os.path.exists(directory):
        return [], []

    dataset_job_length = []
    dataset_op_pt = []
    for root, dirs, files in os.walk(directory):
        # sort files by index
        files.sort(key=lambda s: int(re.findall("\d+", s)[0]))
        files.sort(key=lambda s: int(re.findall("\d+", s)[-1]))
        for f in files:
            # print(f)
            g = open(os.path.join(root, f), 'r').readlines()
            job_length, op_pt = text_to_matrix(g)
            dataset_job_length.append(job_length)
            dataset_op_pt.append(op_pt)
    return dataset_job_length, dataset_op_pt