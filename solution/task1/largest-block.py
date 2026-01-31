from typing import Dict

import kdt
import torch

def calculate_num_jobs(task_args: dict[str, int]) -> int:
    BLOCK_SIZE = 16384
    vec_size = task_args['N']
    assert vec_size % BLOCK_SIZE == 0, "N 必须是 BLOCK_SIZE 的整数倍"
    num_jobs = vec_size // BLOCK_SIZE
    return num_jobs

@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    BLOCK_SIZE = 16384
    vec_size = task_args['N']
    job_id = kdt.get_job_id()
    start_idx = job_id * BLOCK_SIZE
    end_idx = start_idx + BLOCK_SIZE

    a_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')
    b_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')

    kdt.load(io_tensors['a'][start_idx: end_idx], a_tile)
    kdt.load(io_tensors['b'][start_idx: end_idx], b_tile)

    kdt.add(a_tile, b_tile, a_tile)

    kdt.store(a_tile, io_tensors['c'][start_idx: end_idx])

def get_kernel(task_id: int):
    assert task_id == 1
    return vector_add_kernel
