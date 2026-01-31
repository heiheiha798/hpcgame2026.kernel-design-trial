from typing import Dict

import kdt
import torch

def calculate_num_jobs_matmul(task_args: Dict[str, int]):
    M, N, K = task_args['M'], task_args['N'], task_args['K']
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 256
    assert M % BLOCK_M == 0 and N % BLOCK_N == 0 and K % BLOCK_K == 0, "矩阵维度必须是块大小的整数倍"
    return (M // BLOCK_M) * (N // BLOCK_N)
    
@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul)
def matmul_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 256

    job_id = kdt.get_job_id()
    block_row = job_id // (N // BLOCK_N)
    block_col = job_id % (N // BLOCK_N)

    row_start = block_row * BLOCK_M
    col_start = block_col * BLOCK_N

    A_tile = kdt.alloc_spm((BLOCK_M, BLOCK_K), dtype='float32')
    B_tile = kdt.alloc_spm((BLOCK_K, BLOCK_N), dtype='float32')
    C_tile = kdt.alloc_spm((BLOCK_M, BLOCK_N), dtype='float32', init_value=0)

    cur_A_global = io_tensors['A'][row_start: row_start+BLOCK_M, :]
    cur_B_global = io_tensors['B'][:, col_start: col_start+BLOCK_N]
    cur_C_global = io_tensors['C'][row_start: row_start+BLOCK_M, col_start: col_start+BLOCK_N]

    for k in range(0, K//BLOCK_K):
        kdt.load(cur_A_global[:, k*BLOCK_K: (k+1)*BLOCK_K], A_tile)
        kdt.load(cur_B_global[k*BLOCK_K: (k+1)*BLOCK_K, :], B_tile)
        kdt.matmul(A_tile, B_tile, C_tile, accumulate=(k!=0))

    kdt.store(C_tile, cur_C_global)

def get_kernel(task_id: int):
    assert task_id == 2
    return matmul_kernel
