from typing import Dict

import kdt
import torch

def calculate_num_jobs_matmul(task_args: Dict[str, int]):
    M, N, K = task_args['M'], task_args['N'], task_args['K']
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 128
    assert M % BLOCK_M == 0 and N % BLOCK_N == 0 and K % BLOCK_K == 0, "矩阵维度必须是块大小的整数倍"
    return (M // BLOCK_M) * (N // BLOCK_N)
    
@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul)
def matmul_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_K = 128
    NUM_STAGES = 2  # Number of pipeline stages

    job_id = kdt.get_job_id()
    block_row = job_id // (N // BLOCK_N)
    block_col = job_id % (N // BLOCK_N)

    row_start = block_row * BLOCK_M
    col_start = block_col * BLOCK_N

    A_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_M, BLOCK_K), dtype='float32')
    B_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_K, BLOCK_N), dtype='float32')
    C_tile = kdt.alloc_spm((BLOCK_M, BLOCK_N), dtype='float32', init_value=0)

    cur_A_global = io_tensors['A'][row_start: row_start+BLOCK_M, :]
    cur_B_global = io_tensors['B'][:, col_start: col_start+BLOCK_N]
    cur_C_global = io_tensors['C'][row_start: row_start+BLOCK_M, col_start: col_start+BLOCK_N]

    # Load the first tile
    stage0_A_tile = A_tile[0]
    stage0_B_tile = B_tile[0]
    kdt.load(cur_A_global[:, 0*BLOCK_K: 1*BLOCK_K], stage0_A_tile)
    kdt.load(cur_B_global[0*BLOCK_K: 1*BLOCK_K, :], stage0_B_tile)
    
    for k in range(0, K//BLOCK_K):
        # Load the next tile
        if k < K//BLOCK_K - 1:
            nxt_A_tile = A_tile[(k+1) % NUM_STAGES]
            nxt_B_tile = B_tile[(k+1) % NUM_STAGES]
            kdt.load(cur_A_global[:, (k+1)*BLOCK_K: (k+2)*BLOCK_K], nxt_A_tile)
            kdt.load(cur_B_global[(k+1)*BLOCK_K: (k+2)*BLOCK_K, :], nxt_B_tile)
        # Compute on the current tile
        active_A_tile = A_tile[k % NUM_STAGES]
        active_B_tile = B_tile[k % NUM_STAGES]
        kdt.matmul(active_A_tile, active_B_tile, C_tile, accumulate=True)

    kdt.store(C_tile, cur_C_global)

def get_kernel(task_id: int):
    assert task_id == 2
    return matmul_kernel
