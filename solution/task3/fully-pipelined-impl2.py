from typing import Dict

import kdt
import torch

def calculate_num_jobs_matmul_with_scale(task_args: Dict[str, int]):
    M, N, K = task_args['M'], task_args['N'], task_args['K']
    BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 64
    assert M % BLOCK_M == 0 and N % BLOCK_N == 0 and K % BLOCK_K == 0, "矩阵维度必须是块大小的整数倍"
    return (M // BLOCK_M) * (N // BLOCK_N)
    
@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul_with_scale)
def matmul_with_scale_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    BLOCK_M = 128
    BLOCK_N = 128
    BLOCK_S = 64    # Scale granularity
    NUM_STAGES = 3

    job_id = kdt.get_job_id()
    block_row = job_id // (N // BLOCK_N)
    block_col = job_id % (N // BLOCK_N)

    row_start = block_row * BLOCK_M
    col_start = block_col * BLOCK_N

    Ab_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_M, BLOCK_S), dtype='float32')
    As_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_M, ), dtype='float32')
    Bb_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_S, BLOCK_N), dtype='float32')
    Bs_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_N, ), dtype='float32')
    C_tile = kdt.alloc_spm((BLOCK_M, BLOCK_N), dtype='float32', init_value=0)
    scale_temp_tile = kdt.alloc_spm((2, BLOCK_M, BLOCK_N), dtype='float32', init_value=0)
    C_temp_tile = kdt.alloc_spm((2, BLOCK_M, BLOCK_N), dtype='float32', init_value=0)

    cur_Ab_global = io_tensors['Ab'][row_start: row_start+BLOCK_M, :]
    cur_As_global = io_tensors['As'][row_start: row_start+BLOCK_M, :]
    cur_Bb_global = io_tensors['Bb'][:, col_start: col_start+BLOCK_N]
    cur_Bs_global = io_tensors['Bs'][:, col_start: col_start+BLOCK_N]
    cur_C_global = io_tensors['C'][row_start: row_start+BLOCK_M, col_start: col_start+BLOCK_N]

    # Load the first tiles
    for k in range(NUM_STAGES):
        kdt.load(cur_Ab_global[:, k*BLOCK_S: (k+1)*BLOCK_S], Ab_tile[k])
        kdt.load(cur_As_global[:, k], As_tile[k])
        kdt.load(cur_Bb_global[k*BLOCK_S: (k+1)*BLOCK_S, :], Bb_tile[k])
        kdt.load(cur_Bs_global[k, :], Bs_tile[k])

    for k in range(0, K//BLOCK_S):
        cur_Ab_tile = Ab_tile[k % NUM_STAGES]
        cur_As_tile = As_tile[k % NUM_STAGES]
        cur_Bb_tile = Bb_tile[k % NUM_STAGES]
        cur_Bs_tile = Bs_tile[k % NUM_STAGES]

        kdt.matmul(cur_Ab_tile, cur_Bb_tile, C_temp_tile[k%2], accumulate=False)
        kdt.mul(
            kdt.broadcast_to(kdt.unsqueeze(cur_As_tile, 1), 1, BLOCK_N),
            kdt.broadcast_to(kdt.unsqueeze(cur_Bs_tile, 0), 0, BLOCK_M),
            scale_temp_tile[k%2]
        )

        # Issue the next loading of the previous tile
        if k != 0 and (k-1) + NUM_STAGES < K // BLOCK_S:
            nxt_k = (k-1) + NUM_STAGES
            prev_k_buf_idx = (k-1) % NUM_STAGES
            kdt.load(cur_Ab_global[:, nxt_k*BLOCK_S: (nxt_k+1)*BLOCK_S], Ab_tile[prev_k_buf_idx])
            kdt.load(cur_As_global[:, nxt_k], As_tile[prev_k_buf_idx])
            kdt.load(cur_Bb_global[nxt_k*BLOCK_S: (nxt_k+1)*BLOCK_S, :], Bb_tile[prev_k_buf_idx])
            kdt.load(cur_Bs_global[nxt_k, :], Bs_tile[prev_k_buf_idx])

        if k != 0:
            kdt.fma(
                scale_temp_tile[k%2^1],
                C_temp_tile[k%2^1],
                C_tile,
                C_tile
            )

    kdt.fma(
        scale_temp_tile[(K//BLOCK_S-1)%2],
        C_temp_tile[(K//BLOCK_S-1)%2],
        C_tile,
        C_tile
    )
            
    kdt.store(C_tile, cur_C_global)

def get_kernel(task_id: int):
    assert task_id == 3
    return matmul_with_scale_kernel
