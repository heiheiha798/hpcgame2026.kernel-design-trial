from typing import Dict

import kdt
import torch

def calculate_num_jobs(task_args: dict[str, int]) -> int:
    return 1

@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    BLOCK_SIZE = 4096
    vec_size = task_args['N']

    a_tiles = kdt.alloc_spm((2, BLOCK_SIZE, ), dtype='float32')
    b_tiles = kdt.alloc_spm((2, BLOCK_SIZE, ), dtype='float32')
    c_tiles = kdt.alloc_spm((2, BLOCK_SIZE, ), dtype='float32')

    kdt.load(io_tensors['a'][0: BLOCK_SIZE], a_tiles[0])
    kdt.load(io_tensors['b'][0: BLOCK_SIZE], b_tiles[0])
    for i in range(0, vec_size // BLOCK_SIZE):
        if i != vec_size // BLOCK_SIZE - 1:
            kdt.load(io_tensors['a'][(i+1)*BLOCK_SIZE: (i+2)*BLOCK_SIZE], a_tiles[(i+1)%2])
            kdt.load(io_tensors['b'][(i+1)*BLOCK_SIZE: (i+2)*BLOCK_SIZE], b_tiles[(i+1)%2])
        kdt.add(a_tiles[i%2], b_tiles[i%2], c_tiles[i%2])
        kdt.store(c_tiles[i%2], io_tensors['c'][i*BLOCK_SIZE: (i+1)*BLOCK_SIZE])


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
    NUM_STAGES = 4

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

        kdt.mul(cur_Ab_tile, kdt.broadcast_to(kdt.unsqueeze(cur_As_tile, 1), 1, BLOCK_S), cur_Ab_tile)
        kdt.mul(cur_Bb_tile, kdt.broadcast_to(kdt.unsqueeze(cur_Bs_tile, 0), 0, BLOCK_S), cur_Bb_tile)

        # Issue the next loading of the previous tile
        if k != 0 and (k-1) + NUM_STAGES < K // BLOCK_S:
            nxt_k = (k-1) + NUM_STAGES
            kdt.load(cur_Ab_global[:, nxt_k*BLOCK_S: (nxt_k+1)*BLOCK_S], Ab_tile[(k-1) % NUM_STAGES])
            kdt.load(cur_As_global[:, nxt_k], As_tile[(k-1) % NUM_STAGES])
            kdt.load(cur_Bb_global[nxt_k*BLOCK_S: (nxt_k+1)*BLOCK_S, :], Bb_tile[(k-1) % NUM_STAGES])
            kdt.load(cur_Bs_global[nxt_k, :], Bs_tile[(k-1) % NUM_STAGES])
            
        kdt.matmul(cur_Ab_tile, cur_Bb_tile, C_tile, accumulate=(k!=0))

    kdt.store(C_tile, cur_C_global)

def calculate_num_jobs_flash_attn(task_args: Dict[str, int]):
    S_qo = task_args['S_qo']
    BLOCK_Q = 128
    return S_qo // BLOCK_Q
    

@kdt.kernel(num_jobs_calculator=calculate_num_jobs_flash_attn)
def flash_attention_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    S_qo = task_args['S_qo']
    S_kv = task_args['S_kv']
    D = task_args['D']
    BLOCK_Q = 128
    BLOCK_KV = 128

    job_id = kdt.get_job_id()
    q_start = job_id * BLOCK_Q
    q_end = (job_id+1) * BLOCK_Q

    Q_tile = kdt.alloc_spm((BLOCK_Q, D))
    O_tile = kdt.alloc_spm((BLOCK_Q, D))

    K_tile = kdt.alloc_spm((2, BLOCK_KV, D))
    V_tile = kdt.alloc_spm((2, BLOCK_KV, D))

    cur_score_tile = kdt.alloc_spm((2, BLOCK_Q, BLOCK_KV))
    new_row_max_tile = kdt.alloc_spm((BLOCK_Q, ))
    row_max_tile = kdt.alloc_spm((BLOCK_Q, ))
    row_sum_tile = kdt.alloc_spm((BLOCK_Q, ))
    cur_row_sum_tile = kdt.alloc_spm((BLOCK_Q, ))
    scale_for_old_tile = kdt.alloc_spm((BLOCK_Q, ))

    kdt.fill(row_max_tile, -1e30)

    # Load Q
    kdt.load(io_tensors['Q'][q_start: q_end], Q_tile)

    # Load the first KV block, issue P0 = Q @ K0^T
    kdt.load(io_tensors['K'][: BLOCK_KV], K_tile[0])
    kdt.matmul(Q_tile, kdt.transpose(K_tile[0], 0, 1), out=cur_score_tile[0], accumulate=False)

    for k in range(0, S_kv//BLOCK_KV):
        if k+1 < S_kv//BLOCK_KV:
            kdt.load(io_tensors['K'][(k+1)*BLOCK_KV: (k+2)*BLOCK_KV], K_tile[(k+1)%2])
            # kdt.load(io_tensors['V'][(k+1)*BLOCK_KV: (k+2)*BLOCK_KV], V_tile[(k+1)%2])

        kdt.load(io_tensors['V'][k*BLOCK_KV: (k+1)*BLOCK_KV], V_tile[k%2])

        # Issue Sk = softmax(P[k])
        kdt.reduce(cur_score_tile[k%2], 1, op='max', out=new_row_max_tile)
        kdt.max(new_row_max_tile, row_max_tile, new_row_max_tile)

        kdt.sub(row_max_tile, new_row_max_tile, scale_for_old_tile)
        kdt.exp(scale_for_old_tile, scale_for_old_tile, 2.718281828459045)

        kdt.sub(cur_score_tile[k%2], kdt.broadcast_to(kdt.unsqueeze(new_row_max_tile, 1), 1, BLOCK_KV), cur_score_tile[k%2])
        kdt.exp(cur_score_tile[k%2], cur_score_tile[k%2], 2.718281828459045)
        
        kdt.reduce(cur_score_tile[k%2], 1, op='sum', out=cur_row_sum_tile)
        kdt.fma(row_sum_tile, scale_for_old_tile, cur_row_sum_tile, row_sum_tile)
        kdt.copy(new_row_max_tile, row_max_tile)

        # Issue P[k+1] = Q @ K[k+1]^T
        if k+1 < S_kv//BLOCK_KV:
            kdt.matmul(Q_tile, kdt.transpose(K_tile[(k+1)%2], 0, 1), out=cur_score_tile[(k+1)%2], accumulate=False)
        
        # Issue O += Sk @ Vk
        kdt.mul(O_tile, kdt.broadcast_to(kdt.unsqueeze(scale_for_old_tile, 1), 1, D), O_tile)
        kdt.matmul(cur_score_tile[k%2], V_tile[k%2], O_tile, accumulate=True)

    kdt.div(O_tile, kdt.broadcast_to(kdt.unsqueeze(row_sum_tile, 1), 1, D), O_tile)
    kdt.store(O_tile, io_tensors['O'][q_start: q_end])

def get_kernel(task_id: int):
    if task_id == 1:
        return vector_add_kernel
    elif task_id == 2:
        return matmul_kernel
    elif task_id == 3:
        return matmul_with_scale_kernel
    elif task_id == 4:
        return flash_attention_kernel
    else:
        assert False, f"Unsupported task_id: {task_id}"
