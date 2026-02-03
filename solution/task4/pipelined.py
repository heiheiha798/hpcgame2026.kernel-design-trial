from typing import Dict

import kdt
import torch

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
    assert task_id == 4
    return flash_attention_kernel
