from typing import Dict

import kdt


def calculate_num_jobs_matmul(task_args: Dict[str, int]) -> int:
    m, n, k = task_args["M"], task_args["N"], task_args["K"]
    block_m, block_n, block_k = 128, 128, 128
    assert m % block_m == 0 and n % block_n == 0 and k % block_k == 0, (
        "matrix dimensions must be multiples of the block size"
    )
    return (m // block_m) * (n // block_n)


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul)
def matmul_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    n = task_args["N"]
    k = task_args["K"]
    block_m = 128
    block_n = 128
    block_k = 128

    job_id = kdt.get_job_id()
    block_row = job_id // (n // block_n)
    block_col = job_id % (n // block_n)

    row_start = block_row * block_m
    col_start = block_col * block_n

    a_tiles = kdt.alloc_spm((2, block_m, block_k), dtype="float32")
    b_tiles = kdt.alloc_spm((2, block_k, block_n), dtype="float32")
    c_tile = kdt.alloc_spm((block_m, block_n), dtype="float32", init_value=0)

    cur_a_global = io_tensors["A"][row_start : row_start + block_m, :]
    cur_b_global = io_tensors["B"][:, col_start : col_start + block_n]
    cur_c_global = io_tensors["C"][row_start : row_start + block_m, col_start : col_start + block_n]

    kdt.load(cur_a_global[:, 0:block_k], a_tiles[0])
    kdt.load(cur_b_global[0:block_k, :], b_tiles[0])

    for k_block_id in range(k // block_k):
        if k_block_id + 1 < k // block_k:
            next_k_start = (k_block_id + 1) * block_k
            next_k_end = next_k_start + block_k
            next_buf = (k_block_id + 1) % 2
            kdt.load(cur_a_global[:, next_k_start:next_k_end], a_tiles[next_buf])
            kdt.load(cur_b_global[next_k_start:next_k_end, :], b_tiles[next_buf])

        cur_buf = k_block_id % 2
        kdt.matmul(a_tiles[cur_buf], b_tiles[cur_buf], c_tile, accumulate=(k_block_id != 0))

    kdt.store(c_tile, cur_c_global)


def get_kernel(task_id: int):
    assert task_id == 2
    return matmul_kernel
