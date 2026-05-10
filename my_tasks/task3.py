from typing import Dict

import kdt


def calculate_num_jobs_matmul_with_scale(task_args: Dict[str, int]) -> int:
    m, n, k = task_args["M"], task_args["N"], task_args["K"]
    block_m, block_n, block_s = 128, 128, 64
    assert m % block_m == 0 and n % block_n == 0 and k % block_s == 0, (
        "matrix dimensions must be multiples of the block size"
    )
    return (m // block_m) * (n // block_n)


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul_with_scale)
def matmul_with_scale_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    n = task_args["N"]
    k = task_args["K"]
    block_m = 128
    block_n = 128
    block_s = 64

    job_id = kdt.get_job_id()
    block_row = job_id // (n // block_n)
    block_col = job_id % (n // block_n)

    row_start = block_row * block_m
    col_start = block_col * block_n

    ab_tile = kdt.alloc_spm((block_m, block_s), dtype="float32")
    as_tile = kdt.alloc_spm((block_m,), dtype="float32")
    bb_tile = kdt.alloc_spm((block_s, block_n), dtype="float32")
    bs_tile = kdt.alloc_spm((block_n,), dtype="float32")
    c_tile = kdt.alloc_spm((block_m, block_n), dtype="float32", init_value=0)

    cur_ab_global = io_tensors["Ab"][row_start : row_start + block_m, :]
    cur_as_global = io_tensors["As"][row_start : row_start + block_m, :]
    cur_bb_global = io_tensors["Bb"][:, col_start : col_start + block_n]
    cur_bs_global = io_tensors["Bs"][:, col_start : col_start + block_n]
    cur_c_global = io_tensors["C"][row_start : row_start + block_m, col_start : col_start + block_n]

    for k_block_id in range(k // block_s):
        k_start = k_block_id * block_s
        k_end = k_start + block_s

        kdt.load(cur_ab_global[:, k_start:k_end], ab_tile)
        kdt.load(cur_as_global[:, k_block_id], as_tile)
        kdt.load(cur_bb_global[k_start:k_end, :], bb_tile)
        kdt.load(cur_bs_global[k_block_id, :], bs_tile)

        kdt.mul(ab_tile, kdt.broadcast_to(kdt.unsqueeze(as_tile, 1), 1, block_s), ab_tile)
        kdt.mul(bb_tile, kdt.broadcast_to(kdt.unsqueeze(bs_tile, 0), 0, block_s), bb_tile)
        kdt.matmul(ab_tile, bb_tile, c_tile, accumulate=(k_block_id != 0))

    kdt.store(c_tile, cur_c_global)


def get_kernel(task_id: int):
    assert task_id == 3
    return matmul_with_scale_kernel
