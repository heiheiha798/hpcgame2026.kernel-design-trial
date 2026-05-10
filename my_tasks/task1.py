from typing import Dict

import kdt


def calculate_num_jobs(task_args: dict[str, int]) -> int:
    block_size = 16384
    vec_size = task_args["N"]
    assert vec_size % block_size == 0, "N must be a multiple of BLOCK_SIZE"
    return vec_size // block_size


# VXM throughput is 128 float32 elements / cycle.
# For BLOCK_SIZE = 16384, the add itself takes 16384 / 128 = 128 cycles.
# Each load/store issues in 1 cycle and then waits for 50 cycles in the
# background.
# Here `ld a` and `ld b` are independent, so the compiler/simulator can issue
# them in consecutive cycles; the critical path for both loads is 2 + 50 = 52
# cycles.
# Adding the 128-cycle add and the final store gives 52 + 128 + 50 = 230 cycles.
@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    block_size = 16384
    job_id = kdt.get_job_id()
    start_idx = job_id * block_size
    end_idx = start_idx + block_size

    a_tile = kdt.alloc_spm((block_size,), dtype="float32")
    b_tile = kdt.alloc_spm((block_size,), dtype="float32")

    kdt.load(io_tensors["a"][start_idx:end_idx], a_tile)
    kdt.load(io_tensors["b"][start_idx:end_idx], b_tile)

    kdt.add(a_tile, b_tile, a_tile)
    kdt.store(a_tile, io_tensors["c"][start_idx:end_idx])


def get_kernel(task_id: int):
    assert task_id == 1
    return vector_add_kernel
