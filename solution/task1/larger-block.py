from typing import Dict

import kdt
import torch

def calculate_num_jobs(task_args: dict[str, int]) -> int:
    BLOCK_SIZE = 512
    vec_size = task_args['N']
    assert vec_size % BLOCK_SIZE == 0, "N 必须是 BLOCK_SIZE 的整数倍"
    num_jobs = vec_size // BLOCK_SIZE  # 每个 job 处理 BLOCK_SIZE 个元素，因此一共需要启动 vec_size / BLOCK_SIZE 个 job
    return num_jobs

@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    BLOCK_SIZE = 512   # 目前 kdt.kernel 还不能用 global 变量，所以这里重新定义一遍
    vec_size = task_args['N']
    job_id = kdt.get_job_id()  # 获取当前 job 的 ID
    start_idx = job_id * BLOCK_SIZE  # 计算当前 job 处理的起始索引
    end_idx = start_idx + BLOCK_SIZE  # 计算当前 job 处理的结束索引

    # 分配 SPM 上的数据块
    a_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')
    b_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')
    c_tile = kdt.alloc_spm((BLOCK_SIZE,), dtype='float32')

    # 加载输入数据到 SPM
    kdt.load(io_tensors['a'][start_idx: end_idx], a_tile)
    kdt.load(io_tensors['b'][start_idx: end_idx], b_tile)

    # 执行向量加法
    kdt.add(a_tile, b_tile, c_tile)

    # 存储结果回显存
    kdt.store(c_tile, io_tensors['c'][start_idx: end_idx])

def get_kernel(task_id: int):
    assert task_id == 1
    return vector_add_kernel
