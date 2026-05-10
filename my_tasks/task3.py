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
    # 这段代码的重点不是 Python for 循环本身，而是“ISU 按什么顺序发射指令”。
    #
    # 指令类别：
    # - kdt.load / kdt.store: ISU 发射访存请求，之后在后台等待返回
    # - kdt.mul: ISU 发射到 VXM 队列，之后由 VXM 真正执行
    # - kdt.matmul: ISU 发射到 MXM 队列，之后由 MXM 真正执行
    #
    # 这里真正想实现的是：
    # - buffer0 的 matmul 在 MXM 跑的时候
    # - buffer1 的 mul 在 VXM 跑
    # - 更远处 future buffer 的 load 在后台飞
    #
    # 把前几轮展开来看更直观：
    # - 预热：先把 buffer0/1/2/3 都 load 好
    # - 第 0 轮：对 buffer0 做两次 mul，然后发射 matmul(buffer0)
    # - 第 1 轮：对 buffer1 做两次 mul；这时 matmul(buffer0) 仍在 MXM 后台执行，
    #   所以 buffer1 的 VXM 工作是在和 buffer0 的 MXM 工作重叠。
    #   接着补发更远的 load 到 buffer0，最后再发射 matmul(buffer1)。
    # - 第 2 轮：同理，buffer2 的 VXM 与前面已经发出去的 matmul(buffer1) / matmul(buffer0)
    #   在时间上重叠，然后再补发未来 tile 的 load。
    #
    # 这里每轮的大致计算开销也可以直接算出来：
    # - Ab_tile 的 mul: 128 * 64 / 128 = 64 cycles （走 VXM）
    # - Bb_tile 的 mul: 64 * 128 / 128 = 64 cycles （走 VXM）
    #   所以每轮 VXM 一共大约 128 cycles
    # - matmul(128, 64, 128): 128 * 128 * 64 / 2048 = 512 cycles （走 MXM）
    #
    # 因此理想情况是：
    # - 当前轮 128 cycles 的 VXM 工作，尽量塞进前一轮 512 cycles 的 MXM 工作背后
    # - 这样 VXM 不会把 MXM 长时间卡空，整体利用率才会上去
    #
    # 所以“buffer1 的 VXM 和 buffer0 的流水起来了”不是因为源码里把它们写在同一行，
    # 而是因为：
    # 1. matmul(buffer0) 在上一轮已经发到 MXM 里，仍在后台执行
    # 2. 当前轮 ISU 可以继续把 mul(buffer1) 发到 VXM
    # 3. VXM 和 MXM 是不同队列，因此它们能并行推进
    n = task_args["N"]
    k = task_args["K"]
    block_m = 128
    block_n = 128
    block_s = 64
    num_stages = 4

    job_id = kdt.get_job_id()
    block_row = job_id // (n // block_n)
    block_col = job_id % (n // block_n)

    row_start = block_row * block_m
    col_start = block_col * block_n

    ab_tiles = kdt.alloc_spm((num_stages, block_m, block_s), dtype="float32")
    as_tiles = kdt.alloc_spm((num_stages, block_m), dtype="float32")
    bb_tiles = kdt.alloc_spm((num_stages, block_s, block_n), dtype="float32")
    bs_tiles = kdt.alloc_spm((num_stages, block_n), dtype="float32")
    c_tile = kdt.alloc_spm((block_m, block_n), dtype="float32", init_value=0)

    cur_ab_global = io_tensors["Ab"][row_start : row_start + block_m, :]
    cur_as_global = io_tensors["As"][row_start : row_start + block_m, :]
    cur_bb_global = io_tensors["Bb"][:, col_start : col_start + block_n]
    cur_bs_global = io_tensors["Bs"][:, col_start : col_start + block_n]
    cur_c_global = io_tensors["C"][row_start : row_start + block_m, col_start : col_start + block_n]

    # 预热阶段：先把前 num_stages 个 tile 装进 ring buffer。
    # 这样第 0 轮开始时，buffer0/1/2/3 都已经 ready。
    for stage_id in range(num_stages):
        k_start = stage_id * block_s
        k_end = k_start + block_s
        kdt.load(cur_ab_global[:, k_start:k_end], ab_tiles[stage_id])
        kdt.load(cur_as_global[:, stage_id], as_tiles[stage_id])
        kdt.load(cur_bb_global[k_start:k_end, :], bb_tiles[stage_id])
        kdt.load(cur_bs_global[stage_id, :], bs_tiles[stage_id])

    for k_block_id in range(k // block_s):
        cur_buf = k_block_id % num_stages

        # 当前轮先处理当前 buffer 的缩放，把两次 mul 发到 VXM。
        # 如果这是第 1 轮及以后，那么上一轮的 matmul 已经在 MXM 后台跑着了，
        # 因此这里的 VXM 工作会和前一轮的 MXM 工作重叠。
        kdt.mul(
            ab_tiles[cur_buf],
            kdt.broadcast_to(kdt.unsqueeze(as_tiles[cur_buf], 1), 1, block_s),
            ab_tiles[cur_buf],
        )
        kdt.mul(
            bb_tiles[cur_buf],
            kdt.broadcast_to(kdt.unsqueeze(bs_tiles[cur_buf], 0), 0, block_s),
            bb_tiles[cur_buf],
        )

        # 再把“更远的一块”重新装回已经快用完的旧 buffer。
        # 这里不是给当前轮立刻使用，而是提前为更后面的轮次准备数据。
        #
        # 例子：
        # - 第 1 轮时，cur_buf = 1，此时回填的是 buffer0，对应更远处的 tile4
        # - 第 2 轮时，cur_buf = 2，此时回填的是 buffer1，对应更远处的 tile5
        #
        # 这样做的意义是：让未来 tile 的 load 尽量早发出去，
        # 用当前/前一轮的 MXM 计算时间去覆盖这批访存延迟。
        if k_block_id != 0 and (k_block_id - 1) + num_stages < k // block_s:
            next_k_block_id = (k_block_id - 1) + num_stages
            refill_buf = (k_block_id - 1) % num_stages
            next_k_start = next_k_block_id * block_s
            next_k_end = next_k_start + block_s
            kdt.load(cur_ab_global[:, next_k_start:next_k_end], ab_tiles[refill_buf])
            kdt.load(cur_as_global[:, next_k_block_id], as_tiles[refill_buf])
            kdt.load(cur_bb_global[next_k_start:next_k_end, :], bb_tiles[refill_buf])
            kdt.load(cur_bs_global[next_k_block_id, :], bs_tiles[refill_buf])

        # 最后再发射当前 buffer 的 matmul 到 MXM。
        # 这条指令发出去之后，不会阻止下一轮继续发射另一个 buffer 的 mul/load，
        # 因此后面的 buffer 会自然接到这条 matmul 的后面，形成深流水。
        kdt.matmul(ab_tiles[cur_buf], bb_tiles[cur_buf], c_tile, accumulate=(k_block_id != 0))

    kdt.store(c_tile, cur_c_global)


def get_kernel(task_id: int):
    assert task_id == 3
    return matmul_with_scale_kernel
