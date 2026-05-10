from typing import Dict

import kdt


def calculate_num_jobs(task_args: dict[str, int]) -> int:
    return 1


# 任务 1 的思路：
# 1. 16384 元素时，a_tile 和 b_tile 各占 64KB，正好塞满 128KB SPM。
#    这种写法只能做 inplace add，无法再额外放一个 c_tile，也无法做双缓冲。
# 2. 想让 store 和下一轮 load 形成流水，就需要把 add 的结果写到独立的 SPM，
#    否则 store 还在读取输出 buffer 时，下一轮 load 不能立刻覆盖同一块 SPM。
# 3. 因此这里把 BLOCK_SIZE 改成 4096。此时单个 tile 为 16KB，
#    两组 (a, b, c) buffer 一共占 2 * 3 * 16KB = 96KB，可以放进 128KB SPM。
# 4. 这样就能做两组 buffer 的 ping-pong：
#    当前组做 add/store 的同时，下一组提前 load 下一块数据。
# 5. 这里看起来只是一个 for 循环，但真正的流水由 ISU 完成：
#    ISU 按源码顺序发射指令，每周期最多发一条；load/store 发射后会在后台等待，
#    add 发射后会进入 VXM 计算队列。因此“源码中的先后顺序”会直接影响能否尽早预取。
# 6. 这里把“下一块的两条 load”放在 add/store 之前，是为了让 ISU 先用两个周期
#    把预取请求发出去。随后再发 add，当前块的计算和 store 就能与下一块的访存重叠。
#    如果把 add/store 写在前面，那么后面的 load 只能更晚发射，预取窗口会被压缩。
# 7. 这里的关键不是“load 更快”，而是 store 发射后不需要等它完成，
#    只要不去覆盖它仍在读取的那组 buffer，就可以继续对另一组 buffer 发射 load/add。
@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    block_size = 4096
    vec_size = task_args["N"]
    num_chunks = vec_size // block_size

    a_tiles = kdt.alloc_spm((2, block_size), dtype="float32")
    b_tiles = kdt.alloc_spm((2, block_size), dtype="float32")
    c_tiles = kdt.alloc_spm((2, block_size), dtype="float32")

    # 先把第 0 块装入 buffer0。之后每轮循环都先让 ISU 发射下一块的 load，
    # 再发射当前块的 add/store，把访存延迟尽量提前隐藏掉。
    kdt.load(io_tensors["a"][0:block_size], a_tiles[0])
    kdt.load(io_tensors["b"][0:block_size], b_tiles[0])

    for chunk_id in range(num_chunks):
        nxt_buf = (chunk_id + 1) % 2
        start_idx = chunk_id * block_size
        end_idx = start_idx + block_size

        if chunk_id != num_chunks - 1:
            nxt_start = (chunk_id + 1) * block_size
            nxt_end = nxt_start + block_size
            # 这两条 load 与当前块的 add/store 使用不同 buffer，因此可以先被 ISU 发射，
            # 让下一块数据在后台等待返回。
            kdt.load(io_tensors["a"][nxt_start:nxt_end], a_tiles[nxt_buf])
            kdt.load(io_tensors["b"][nxt_start:nxt_end], b_tiles[nxt_buf])

        cur_buf = chunk_id % 2
        kdt.add(a_tiles[cur_buf], b_tiles[cur_buf], c_tiles[cur_buf])
        kdt.store(c_tiles[cur_buf], io_tensors["c"][start_idx:end_idx])


def get_kernel(task_id: int):
    assert task_id == 1
    return vector_add_kernel
