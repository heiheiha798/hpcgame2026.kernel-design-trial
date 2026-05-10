from typing import Dict

import kdt


def calculate_num_jobs_flash_attn(task_args: Dict[str, int]) -> int:
    s_qo = task_args["S_qo"]
    block_q = 128
    assert s_qo % block_q == 0, "S_qo must be a multiple of BLOCK_Q"
    return s_qo // block_q


@kdt.kernel(num_jobs_calculator=calculate_num_jobs_flash_attn)
def flash_attention_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    # 这段 kernel 的关键同样不是 Python for 循环本身，而是 ISU 的发射顺序。
    #
    # 指令类别：
    # - kdt.load / kdt.store: ISU 发射访存请求，之后在后台等待
    # - kdt.matmul: ISU 发射到 MXM 队列，之后由 MXM 真正执行
    # - reduce / max / sub / exp / fma / mul / div / copy: ISU 发射到 VXM 队列，之后由 VXM 真正执行
    #
    # 这里我们想要的流水线形状是：
    # - P[k] = Q @ K[k]^T
    # - S[k] = online softmax(P[k])
    # - O[k] = O += S[k] @ V[k]
    #
    # 但源码里不是简单地按 P[k], S[k], O[k], P[k+1], S[k+1], O[k+1] 串行执行。
    # 真正的安排是：
    # 1. 先提前发出下一块 K 的 load
    # 2. 当前轮先做 S[k] 需要的 VXM 工作（reduce/max/sub/exp/fma/copy）
    # 3. 再提前发出 P[k+1] = Q @ K[k+1]^T 到 MXM
    # 4. 最后发出 O[k] = S[k] @ V[k] 到 MXM
    #
    # 因此从时间线上看，更接近：
    # - 第 k 轮的 VXM softmax 工作
    # - 与第 k+1 轮的 P[k+1]（MXM）
    # - 和第 k 轮的 O[k]（MXM）
    # 在不同阶段互相重叠。
    #
    # 这里几个关键操作的量级也可以直接算：
    # - P[k] = Q @ K[k]^T:
    #   matmul(128, 128, 128) -> 128 * 128 * 128 / 2048 = 1024 cycles （MXM）
    # - O[k] = S[k] @ V[k]:
    #   matmul(128, 128, 128) -> 同样是 1024 cycles （MXM）
    #
    # - reduce(score, max): 128 * 128 / 128 = 128 cycles （VXM）
    # - max(row_max): 128 / 128 = 1 cycle （VXM）
    # - sub(row_max old/new): 128 / 128 = 1 cycle （VXM）
    # - exp(scale_for_old): 128 / 128 = 1 cycle （VXM）
    # - sub(score - new_max): 128 * 128 / 128 = 128 cycles （VXM）
    # - exp(score): 128 * 128 / 128 = 128 cycles （VXM）
    # - reduce(score, sum): 128 * 128 / 128 = 128 cycles （VXM）
    # - fma(row_sum): 128 / 128 = 1 cycle （VXM）
    # - copy(row_max): 128 / 128 = 1 cycle （VXM）
    # - mul(O * scale): 128 * 128 / 128 = 128 cycles （VXM）
    #
    # 所以粗略看：
    # - 一轮 P[k] / O[k] 的 MXM 工作各是 1024 cycles
    # - 一整轮 S[k] + scale(O) 的 VXM 工作大约是 516 cycles
    # 这就是为什么把 P[k+1] 压在 S[k] 后面、再把 O[k] 接上去，是值得做的。
    #
    # 这里和 task3 一样，真正的并行不是“源码并列写了两句”，
    # 而是前一条 matmul 已经被发到 MXM 队列后台执行时，
    # 当前轮 ISU 还能继续发 VXM 指令与下一条 MXM 指令。
    s_qo = task_args["S_qo"]
    s_kv = task_args["S_kv"]
    d = task_args["D"]
    block_q = 128
    block_kv = 128

    job_id = kdt.get_job_id()
    q_start = job_id * block_q
    q_end = (job_id + 1) * block_q

    q_tile = kdt.alloc_spm((block_q, d), dtype="float32")
    o_tile = kdt.alloc_spm((block_q, d), dtype="float32")
    k_tile = kdt.alloc_spm((2, block_kv, d), dtype="float32")
    v_tile = kdt.alloc_spm((2, block_kv, d), dtype="float32")

    cur_score_tile = kdt.alloc_spm((2, block_q, block_kv), dtype="float32")
    new_row_max_tile = kdt.alloc_spm((block_q,), dtype="float32")
    row_max_tile = kdt.alloc_spm((block_q,), dtype="float32")
    row_sum_tile = kdt.alloc_spm((block_q,), dtype="float32")
    cur_row_sum_tile = kdt.alloc_spm((block_q,), dtype="float32")
    scale_for_old_tile = kdt.alloc_spm((block_q,), dtype="float32")

    kdt.fill(row_max_tile, -1e30)
    kdt.load(io_tensors["Q"][q_start:q_end], q_tile)

    # 预热：
    # - 先 load K[0]
    # - 立刻发出 P[0] = Q @ K[0]^T
    # 这样第 0 轮进入循环时，score buffer0 已经对应着第一块 P。
    kdt.load(io_tensors["K"][0:block_kv], k_tile[0])
    kdt.matmul(q_tile, kdt.transpose(k_tile[0], 0, 1), out=cur_score_tile[0], accumulate=False)

    for kv_block_id in range(s_kv // block_kv):
        # 先预取下一块 K。这样当前轮做 softmax 的时候，下一块 K 可以在后台返回。
        if kv_block_id + 1 < s_kv // block_kv:
            next_start = (kv_block_id + 1) * block_kv
            next_end = next_start + block_kv
            kdt.load(io_tensors["K"][next_start:next_end], k_tile[(kv_block_id + 1) % 2])

        # 当前轮再 load V[k]。因为 O[k] = S[k] @ V[k] 这一轮就要用到它。
        kdt.load(io_tensors["V"][kv_block_id * block_kv : (kv_block_id + 1) * block_kv], v_tile[kv_block_id % 2])

        # 以下是一整段 S[k] 的 VXM 工作：
        # 从 P[k] 做 row max / rescale / exp / row sum，更新 online softmax 状态。
        kdt.reduce(cur_score_tile[kv_block_id % 2], 1, op="max", out=new_row_max_tile)
        kdt.max(new_row_max_tile, row_max_tile, new_row_max_tile)

        kdt.sub(row_max_tile, new_row_max_tile, scale_for_old_tile)
        kdt.exp(scale_for_old_tile, scale_for_old_tile, 2.7182818284590451)

        kdt.sub(
            cur_score_tile[kv_block_id % 2],
            kdt.broadcast_to(kdt.unsqueeze(new_row_max_tile, 1), 1, block_kv),
            cur_score_tile[kv_block_id % 2],
        )
        kdt.exp(cur_score_tile[kv_block_id % 2], cur_score_tile[kv_block_id % 2], 2.7182818284590451)

        kdt.reduce(cur_score_tile[kv_block_id % 2], 1, op="sum", out=cur_row_sum_tile)
        kdt.fma(row_sum_tile, scale_for_old_tile, cur_row_sum_tile, row_sum_tile)
        kdt.copy(new_row_max_tile, row_max_tile)

        # 在 S[k] 处理完后，立刻发出 P[k+1] = Q @ K[k+1]^T。
        # 这样下一块的 score 计算会在 MXM 后台开始跑，不必等 O[k] 完成。
        if kv_block_id + 1 < s_kv // block_kv:
            kdt.matmul(
                q_tile,
                kdt.transpose(k_tile[(kv_block_id + 1) % 2], 0, 1),
                out=cur_score_tile[(kv_block_id + 1) % 2],
                accumulate=False,
            )

        # 最后发出 O[k] 的更新：先按 online softmax 缩放旧 O，再做 S[k] @ V[k]。
        # 这一步同样走 MXM / VXM，与前面发出去的 P[k+1] 在硬件队列里形成重叠。
        kdt.mul(o_tile, kdt.broadcast_to(kdt.unsqueeze(scale_for_old_tile, 1), 1, d), o_tile)
        kdt.matmul(cur_score_tile[kv_block_id % 2], v_tile[kv_block_id % 2], o_tile, accumulate=True)

    kdt.div(o_tile, kdt.broadcast_to(kdt.unsqueeze(row_sum_tile, 1), 1, d), o_tile)
    kdt.store(o_tile, io_tensors["O"][q_start:q_end])


def get_kernel(task_id: int):
    assert task_id == 4
    return flash_attention_kernel
