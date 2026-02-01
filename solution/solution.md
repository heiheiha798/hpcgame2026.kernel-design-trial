# 算子设计初探（kernel-design-trial）题目解析

这篇文档中囊括了 HPC Game 2026 Kernel Design Trial（算子设计初探）赛题的全部解析内容。

> 本文档中会时不时地出现这种格式的引用块，这代表这些技巧不仅在优化 KDT-TPU 上的程序有用，在实际的 GPU 编程中也同样适用。

## 任务 1：向量加法

这是最简单的任务：实现两个向量的加法运算。

想拿到正确性分数，把题面中提供的示例程序抄一遍即可。具体来说，开若干个 job（或者在一个 job 里面写一个大循环也行），先使用 `kdt.load` 把输入向量 `a` 和 `b` 从全局内存加载到 SPM，然后在 SPM 里进行逐元素相加，最后使用 `kdt.store` 把结果写回全局内存，就可以了。这个做法可以通过测试点 1，但会因为模拟超时而无法通过测试点 2。（`solution/task1/naive.py`）

为什么题面中的代码无法通过测试点 2 呢？因为它的每个 job 只处理 4 个元素，因此在测试点 2 中需要启动 $64 \times 16384 / 4 = 262144$ 个 job，这对于性能辣鸡的 Python 模拟器来说实在是太多了。因此，想拿到测试点 2 的正确性分数，就需要减少 job 数量。将常量 `BLOCK_SIZE` 改大（512 以上应该就可以）即可拿到测试点 2 的正确性分数。（`solution/task1/larger-block.py`）

如何拿到测试点 2 的性能分数呢？聪明的你应该发现了，改大 `BLOCK_SIZE` 就可以少吃一些内存传输延迟，毕竟在 KDT-TPU 中，内存传输延迟是按传输次数计算的，而不是按传输数据量计算的。因此，将 `BLOCK_SIZE` 开到 16384（SPM 容量允许的最大值），便可以拿到一半左右的性能分数。（`solution/task1/largest-block.py`）

> 增大 BLOCK_SIZE（也即单次处理的数据量），有助于中和那些固定开销，提高性能。

那么如何拿到满分呢？我们不妨考虑一下目前算子的执行时序：

- 花 50 周期把数据运进来
- 花 $16384/128 = 128$ 周期做计算
- 花 50 周期把数据写回去

我们一共花了 228 周期，但这里面只有 128 周期是在做有用的计算，这太浪费了！

那该怎么办呢？重叠计算与访存！

首先，本任务中的 SM 数量为 1，因此不同 job 之间天生就是串行执行的，无法通过并行 job 来重叠计算与访存。但我们可以在单个 job 内部实现计算与访存的重叠。我们先把代码改成“只启动一个 job，由这个 job 来处理所有的加法任务”的样子，然后在这个 job 里做以下的事情：

1. 开六个大小为 4096 个 float 的 SPM tile，分别叫 a0, b0, c0, a1, b1, c1
2. 读取 a0 和 b0（为 a 和 b 的前 4096 个数字）
3. 读取 a1 和 b1（为 a 和 b 中接下来的 4096 个数字）
4. 对 a0 和 b0 做加法，并把结果写回 c0
5. 把 c0 写回全局内存（按照 KDT-TPU“顺序发射，乱序执行”的规则，这一步需要等到 4 结束后才能发射）
6. 读取 a0 和 b0（为 a 和 b 中接下来的 4096 个数字）
7. 对 a1 和 b1 做加法，并把结果写回 c1
8. 把 c1 写回全局内存
9. 读取 a1 和 b1（为 a 和 b 中接下来的 4096 个数字）
10. ...

上面的做法就叫做 ping-pong buffer。该做法的本质是维护两组 buffer，在一组 buffer 上进行计算的同时，另一组 buffer 正在进行访存操作，从而实现计算与访存的重叠。这种方式可以拿到满分（`solution/task1/pingpong.py`）。

> 掩盖计算与访存的延迟可以大幅提高算子性能。

> 通过在单个 job 内部使用 ping-pong buffer，可以实现计算与访存的重叠，从而提升性能。

## 任务 2：矩阵乘法

naive 做法很简单：将结果矩阵 C 切成 `BLOCK_M x BLOCK_N` 的小块，每个 job 负责计算一个小块。每个 job 里面维护一个临时的累加 buffer，遍历所有的 K，把对应的 A 和 B 的小块做矩阵乘法并加到累加 buffer 上即可（`solution/task2/naive.py`）。

> 这种将 C 矩阵切分为小块，每个 job 计算一小块的做法，是现代加速器（比如 NVIDIA GPU, Google TPU）计算矩阵乘法的经典做法。

但这样做还有之前的问题：拿取数据有 $L_{mem} = 1000$ 周期的延迟，在此期间我们什么有用的计算都做不到！如此成績，使人汗顏，羞也不羞！我们仍然可以使用任务一中的 ping-pong buffer 解决这个问题，只需要：

```python3
# Load the first tile
cur_A_tile = A_tile[0]
cur_B_tile = B_tile[0]
kdt.load(cur_A_global[:, 0*BLOCK_K: 1*BLOCK_K], cur_A_tile)
kdt.load(cur_B_global[0*BLOCK_K: 1*BLOCK_K, :], cur_B_tile)

for k in range(0, K//BLOCK_K):
    # Load the next tile
    if k < K//BLOCK_K - 1:
        nxt_A_tile = A_tile[(k+1) % NUM_STAGES]
        nxt_B_tile = B_tile[(k+1) % NUM_STAGES]
        kdt.load(cur_A_global[:, (k+1)*BLOCK_K: (k+2)*BLOCK_K], nxt_A_tile)
        kdt.load(cur_B_global[(k+1)*BLOCK_K: (k+2)*BLOCK_K, :], nxt_B_tile)
    # Compute on the current tile
    cur_A_tile = A_tile[k % NUM_STAGES]
    cur_B_tile = B_tile[k % NUM_STAGES]
    kdt.matmul(cur_A_tile, cur_B_tile, C_tile, accumulate=True)
```
说白了还是那招：在计算当前块的时候，提前加载下一个块的数据。对于这道题目的配置（$L_{mem} = 1000$），取 `BLOCK_M = BLOCK_N = BLOCK_K = 128`，即可在满足 SPM 大小要求的情况下，让单个块的计算耗时（$128 \times 128 \times 128 / 2048 = 1024$ 周期）大于 $L_{mem}$。

## 任务 3：带有细粒度缩放的矩阵乘法

这个任务在任务 2 的基础上增加了细粒度缩放（scale）操作，`A` 和 `B` 在 K 维度上，每 64 个元素共享一个缩放因子。由此，也诞生了两种不同的实现方案：

1. **先缩放后乘法**：在每次加载 `A` 和 `B` 的块之后，先对它们进行缩放，然后再进行矩阵乘法。
2. **先乘法后缩放**：在矩阵乘法完成之后，再对结果进行缩放，最后累加到累加块上。

其中，DeepGEMM 采取了后一种做法，这主要是为了利用“fp8 矩阵乘法比 bf16 快一倍”的特性，从而提升整体的矩阵乘法性能。但在 KDT-TPU 上，FP32 是唯一的计算精度，因此两种做法理论上都可以获得满分。

### 先缩放后乘法

简单的实现见 `solution/task3/naive.py`，其相当于在 task2 的基础上增加了缩放操作。

在其基础上添加计算 - 访存流水，可以拿到大约 80% 的分数，详见 `solution/task3/pipeline.py`。

那么，为什么上面的实现无法获取满分呢？我们可以分析一下它的执行时序，结论是：由于其在矩阵乘法（`kdt.matmul`）之后就要加载本 buffer 的下一个块的数据，而这需要等待矩阵乘法执行完成，进而导致下一轮循环中的 `kdt.mul` 操作必须等到矩阵乘法完成后才能发射，从而无法完全掩盖 `kdt.mul` 的延迟。

解决方法也很简单：在 `solution/task3/pipeline.py` 中，我们是“做完当前块的矩阵乘法之后，发射当前 spm tile 的下一次数据的 load，然后再做下一个块的 mul”，只要改成“做完当前块的矩阵乘法之后，做下一个块的 mul，然后发射当前 spm tile 的下一次数据的 load”即可，见 `solution/task3/fully-pipelined.py`。

> “优化算子”的本质就是在优化瓶颈资源的利用率，让其一直满载，同时将使用了其他资源的操作隐藏到瓶颈资源的计算时间中去

### 先乘法后缩放

简单的实现见 `solution/task3/naive-impl2.py`。

完全 pipelined 的实现见 `solution/task3/fully-pipelined-impl2.py`。

工业级 CUDA 实现：https://github.com/deepseek-ai/DeepGEMM/blob/0f5f2662027f0db05d4e3f6a94e56e2d8fc45c51/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d1d.cuh

## 任务 4：Flash Attention

简单的实现见 `solution/task4/naive.py`。

这个实现还是有之前的问题：所有东西都是串行执行的，无法掩盖延迟。如果我们可以将 attention 的计算过程拆分为三个阶段（stage）：
1. `P[k]` 阶段：计算 $P[k] = Q \ K[k]^T$
2. `S[k]` 阶段：计算 $S[k] = \text{softmax}(P[k])$
3. `O[k]` 阶段：缩放 O，并计算 $O += S[k] \ V[k]$

其中，$k$ 代表当前正在处理的 K/V 块的下标。

那么在该实现中，我们的 pipeline 长这样：`P[0], S[0], O[0], P[1], S[1], O[1], ...`。也就是说，必须等到 `P[k]` 完成之后，才能发射 `S[k]`，而 `S[k]` 完成之后，才能发射 `O[k]`。这导致了 `S[k]` 和 `O[k]` 的延迟无法被掩盖，MXM 和 VXM 的利用率不高。

我们先来分析一下算子的瓶颈是在 VXM 还是在 MXM 中。取 $D = 128$，`BLOCK_QO` = `BLOCK_KV` = 128，那么处理单个块的 MXM 与 VXM 耗时如下：
- MXM 理论计算周期为 `BLOCK_QO*BLOCK_KV*(D+D)/2048` = 2048 周期
- VXM 理论计算周期为 `BLOCK_QO*BLOCK_KV/128 * 4 + BLOCK_QO*D/128` = 512+128 = 640 周期（前面的 `*4` 分别来自 reduce 取 max，减法，softmax，reduce 取 sum 四步；后面的加法来自缩放原来的 O）

因此，瓶颈在 MXM 上，我们要优化 MXM 的利用率。

那应该怎样优化呢？如果不考虑访存延迟的话，我们可以把 pipeline 改成 `P[0], S[0], P[1], O[0], S[1], P[2], O[1], S[2], P[3], O[2], S[3], P[4], O[3], S[4], P[5], O[4], ...`，相当于是把 `O[k]` 给延后了一步执行。这样，计算 `S[k]` 就可以被 `O[k-1]` 的计算时间掩盖掉，从而提升 MXM 的利用率。至于访存？仿照 PingPong buffer，提前发射拷贝请求即可。

详见 `solution/task4/pipelined.py`。

DeepSeek FlashMLA 仓库的 Sparse Attention on NVIDIA sm100 architecture 算子也使用了类似的思路：https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/sm100/prefill/sparse/fwd/head128/phase1.cuh

感兴趣的同学可以读一读 [这篇 Blog](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20250422-new-kernel-deep-dive.md)，里面详细介绍了一个与本算子相似的 Flash MLA 算子的设计思路，包括这个算子如何精巧地改造 online exp 算法与排布执行时序，让 CUDA Core（相当于 VXM）与 Tensor Core（相当于 MXM）的计算重叠，将 exp 的延迟隐藏到矩阵乘法背后。
