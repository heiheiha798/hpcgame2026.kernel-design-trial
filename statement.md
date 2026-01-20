# 流水排排乐（kernel-design-trial）

## 背景

想接触 GPU 算子设计，却苦于 CuTe / CUTLASS 太难写而不会编写？想精确控制算子内部的时序和流水线，却因为 Triton / cuTile 等语言的抽象层次过高而无法实现？想了解 GPU 硬件架构，却苦于没有实战经验？现在，你的机会来了！

无需掌握复杂的 CUDA C++ 语法，无需了解 CuTe / CuTe DSL 中复杂的 layout 格式。在这道题目中，你将使用我们设计的一个高度简化的 GPU kernel 设计语言（名叫 kernel-design-trail DSL，简称 KDT-DSL），以“数据块”（Tile）为粒度，设计逻辑、排布流水，最终编写属于你的高性能算子！

## 题目总览

由于这道题目的题面比较长（不过别怕，主要的篇幅都在描述那个 KDT-DSL 该怎么写），所以我们先来一个总览。整个题目大概分为这几个部分：

- 我们首先会提供必要的 GPU 硬件的背景知识，以及 KDT-DSL 的设计思路和语法介绍。
- 接下来，我们将给出具体的任务要求，包括输入输出规格、性能目标等。任务类似于“实现一个计算 $\vec c = \vec a + \vec b$ 的算子”或者“实现一个矩阵乘法”。你需要使用 KDT-DSL 编写对应的算子，并且达到一定的性能指标。
- 编写好算子之后，你可以使用我们提供的模拟器来测试和验证你的设计。模拟器会做以下几件事情：
    1. 功能验证：使用 CPU 模拟你的算子的执行，确保你的算子在功能上是正确的。
    2. 性能评估：使用 CPU 模拟 GPU 上的执行，计算你的算子的吞吐量、延迟等性能指标。
    3. 根据上述两个指标打分。
- 准备好之后，就可以提交你的设计了！我们会根据你的设计进行评测，并给出反馈。理论上评测机返回的得分应该和你本地模拟器跑出来的结果是一致的。

## GPU 体系结构建模

在介绍 KDT-DSL 之前，我们先简单介绍一下我们所使用的 GPU（下文称为 KDT-GPU）体系结构模型。这个模型是一个高度简化的版本，主要目的是让你能够专注于算子设计，而不需要过多关注底层硬件细节。

KDT-GPU 包含两个关键组件：SM（可以理解为某种意义上的“计算核心”）和显存。其中，SM 负责发射各种指令，进行计算任务，而显存则负责存储数据。SM 和显存之间通过一个高带宽的总线连接，这个总线的带宽、以及显存的带宽均是无限的，但每次传输的延迟均为 $L_{mem}$ 个时钟周期，其中 $L_{mem}$ 是一个预定义的常数，在不同测试点中不同。这意味着，当 SM 发起一次内存访问请求后，需要等待 $L_{mem}$ 个时钟周期才能收到数据。

每个 SM 内部包含四个单元：向量计算单元（VXM）、矩阵乘法计算单元（MXM）、片上存储（Scratchpad memory, SPM）以及指令发射调度单元（Issue & scheduling unit, ISU）。其中，MXM 能且仅能负责计算矩阵乘法指令 `kdt.matmul`，而 VXM 则负责其他所有计算指令（包括向量加法、标量乘法等）。MXM 和 VXM 的输入、输出均为 SPM，访存指令则是在 SPM 和显存之间来回搬运数据。整个 KDT-GPU 包含若干 SM，不同 SM 之间是完全独立的，互不干扰。每个 SM 都有自己的 MXM, VXM, SPM 和 ISU。

每个 SM 内部拥有一指令发射调度单元（ISU），负责本 SM 的指令的发射与调度。每个 SM 的 ISU 内部都会维护一个 32 位的特殊寄存器 Program Counter (PC)，初始值为 0。在运行时，ISU 会反复进行以下工作：

- 读取并解析当前 PC 指向的 KDT-DSL 指令。
- 如果这条指令是计算指令（比如计算两个小块的矩阵乘法），则将这条指令发射到对应的计算单元（MXM 或 VXM），并让 PC 指向下一条指令。
- 如果这条指令是控制流指令（比如跳转指令），则根据指令的语义修改 PC 的值，从而实现跳转等控制流操作。

KDT-GPU 遵循着“顺序发射，乱序执行”的逻辑，也即，只要一条指令不依赖于之前的指令的数据，那么它就可以立刻发射，无需等待之前的指令执行完成；如果一条指令依赖于之前的某条指令，那么它需要等待被依赖的指令执行完成后才能发射，后面的指令也不能先于这条指令发射。

MXM 和 VXM 都有自己的指令队列，在发射计算指令时，ISU 会将这条计算指令放入 MXM 或 VXM 的指令队列中。MXM 和 VXM 会按照“先进先出”的顺序，依次处理自己的指令队列中的每条指令。

举个例子，对于以下代码（代码前的中括号代表行号）：

```python
[1] out1 = kdt.add(a, b)
[2] out2 = kdt.matmul(a, b)
[3] out3 = kdt.mul(out1, c)
[4] out4 = kdt.sub(a, b)
```

那么，KDT-GPU 的执行顺序如下：

- 初始时，PC 指向 [1]
- 发射 [1]，向 VXM 中提交 `out = a+b` 计算任务，将 PC 更新至 [2]
- 发现 [2] 不依赖 [1] 的数据，所以无需等待 [1] 完成，直接向 MXM 提交计算 `out2 = matmul(a, b)` 的计算任务，并将 PC 更新至 [3]
- 发现 [3] 依赖于 [1] 的输出，因此等待 [1] 执行完成，然后向 VXM 提交 `out3 = out1 * c` 的计算任务，并将 PC 更新至 [4]
- 发现 [4] 不依赖于之前的任何指令的输出，因此直接向 VXM 提交 `out4 = a - b` 的计算任务

请注意，由于 KDT-GPU 是“顺序发射”的，因此哪怕 [4] 不依赖于 [1] 或 [2]，ISU 也不会在发射 [3] 之前就发射 [4]。

## KDT-GPU 指令单元吞吐

每个 KDT-GPU 的 SM 内部都有一块大小为 512 KB (524288 Bytes) 的 Scratchpad memory（SPM），负责存储 MXM 和 VXM 的输入和输出。这块 SPM 的带宽是无限的，读取延迟为 0。

## 编程模型

这一章会大体概括 KDT-DSL 的编程模型。

KDT-DSL 是一种面向数据块（Tile）的编程语言，设计目标是让用户能够方便地描述数据块之间的计算和数据传输。每一个使用 KDT-DSL 编写的 Kernel 在运行时都会启动指定个数个 Job，每个 Job 会被分配到某一个 SM 上执行，每个 SM 每一时刻最多只能执行一个 Job。如果有多个 Job 被分配到同一个 SM 上，那么这些 Job 会被顺序执行。

从最外层来看，KDT-DSL 包含两个部分：对于 Job 内部计算细节的描述，以及应该启动多少个 Job，其接口如下：

```python
def calculate_num_jobs(task_args: dict[str, ...]) -> int:
    # 计算应该启动多少个 job 并返回
    # num_jobs = ...
    return num_jobs

@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def my_kernel(...):
    # 这里是 job 内部的计算逻辑
    ...
```

在 Job 的计算逻辑内部，你可以调用各种 KDT-DSL 指令来描述计算和数据传输。

在 KDT-DSL 中，所有的数据均以“数据块”（Tile）的形式进行处理。每个数据块都是一个多维数组，包含若干个元素。数据块的形状（shape）和数据类型（dtype）均可以自定义。KDT-DSL 支持以下几种数据类型：

## KDT-DSL 介绍

### 数据块创建指令

#### `kdt.alloc_spm`

```python
kdt.alloc_spm(shape: tuple[int, ...], dtype: str, init_value: optional = None) -> Tile
```

```python
tile = kdt.alloc_spm((16, 16), dtype='float32', init_value=0.0)
```

### 计算指令

#### `kdt.exp`

使用 2 以外的底数会变慢

#### `kdt.log`

#### `kdt.pow`

#### `kdt.max`

#### `kdt.min`

#### `kdt.matmul`

#### `kdt.add` / `kdt.sub` / `kdt.mul` / `kdt.div` / `kdt.fma`

#### `kdt.le` / `kdt.leq` / `kdt.eq` / `kdt.neq`

#### `kdt.and` / `kdt.or`

#### `kdt.cast`

### 选择指令

#### `kdt.where`

### 形状变换指令

#### `kdt.view_as`

#### `kdt.broadcast_to`

#### `kdt.reduction`

### 数据传输指令

数据传输指令包括两个：`kdt.load`（将数据从显存搬运至 SM 内部的 SPM），以及 `kdt.store`（将数据从 SPM 搬运至显存）。

#### `kdt.load`

#### `kdt.store`

### 控制流指令

#### `kdt.range`

## 测试点与评分标准

## 参考资料与备注

备注：
- 本题目中的 KDT-DSL 是我们专门为这道题目设计的一个简化版的 GPU kernel 设计语言，并不对应任何现有的实际编程语言。
- 本题目中的 GPU 体系结构模型是一个高度简化的版本，简化得甚至不太符合实际的 GPU 设计，仅用于教学和练习目的。说实话，比起 GPU，这个模型更像是一个位于 NVIDIA GPU、Google TPU、华为昇腾等硬件之间的“中间版”。
- 如果你真的想涉足 GPU 编程，想像这道题一样精细控制算子内部设计，但又不想接触繁杂的 CUDA / CuTe / CUTLASS，那么建议尝试 [TileLang](https://github.com/tile-ai/tilelang)。
