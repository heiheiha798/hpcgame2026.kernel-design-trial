from typing import Dict, List

import kdt
import torch

def calculate_num_jobs_matmul(task_args: Dict[str, int]):
    return 1
    
@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul)
def kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    a = kdt.alloc_spm((16, 128))
    b = kdt.alloc_spm((16, 128))
    c = kdt.alloc_spm((16, 128))
    d = kdt.alloc_spm((128, 64))

    out1 = kdt.alloc_spm((16, 128))
    out2 = kdt.alloc_spm((16, 64))
    out3 = kdt.alloc_spm((16, 128))
    out4 = kdt.alloc_spm((128,))
    kdt.load(io_tensors['a'], a)
    kdt.add(a, b, out=out1)
    kdt.matmul(a, d, out=out2)
    kdt.mul(out1, c, out=out3)
    kdt.sub(a[2], b[2], out=out4)

def test():
    a = torch.randn((16, 128), dtype=torch.float32)

    task_args = {}
    io_tensors = {'a': a}

    compiled_kernel = kernel.compile(task_args, io_tensors)
    compiled_kernel.print_ir()
    tpu_spec = kdt.TPUSpec(num_sms=1, load_store_latency=100)
    num_cycles = kdt.launch_kernel(compiled_kernel, io_tensors, tpu_spec)

    print("num_cycles:", num_cycles)

if __name__ == '__main__':
    test()
