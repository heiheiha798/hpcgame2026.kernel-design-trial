"""
Main simulator for KDT-DSL IR.

Executes CompiledKernel using NumPy on CPU, handling multiple jobs sequentially.
"""

import numpy as np
import torch
from typing import Dict
from kdt.language.frontend import CompiledKernel
from .execution_context import ExecutionContext
from .execution_visitor import ExecutionVisitor

class Simulator:
    """
    Simulator for KDT-DSL IR.

    Executes a CompiledKernel on CPU using NumPy, simulating the KDT-TPU execution model.
    """

    @staticmethod
    def simulate(compiled_kernel: CompiledKernel, io_tensors: Dict[str, torch.Tensor]) -> None:
        """
        Simulate execution of a compiled kernel.

        Args:
            compiled_kernel: Compiled kernel with IR and task arguments
            io_tensors: Dictionary mapping tensor names to PyTorch tensors
        """
        kernel_ir = compiled_kernel.kernel_ir
        start_lineno = compiled_kernel.start_lineno

        # Execute each job sequentially
        for job_id in range(kernel_ir.num_jobs):
            context = ExecutionContext(job_id, start_lineno)

            for tile_storage in kernel_ir.io_tile_storage_defs:
                tensor = io_tensors[tile_storage.name]
                array = tensor.detach().numpy()
                context.allocate_global_storage(tile_storage, array)
            
            for tile_storage in kernel_ir.spm_tile_storage_defs:
                context.allocate_spm_storage(tile_storage)

            visitor = ExecutionVisitor(context)
            kernel_ir.accept(visitor)

        # NOTE. Since we've assigned input/output tensors as in-place numpy array views, we don't need to update output tensors
