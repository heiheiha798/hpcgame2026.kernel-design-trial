"""
Execution visitor for KDT-DSL IR.

Visits IR nodes and executes them using NumPy operations.
"""

import numpy as np
from typing import Dict, Any, Optional, Union
from kdt.ir import *
from kdt.ir.ir_visitor import AutoRecursiveIRVisitor
from kdt.language.errors import InternalError
from .execution_context import ExecutionContext

class ExecutionVisitor(AutoRecursiveIRVisitor):
    """
    Visitor that executes KDT-DSL IR using NumPy.

    This visitor evaluates expressions to scalar values and executes instructions
    using NumPy operations on array views.

    Attributes:
        context: ExecutionContext for current job
    """

    def __init__(self, context: ExecutionContext):
        super().__init__()
        self.context = context

    # ----------------------------------------------------------------------
    # Expression evaluation
    # ----------------------------------------------------------------------

    def visit_ConstantExpr(self, node: ConstantExpr) -> Union[int, float, bool]:
        """Evaluate constant expression."""
        return node.value

    def visit_GetJobIdExpr(self, node: GetJobIdExpr) -> int:
        """Evaluate job ID expression."""
        return self.context.job_id

    def visit_LoopVarExpr(self, node: LoopVarExpr) -> Any:
        return self.context.get_loop_var(node.name)
    
    def visit_UnaryExpr(self, node: UnaryExpr) -> Union[int, float, bool]:
        """Evaluate unary expression."""
        operand = node.operand.accept(self)
        if node.op == UnaryExprOp.NEG:
            return -operand
        elif node.op == UnaryExprOp.NOT:
            return not operand
        else:
            raise ValueError(f"Unsupported unary expression operation: {node.op}")

    def visit_BinaryExpr(self, node: BinaryExpr) -> Union[int, float, bool]:
        """Evaluate binary expression."""
        left = node.left.accept(self)
        right = node.right.accept(self)
        op = node.op

        # Implement operations matching IR's as_constant logic
        if op == BinaryExprOp.ADD:
            return left + right
        elif op == BinaryExprOp.SUB:
            return left - right
        elif op == BinaryExprOp.MUL:
            return left * right
        elif op == BinaryExprOp.FLOOR_DIV:
            if not isinstance(right, int):
                raise ValueError("FLOOR_DIV only supports integer operands")
            if right == 0:
                raise ValueError("Division by zero in FLOOR_DIV")
            return left // right
        elif op == BinaryExprOp.DIV:
            if right == 0:
                raise ValueError("Division by zero in DIV")
            return left / right
        elif op == BinaryExprOp.MOD:
            if not isinstance(left, int) or not isinstance(right, int):
                raise ValueError("MOD only supports integer operands")
            if right == 0:
                raise ValueError("Division by zero in MOD")
            return left % right
        elif op == BinaryExprOp.BITWISE_AND:
            if isinstance(left, float) or isinstance(right, float):
                raise ValueError("BITWISE_AND only supports boolean or integer operands")
            return left & right
        elif op == BinaryExprOp.BITWISE_OR:
            if isinstance(left, float) or isinstance(right, float):
                raise ValueError("BITWISE_OR only supports boolean or integer operands")
            return left | right
        elif op == BinaryExprOp.BITWISE_XOR:
            if isinstance(left, float) or isinstance(right, float):
                raise ValueError("BITWISE_XOR only supports boolean or integer operands")
            return left ^ right
        elif op == BinaryExprOp.LOGICAL_AND:
            return left and right
        elif op == BinaryExprOp.LOGICAL_OR:
            return left or right
        elif op == BinaryExprOp.LSHIFT:
            if isinstance(left, float) or isinstance(right, float):
                raise ValueError("LSHIFT only supports integer operands")
            return left << right
        elif op == BinaryExprOp.RSHIFT:
            if isinstance(left, float) or isinstance(right, float):
                raise ValueError("RSHIFT only supports integer operands")
            return left >> right
        else:
            raise ValueError(f"Unsupported binary expression operation: {op}")

    # ----------------------------------------------------------------------
    # Tile and TileStorage visiting (no-op for execution)
    # ----------------------------------------------------------------------

    def visit_TileStorage(self, node: TileStorage):
        """TileStorage nodes don't need execution."""
        pass

    def visit_Tile(self, node: Tile):
        """Tile nodes don't need execution."""
        pass

    # ----------------------------------------------------------------------
    # Helper methods for tile data access
    # ----------------------------------------------------------------------

    def _get_tile_data(self, tile: Tile, memory_space: MemorySpace = MemorySpace.SPM) -> np.ndarray:
        """
        Get NumPy array view for a tile with strided access.

        Args:
            tile: Tile to get data for

        Returns:
            NumPy array view with appropriate shape and strides
        """
        storage = tile.storage
        if storage.space != memory_space:
            raise ValueError(f"Tile storage memory space mismatch: expected {memory_space}, got {storage.space}")
        
        base_array = self.context.get_global_array(storage) if storage.space == MemorySpace.GLOBAL else self.context.get_spm_array(storage)

        # Evaluate shape dimensions to integers
        # TODO Evaluate shape upon execution instead of every access
        shape = []
        for dim_expr in tile.shape.dims:
            dim_val = dim_expr.accept(self)
            if not isinstance(dim_val, int):
                raise TypeError(f"Shape dimension must be integer, got {type(dim_val)}")
            shape.append(dim_val)

        # Evaluate start index
        start_offset = tile.start_index.accept(self)
        if not isinstance(start_offset, int):
            raise TypeError(f"Start index must be integer, got {type(start_offset)}")

        # Convert strides from elements to bytes
        item_size = base_array.itemsize
        strides_bytes = [s * item_size for s in tile.strides]

        # Create strided view with offset using np.ndarray constructor
        offset_bytes = start_offset * item_size
        view = np.ndarray(
            shape=shape,
            dtype=base_array.dtype,
            buffer=base_array.data,
            offset=offset_bytes,
            strides=strides_bytes
        )
        return view

    # ----------------------------------------------------------------------
    # Instruction execution
    # ----------------------------------------------------------------------

    def visit_Unary(self, node: Unary):
        """Execute unary operation: exp, log, pow."""
        x_data = self._get_tile_data(node.x)
        out_data = self._get_tile_data(node.out)
        y_value = node.y.accept(self)

        if node.op == UnaryOp.EXP:
            # out = y ** x
            out_data[:] = np.power(np.full_like(x_data, y_value), x_data)
        elif node.op == UnaryOp.LOG:
            # out = log_y(x) = log(x) / log(y)
            out_data[:] = np.log(x_data, np.full_like(x_data, y_value))
        elif node.op == UnaryOp.POW:
            # out = x ** y
            out_data[:] = np.power(x_data, np.full_like(x_data, y_value))
        else:
            raise InternalError(f"Unsupported unary operation: {node.op}")

    def visit_Binary(self, node: Binary):
        """Execute binary elementwise operation."""
        a_data = self._get_tile_data(node.a)
        b_data = self._get_tile_data(node.b)
        out_data = self._get_tile_data(node.out)

        if node.op == BinaryOp.ADD:
            out_data[:] = a_data + b_data
        elif node.op == BinaryOp.SUB:
            out_data[:] = a_data - b_data
        elif node.op == BinaryOp.MUL:
            out_data[:] = a_data * b_data
        elif node.op == BinaryOp.DIV:
            out_data[:] = a_data / b_data
        elif node.op == BinaryOp.MAX:
            out_data[:] = np.maximum(a_data, b_data)
        elif node.op == BinaryOp.MIN:
            out_data[:] = np.minimum(a_data, b_data)
        elif node.op == BinaryOp.AND:
            out_data[:] = np.logical_and(a_data, b_data)
        elif node.op == BinaryOp.OR:
            out_data[:] = np.logical_or(a_data, b_data)
        else:
            raise ValueError(f"Unsupported binary operation: {node.op}")

    def visit_Compare(self, node: Compare):
        """Execute comparison operation."""
        a_data = self._get_tile_data(node.a)
        b_data = self._get_tile_data(node.b)
        out_data = self._get_tile_data(node.out)

        if node.op == CompareOp.LE:
            out_data[:] = a_data < b_data
        elif node.op == CompareOp.LEQ:
            out_data[:] = a_data <= b_data
        elif node.op == CompareOp.EQ:
            out_data[:] = a_data == b_data
        elif node.op == CompareOp.NEQ:
            out_data[:] = a_data != b_data
        else:
            raise ValueError(f"Unsupported compare operation: {node.op}")

    def visit_MatMul(self, node: MatMul):
        """Execute matrix multiplication."""
        a_data = self._get_tile_data(node.a)
        b_data = self._get_tile_data(node.b)
        out_data = self._get_tile_data(node.out)

        # TODO Shape Check

        # NumPy matmul handles broadcasting
        out_data[:] = np.matmul(a_data, b_data)

    def visit_FMA(self, node: FMA):
        """Execute fused multiply-add: out = a * b + c."""
        a_data = self._get_tile_data(node.a)
        b_data = self._get_tile_data(node.b)
        c_data = self._get_tile_data(node.c)
        out_data = self._get_tile_data(node.out)

        out_data[:] = a_data * b_data + c_data

    def visit_Reduce(self, node: Reduce):
        src_data = self._get_tile_data(node.src)
        out_data = self._get_tile_data(node.out)

        keepdims = False  # Output shape does not include reduced dimensions
        if node.op == 'sum':
            reduced = np.sum(src_data, axis=node.dim, keepdims=keepdims)
        elif node.op == 'max':
            reduced = np.max(src_data, axis=node.dim, keepdims=keepdims)
        elif node.op == 'min':
            reduced = np.min(src_data, axis=node.dim, keepdims=keepdims)
        else:
            raise InternalError(f"Unsupported reduction operation: {node.op}")

        out_data[:] = reduced

    def visit_Where(self, node: Where):
        cond_data = self._get_tile_data(node.cond)
        a_data = self._get_tile_data(node.a)
        b_data = self._get_tile_data(node.b)
        out_data = self._get_tile_data(node.out)

        out_data[:] = np.where(cond_data, a_data, b_data)

    def visit_Fill(self, node: Fill):
        out_data = self._get_tile_data(node.out)
        out_data[:] = node.value

    def visit_Load(self, node: Load):
        src_data = self._get_tile_data(node.src, MemorySpace.GLOBAL)
        dst_data = self._get_tile_data(node.dst)
        dst_data[:] = src_data

    def visit_Store(self, node: Store):
        src_data = self._get_tile_data(node.src)
        dst_data = self._get_tile_data(node.dst, MemorySpace.GLOBAL)
        dst_data[:] = src_data

    def visit_Print(self, node: Print):
        if node.print_only_if_job0 and self.context.job_id != 0:
            return
        tile_data = self._get_tile_data(node.tile)
        print(f"[Job {self.context.job_id}] {node.msg}: {tile_data}")

    def visit_Block(self, node: Block):
        for instr in node.instructions:
            instr.accept(self)

    def visit_ForLoop(self, node: ForLoop):
        start = node.start.accept(self)
        end = node.end.accept(self)
        if not isinstance(start, int) or not isinstance(end, int):
            raise TypeError(f"ForLoop bounds must be integers, got start={start}, end={end}")

        for i in range(start, end):
            self.context.set_loop_var(node.loop_var, i)
            node.body.accept(self)
        self.context.clear_loop_var(node.loop_var)

    def visit_Kernel(self, node: Kernel):
        node.body.accept(self)