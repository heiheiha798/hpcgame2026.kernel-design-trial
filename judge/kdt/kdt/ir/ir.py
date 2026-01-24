import abc
from enum import Enum
from typing import List, Tuple, Union, Optional, Dict
import copy

from kdt.ir.errors import IRException
from kdt.ir.ir_visitor import IRVisitor

class DataType(Enum):
    """Supported data types in KDT-DSL."""
    FLOAT32 = "float32"
    BOOL = "bool"

class MemorySpace(Enum):
    """Memory space where a tile resides."""
    GLOBAL = "global"  # Global memory (DRAM)
    SPM = "spm"        # Scratchpad memory in SM

class BinaryExprOp(Enum):
    """Binary expression operations."""
    ADD = "+"
    SUB = "-"
    MUL = "*"
    DIV = "//"
    MOD = "%"

class UnaryOp(Enum):
    """Unary operations."""
    EXP = "exp"
    LOG = "log"
    POW = "pow"

class BinaryOp(Enum):
    """Binary operations."""
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    MAX = "max"
    MIN = "min"
    AND = "and"
    OR = "or"

class CompareOp(Enum):
    """Comparison operations."""
    LE = "le"
    LEQ = "leq"
    EQ = "eq"
    NEQ = "neq"


# ----------------------------------------------------------------------
# Base IR Node
# ----------------------------------------------------------------------

class IRNode(abc.ABC):
    """
    The base class for all Intermediate Representation (IR) nodes.
    """

    @abc.abstractmethod
    def accept(self, visitor: 'IRVisitor'):
        """
        Accept a visitor for traversing the IR tree.

        Args:
            visitor: The visitor instance to accept.

        Returns:
            The result of the visitor's visit method.
        """

# ----------------------------------------------------------------------
# Expressions (for scalar value calculation)
# ----------------------------------------------------------------------

class Expr(IRNode):
    """Base class for scalar expressions."""
    @abc.abstractmethod
    def as_constant(self) -> Optional[int]:
        """
        Try to evaluate the expression as a constant integer.
        If not possible, return None.
        """
        raise NotImplementedError("as_constant not implemented for this Expr.")

    def is_constant(self) -> bool:
        return self.as_constant() is not None

    @abc.abstractmethod
    def accept(self, visitor: 'IRVisitor'):
        """
        Accept a visitor for traversing the IR tree.

        Args:
            visitor: The visitor instance to accept.

        Returns:
            The result of the visitor's visit method.
        """


class ConstantExpr(Expr):
    """Constant scalar value."""
    def __init__(self, value: int):
        self.value = value

    def __repr__(self):
        return f"Constant({self.value})"
    
    def as_constant(self) -> int:
        return self.value

    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_ConstantExpr(self)


class GetJobIdExpr(Expr):
    """Expression representing the current job ID."""
    def __repr__(self):
        return "GetJobIdExpr()"

    def as_constant(self) -> None:
        return None

    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_GetJobIdExpr(self)


class BinaryExpr(Expr):
    """Binary operation on two expressions."""
    def __init__(self, op: BinaryExprOp, left: Expr, right: Expr):
        if op not in BinaryExprOp:
            raise IRException(f"Unsupported operation: {op}")
        self.op = op
        self.left = left
        self.right = right

    def __repr__(self):
        return f"BinaryExpr({self.left}, {self.op}, {self.right})"
    
    def as_constant(self) -> Optional[int]:
        left_val = self.left.as_constant()
        right_val = self.right.as_constant()
        if left_val is None or right_val is None:
            return None
        if self.op == BinaryExprOp.ADD:
            return left_val + right_val
        elif self.op == BinaryExprOp.SUB:
            return left_val - right_val
        elif self.op == BinaryExprOp.MUL:
            return left_val * right_val
        elif self.op == BinaryExprOp.DIV:
            return left_val // right_val
        elif self.op == BinaryExprOp.MOD:
            return left_val % right_val
        else:
            raise IRException(f"Unsupported operation: {self.op}")

    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_BinaryExpr(self)

# ----------------------------------------------------------------------
# Shape
# ----------------------------------------------------------------------

class Shape:
    """Shape of a tile as a tuple of integers."""
    def __init__(self, dims: Union[Tuple[Expr, ...], List[Expr]]):
        if isinstance(dims, Tuple):
            dims = list(dims)
        self.dims = dims

    def __repr__(self):
        return f"Shape{self.dims}"

    def __eq__(self, other):
        return isinstance(other, Shape) and self.dims == other.dims

    def __hash__(self):
        return hash(self.dims)

    def __getitem__(self, index: int) -> Expr:
        return self.dims[index]
    
    def __setitem__(self, index: int, value: Expr):
        self.dims[index] = value

    @property
    def size(self) -> Expr:
        """Total number of elements."""
        product = ConstantExpr(1)
        for d in self.dims:
            product = BinaryExpr(BinaryExprOp.MUL, product, d)
        return product

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.dims)

# ----------------------------------------------------------------------
# Tile references
# ----------------------------------------------------------------------

class TileStorage(IRNode):
    """
    The backend storage of a tile.
    Its shape must be static
    """
    def __init__(self, shape: List[int], dtype: DataType, space: MemorySpace, name: Optional[str] = None):
        shape_exprs = [ConstantExpr(dim) for dim in shape]
        self.shape = Shape(shape_exprs) # type: ignore
        self.dtype = dtype
        self.space = space
        self.name = name  # Optional identifier

    def get_view(self) -> 'TileView':
        """
        Get a full view of this tile storage.
        """
        return TileView(self, self.shape)
    
    def __repr__(self):
        return f"TileStorage(name={self.name}, shape={self.shape}, dtype={self.dtype}, space={self.space})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_TileStorage(self)

class TileView:
    """
    A view into a tile storage, possibly with slicing or broadcasting

    Each TileView has a backend TileStorage (which is the actual data located on DRAM/SPM), possibly with non-trival start indices and strides to represent a sub-tile, broadcasting, etc.
    """
    def __init__(self,
                 storage: TileStorage,
                 shape: Shape,
                 start_indices: Optional[List[Expr]] = None,
                 strides: Optional[List[int]] = None):
        if start_indices is None:
            start_indices = [ConstantExpr(0) for _ in range(shape.ndim)]
        if strides is None:
            # Construct default strides (contiguous layout), but only possible when all shape dims are Constant.
            static_shape = []
            for i in range(shape.ndim):
                cur_dim = shape[i].as_constant()
                if cur_dim is None:
                    raise IRException("Strides must be provided if shape dimensions are not all Constant.")
                static_shape.append(cur_dim)
            temp_strides: List[int] = []
            cur_stride = 1
            for i in range(shape.ndim-1, -1, -1):
                temp_strides.append(cur_stride)
                cur_stride *= static_shape[i]
            strides = list(reversed(temp_strides))
        self.storage = storage
        self.shape = shape
        self.start_indices = start_indices
        self.strides = strides

    def get_slice(self, axis: int, start: Expr, end: Expr):
        """
        Get a sliced view along the given axis from start to end.
        """
        new_shape = copy.deepcopy(self.shape)
        new_shape[axis] = BinaryExpr(BinaryExprOp.SUB, end, start)
        new_start_indices = copy.deepcopy(self.start_indices)
        new_start_indices[axis] = BinaryExpr(BinaryExprOp.ADD, self.start_indices[axis], start)
        return TileView(self.storage, new_shape, new_start_indices, self.strides)
    
    def get_transposed(self, axis0: int, axis1: int):
        """
        Get a transposed view by swapping axis0 and axis1.
        """
        new_shape = copy.deepcopy(self.shape)
        new_shape.dims[axis0], new_shape.dims[axis1] = new_shape.dims[axis1], new_shape.dims[axis0]
        new_start_indices = copy.deepcopy(self.start_indices)
        new_start_indices[axis0], new_start_indices[axis1] = new_start_indices[axis1], new_start_indices[axis0]
        new_strides = copy.deepcopy(self.strides)
        new_strides[axis0], new_strides[axis1] = new_strides[axis1], new_strides[axis0]
        return TileView(self.storage, new_shape, new_start_indices, new_strides)
    
    def get_broadcasted(self, dim: int, new_size: Expr):
        """
        Get a broadcasted view to the new shape.
        """
        if self.shape[dim].as_constant() is not None and self.shape[dim].as_constant() != 1:
            raise IRException("Cannot broadcast dimension with size greater than 1.")
        # NOTE. If the broadcasted dimension size is not 1 and not constant, we cannot check it here. The behavior is undefined, as documented in `statement.md`
        new_shape = copy.deepcopy(self.shape)
        new_shape[dim] = new_size
        new_strides = copy.deepcopy(self.strides)
        new_strides[dim] = 0  # Broadcasting dimension has stride 0
        return TileView(self.storage, new_shape, self.start_indices, new_strides)

    def __repr__(self):
        return f"TileView(storage={self.storage.name}, shape={self.shape})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_TileView(self)
    
# ----------------------------------------------------------------------
# Instructions
# ----------------------------------------------------------------------

class Instruction(IRNode):
    """
    Base class for all KDT-DSL instructions.
    """

class Unary(Instruction):
    """Base for unary elementwise operations."""
    def __init__(self, op: UnaryOp, src: TileView, out: TileView, **params):
        self.op = op
        self.src = src
        self.out = out
        self.params = params

    def __repr__(self):
        params_str = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.op}(src={self.src}, out={self.out}{', ' + params_str if params_str else ''})"

    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Unary(self)

class Binary(Instruction):
    """Base for binary elementwise operations."""
    def __init__(self, op: BinaryOp, src1: TileView, src2: TileView, out: TileView):
        self.op = op
        self.src1 = src1
        self.src2 = src2
        self.out = out

    def __repr__(self):
        return f"{self.op}(src1={self.src1}, src2={self.src2}, out={self.out})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Binary(self)

class Compare(Instruction):
    """Base for comparison operations."""
    def __init__(self, op: BinaryOp, src1: TileView, src2: TileView, out: TileView):
        self.op = op
        self.src1 = src1
        self.src2 = src2
        self.out = out

    def __repr__(self):
        return f"{self.op}(src1={self.src1}, src2={self.src2}, out={self.out})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Compare(self)

class MatMul(Instruction):
    """
    kdt.matmul(a, b, out)
    Matrix multiplication.
    """
    def __init__(self, a: TileView, b: TileView, out: TileView):
        self.a = a
        self.b = b
        self.out = out

    def __repr__(self):
        return f"MatMul(a={self.a}, b={self.b}, out={self.out})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_MatMul(self)

class FMA(Instruction):
    """
    kdt.fma(a, b, c, out)
    Fused multiply-add: out = a * b + c
    """
    def __init__(self, a: TileView, b: TileView, c: TileView, out: TileView):
        self.a = a
        self.b = b
        self.c = c
        self.out = out

    def __repr__(self):
        return f"FMA(a={self.a}, b={self.b}, c={self.c}, out={self.out})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_FMA(self)

class Reduce(Instruction):
    """
    kdt.reduce(x, axis, op, out)
    Reduces tile x along given axis with operation op.
    """
    def __init__(self, src: TileView, axis: Union[int, Tuple[int, ...]], op: str, out: TileView):
        self.src = src
        self.axis = axis if isinstance(axis, tuple) else (axis,)
        self.op = op  # 'sum', 'max', 'min'
        self.out = out

    def __repr__(self):
        return f"Reduce(src={self.src}, axis={self.axis}, op={self.op}, out={self.out})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Reduce(self)

# ----------------------------------------------------------------------
# Selection instructions
# ----------------------------------------------------------------------

class Where(Instruction):
    """
    kdt.where(cond, x, y, out)
    Selects elements from x or y based on condition cond.
    """
    def __init__(self, cond: TileView, x: TileView, y: TileView, out: TileView):
        self.cond = cond
        self.x = x
        self.y = y
        self.out = out

    def __repr__(self):
        return f"Where(cond={self.cond}, x={self.x}, y={self.y}, out={self.out})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Where(self)


class Fill(Instruction):
    """
    kdt.fill(x, value)
    Fills tile x with scalar value.
    """
    def __init__(self, out: TileView, value: Union[float, bool]):
        self.out = out
        self.value = value

    def __repr__(self):
        return f"Fill(out={self.out}, value={self.value})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Fill(self)


# ----------------------------------------------------------------------
# Data movement instructions
# ----------------------------------------------------------------------

class Load(Instruction):
    """
    kdt.load(src, dst)
    Loads from global memory to SPM.
    """
    def __init__(self, src: TileView, dst: TileView):
        # src should be in global memory, dst in SPM
        self.src = src
        self.dst = dst

    def __repr__(self):
        return f"Load(src={self.src}, dst={self.dst})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Load(self)


class Store(Instruction):
    """
    kdt.store(src, dst)
    Stores from SPM to global memory.
    """
    def __init__(self, src: TileView, dst: TileView):
        # src should be in SPM, dst in global memory
        self.src = src
        self.dst = dst

    def __repr__(self):
        return f"Store(src={self.src}, dst={self.dst})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Store(self)

# ----------------------------------------------------------------------
# Debug instructions
# ----------------------------------------------------------------------

class Print(Instruction):
    """
    kdt.print(...)
    Debug print instruction.
    """
    def __init__(self, tile: TileView, message: str = ""):
        self.tile = tile
        self.message = message

    def __repr__(self):
        return f"Print(tile={self.tile}, message={self.message})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Print(self)


# ----------------------------------------------------------------------
# Program structure
# ----------------------------------------------------------------------

class Block(IRNode):
    """
    Represents a basic block in the IR.
    """
    def __init__(self, instructions: List[Instruction]):
        self.instructions = instructions

    def __repr__(self):
        return f"Block({len(self.instructions)} instructions)"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Block(self)


class ForLoop(IRNode):
    """
    Represents a for-loop in the IR.
    """
    def __init__(self, loop_var: str, start: Expr, end: Expr, body: Block):
        self.loop_var = loop_var
        self.start = start
        self.end = end
        self.body = body

    def __repr__(self):
        return f"ForLoop(var={self.loop_var}, start={self.start}, end={self.end}, body={self.body})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_ForLoop(self)


class Kernel(IRNode):
    """
    Represents a KDT-DSL kernel function.
    """
    def __init__(self,
                 name: str,
                 global_tile_defs: Dict[str, TileStorage],
                 spm_tile_defs: Dict[str, TileStorage],
                 body: Block,
                 num_jobs: int):
        self.name = name
        self.global_tile_defs = global_tile_defs
        self.spm_tile_defs = spm_tile_defs
        self.body = body
        self.num_jobs = num_jobs

    def __repr__(self):
        return f"Kernel(name={self.name})"
    
    def accept(self, visitor: 'IRVisitor'):
        return visitor.visit_Kernel(self)
