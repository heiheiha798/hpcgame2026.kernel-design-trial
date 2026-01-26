import abc
from kdt.ir import *

class IRVisitor(abc.ABC):
    """
    Base class for visitors that traverse the KDT-DSL IR tree.

    Subclasses should implement visit methods for each concrete IR node type.
    """

    # Expressions
    def visit_ConstantExpr(self, node: ConstantExpr):
        pass

    def visit_GetJobIdExpr(self, node: GetJobIdExpr):
        pass

    def visit_UnaryExpr(self, node: UnaryExpr):
        pass

    def visit_BinaryExpr(self, node: BinaryExpr):
        pass

    # Tiles
    def visit_TileStorage(self, node: TileStorage):
        pass

    def visit_Tile(self, node: Tile):
        pass
    
    # Instructions
    def visit_Unary(self, node: Unary):
        pass

    def visit_Binary(self, node: Binary):
        pass

    def visit_Compare(self, node: Compare):
        pass

    def visit_MatMul(self, node: MatMul):
        pass

    def visit_FMA(self, node: FMA):
        pass

    def visit_Reduce(self, node: Reduce):
        pass

    def visit_Where(self, node: Where):
        pass

    def visit_Fill(self, node: Fill):
        pass

    def visit_Load(self, node: Load):
        pass

    def visit_Store(self, node: Store):
        pass

    def visit_Print(self, node: Print):
        pass

    # Program structure
    def visit_Block(self, node: Block):
        pass

    def visit_ForLoop(self, node: ForLoop):
        pass

    def visit_Kernel(self, node: Kernel):
        pass


class AutoRecursiveIRVisitor(IRVisitor):
    """
    An IR visitor that automatically recurses into child nodes.

    Subclasses can override specific visit methods to add custom behavior.
    """

    # Expressions
    def visit_ConstantExpr(self, node: ConstantExpr):
        pass

    def visit_GetJobIdExpr(self, node: GetJobIdExpr):
        pass

    def visit_UnaryExpr(self, node: UnaryExpr):
        node.operand.accept(self)
        
    def visit_BinaryExpr(self, node: BinaryExpr):
        node.left.accept(self)
        node.right.accept(self)

    # Tiles
    def visit_TileStorage(self, node: TileStorage):
        pass

    def visit_Tile(self, node: Tile):
        node.storage.accept(self)

    # Instructions
    def visit_Unary(self, node: Unary):
        node.x.accept(self)
        node.out.accept(self)

    def visit_Binary(self, node: Binary):
        node.a.accept(self)
        node.b.accept(self)
        node.out.accept(self)

    def visit_Compare(self, node: Compare):
        node.a.accept(self)
        node.b.accept(self)
        node.out.accept(self)

    def visit_MatMul(self, node: MatMul):
        node.a.accept(self)
        node.b.accept(self)
        node.out.accept(self)

    def visit_FMA(self, node: FMA):
        node.a.accept(self)
        node.b.accept(self)
        node.c.accept(self)
        node.out.accept(self)

    def visit_Reduce(self, node: Reduce):
        node.src.accept(self)
        node.out.accept(self)

    def visit_Where(self, node: Where):
        node.cond.accept(self)
        node.a.accept(self)
        node.b.accept(self)
        node.out.accept(self)

    def visit_Fill(self, node: Fill):
        node.out.accept(self)

    def visit_Load(self, node: Load):
        node.src.accept(self)
        node.dst.accept(self)

    def visit_Store(self, node: Store):
        node.src.accept(self)
        node.dst.accept(self)

    def visit_Print(self, node: Print):
        node.tile.accept(self)

    # Program structure
    def visit_Block(self, node: Block):
        for instr in node.instructions:
            instr.accept(self)

    def visit_ForLoop(self, node: ForLoop):
        node.body.accept(self)

    def visit_Kernel(self, node: Kernel):
        node.body.accept(self)
        