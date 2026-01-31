"""
KDT-DSL Intermediate Representation (IR) module.
"""

from kdt.ir.ir import (
    # Enums
    DataType,
    MemorySpace,
    ConstantExprDataType,
    UnaryExprOp,
    BinaryExprOp,
    CompareExprOp,
    UnaryOp,
    BinaryOp,
    CompareOp,
    # Expressions
    Expr,
    ConstantExpr,
    GetJobIdExpr,
    LoopVarExpr,
    UnaryExpr,
    BinaryExpr,
    CompareExpr,
    # Shape and tile references
    Shape,
    TileStorage,
    Tile,
    IRLoc,
    # IR nodes
    IRNode,
    Instruction,
    # Computation instructions
    Unary,
    Binary,
    Compare,
    MatMul,
    FMA,
    Reduce,
    Where,
    Fill,
    # Data movement
    Load,
    Store,
    # Debug
    Print,
    # Program structure
    Block,
    ForLoop,
    Kernel,
)

__all__ = [
    'DataType',
    'MemorySpace',
    'ConstantExprDataType',
    'UnaryExprOp',
    'BinaryExprOp',
    'CompareExprOp',
    'UnaryOp',
    'BinaryOp',
    'CompareOp',
    'Expr',
    'ConstantExpr',
    'GetJobIdExpr',
    'LoopVarExpr',
    'UnaryExpr',
    'BinaryExpr',
    'CompareExpr',
    'Shape',
    'TileStorage',
    'Tile',
    'IRLoc',
    'IRNode',
    'Instruction',
    'Unary',
    'Binary',
    'Compare',
    'MatMul',
    'FMA',
    'Reduce',
    'Where',
    'Fill',
    'Load',
    'Store',
    'Print',
    'Block',
    'ForLoop',
    'Kernel',
]