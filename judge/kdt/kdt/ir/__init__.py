"""
KDT-DSL Intermediate Representation (IR) module.
"""

from kdt.ir.ir import (
    # Enums
    DataType,
    MemorySpace,
    # Expressions
    Expr,
    ConstantExpr,
    GetJobIdExpr,
    BinaryExpr,
    # Shape and tile references
    Shape,
    TileStorage,
    TileView,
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
    'Expr',
    'ConstantExpr',
    'GetJobIdExpr',
    'BinaryExpr',
    'Shape',
    'TileStorage',
    'TileView',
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