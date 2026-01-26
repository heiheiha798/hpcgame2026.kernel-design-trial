"""
Compilation error classes for the KDT-DSL frontend compiler.
"""

from typing import Optional


class CompilationError(Exception):
    """Base class for all compilation errors."""
    def __init__(self, message: str, node=None):
        super().__init__(message)
        self.message = message
        self.node = node  # AST node that caused the error
        self.lineno = getattr(node, 'lineno', None) if node else None

    def __str__(self) -> str:
        if self.lineno:
            return f"Line {self.lineno}: {self.message}"
        return self.message


class TypeError(CompilationError):
    """Type error during compilation."""
    pass


class ShapeError(CompilationError):
    """Shape error during compilation."""
    pass


class SemanticError(CompilationError):
    """Semantic error (e.g., alloc_spm in loop)."""
    pass


class SyntaxError(CompilationError):
    """KDT-DSL syntax error."""
    pass


class SymbolError(CompilationError):
    """Undefined symbol or duplicate definition."""
    pass


class ConstantRequiredError(CompilationError):
    """A constant expression was required but not provided."""
    pass


class UnsupportedFeatureError(CompilationError):
    """Unsupported Python feature in KDT-DSL."""
    pass

class InternalError(CompilationError):
    """Internal error in the compiler"""
    pass
