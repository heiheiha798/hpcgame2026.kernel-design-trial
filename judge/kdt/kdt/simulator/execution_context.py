"""
ExecutionContext for KDT-DSL simulator.
"""

from typing import Dict
import numpy as np
from kdt.ir import TileStorage, MemorySpace, DataType

class ExecutionContext:
    """
    Execution context for a single job.

    Attributes:
        job_id: Current job ID (0 to num_jobs-1)
        loop_vars: Dictionary mapping loop variable names to current values
        spm_storage: Dictionary mapping SPM TileStorage objects to their NumPy arrays
    """

    def __init__(self, job_id: int, start_lineno: int):
        self.job_id = job_id
        self.start_lineno = start_lineno
        self.loop_vars: Dict[str, int] = {}
        self.global_storage: Dict[TileStorage, np.ndarray] = {}
        self.spm_storage: Dict[TileStorage, np.ndarray] = {}

    def allocate_global_storage(self, storage: TileStorage, array: np.ndarray):
        """
        Assign NumPy array for a global TileStorage.
        """
        if storage.space != MemorySpace.GLOBAL:
            raise ValueError(f"Cannot allocate global storage for non-global tile: {storage}")
        self.global_storage[storage] = array

    def allocate_spm_storage(self, storage: TileStorage) -> np.ndarray:
        """
        Allocate NumPy array for an SPM TileStorage.
        """
        if storage.space != MemorySpace.SPM:
            raise ValueError(f"Cannot allocate SPM storage for non-SPM tile: {storage}")

        if storage.dtype == DataType.FLOAT32:
            dtype = np.float32
        elif storage.dtype == DataType.BOOL:
            dtype = np.bool_
        else:
            raise ValueError(f"Unsupported dtype: {storage.dtype}")

        array = np.zeros(storage.shape, dtype=dtype)    # For safety, we initialize with zeros
        self.spm_storage[storage] = array
        return array

    def get_global_array(self, storage: TileStorage) -> np.ndarray:
        """
        Get NumPy array for global TileStorage.

        Raises KeyError if storage not allocated.
        """
        return self.global_storage[storage]
    
    def get_spm_array(self, storage: TileStorage) -> np.ndarray:
        """
        Get NumPy array for SPM TileStorage.

        Raises KeyError if storage not allocated.
        """
        return self.spm_storage[storage]

    def set_loop_var(self, name: str, value: int):
        """Set a loop variable value."""
        self.loop_vars[name] = value

    def get_loop_var(self, name: str) -> int:
        """Get a loop variable value."""
        return self.loop_vars[name]

    def clear_loop_var(self, name: str):
        """Remove a loop variable from context."""
        if name in self.loop_vars:
            del self.loop_vars[name]