from typing import Dict

import kdt
import torch

def calculate_num_jobs(task_args: dict[str, int]) -> int:
    return 1

@kdt.kernel(num_jobs_calculator=calculate_num_jobs)
def vector_add_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    BLOCK_SIZE = 4096
    vec_size = task_args['N']

    a_tiles = kdt.alloc_spm((2, BLOCK_SIZE, ), dtype='float32')
    b_tiles = kdt.alloc_spm((2, BLOCK_SIZE, ), dtype='float32')
    c_tiles = kdt.alloc_spm((2, BLOCK_SIZE, ), dtype='float32')

    kdt.load(io_tensors['a'][0: BLOCK_SIZE], a_tiles[0])
    kdt.load(io_tensors['b'][0: BLOCK_SIZE], b_tiles[0])
    for i in range(0, vec_size // BLOCK_SIZE):
        if i != vec_size // BLOCK_SIZE - 1:
            kdt.load(io_tensors['a'][(i+1)*BLOCK_SIZE: (i+2)*BLOCK_SIZE], a_tiles[(i+1)%2])
            kdt.load(io_tensors['b'][(i+1)*BLOCK_SIZE: (i+2)*BLOCK_SIZE], b_tiles[(i+1)%2])
        kdt.add(a_tiles[i%2], b_tiles[i%2], c_tiles[i%2])
        kdt.store(c_tiles[i%2], io_tensors['c'][i*BLOCK_SIZE: (i+1)*BLOCK_SIZE])

def get_kernel(task_id: int):
    assert task_id == 1
    return vector_add_kernel
