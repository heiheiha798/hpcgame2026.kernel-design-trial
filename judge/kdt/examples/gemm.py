from typing import Dict, List

import kdt
import torch

def calculate_num_jobs_matmul(task_args: dict[str, int]):
    M, N, K = task_args['M'], task_args['N'], task_args['K']
    BLOCK_M, BLOCK_N, BLOCK_K = 256, 256, 64
    assert M % BLOCK_M == 0 and N % BLOCK_N == 0 and K % BLOCK_K == 0, "矩阵维度必须是块大小的整数倍"
    return (M // BLOCK_M) * (N // BLOCK_N)
    
@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul)
def matmul_kernel(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    BLOCK_M = 256
    BLOCK_N = 256
    BLOCK_K = 64

    job_id = kdt.get_job_id()
    block_row = job_id // (N // BLOCK_N)
    block_col = job_id % (N // BLOCK_N)

    row_start = block_row * BLOCK_M
    col_start = block_col * BLOCK_N

    A_tile = kdt.alloc_spm((BLOCK_M, BLOCK_K), dtype='float32')
    B_tile = kdt.alloc_spm((BLOCK_K, BLOCK_N), dtype='float32')
    C_tile = kdt.alloc_spm((BLOCK_M, BLOCK_N), dtype='float32', init_value=0)

    cur_A_global = io_tensors['A'][row_start: row_start+BLOCK_M, :]
    cur_B_global = io_tensors['B'][:, col_start: col_start+BLOCK_N]
    cur_C_global = io_tensors['C'][row_start: row_start+BLOCK_M, col_start: col_start+BLOCK_N]

    for k in range(0, K//BLOCK_K):
        kdt.load(cur_A_global[:, k*BLOCK_K: (k+1)*BLOCK_K], A_tile)
        kdt.load(cur_B_global[k*BLOCK_K: (k+1)*BLOCK_K, :], B_tile)
        kdt.matmul(A_tile, B_tile, C_tile, accumulate=(k!=0))

    kdt.store(C_tile, cur_C_global)

@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul)
def matmul_kernel_pipelined_pingpong(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    BLOCK_M = 256
    BLOCK_N = 256
    BLOCK_K = 64
    NUM_STAGES = 2  # Number of pipeline stages

    job_id = kdt.get_job_id()
    block_row = job_id // (N // BLOCK_N)
    block_col = job_id % (N // BLOCK_N)

    row_start = block_row * BLOCK_M
    col_start = block_col * BLOCK_N

    A_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_M, BLOCK_K), dtype='float32')
    B_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_K, BLOCK_N), dtype='float32')
    C_tile = kdt.alloc_spm((BLOCK_M, BLOCK_N), dtype='float32', init_value=0)
    C_tmp_tile = kdt.alloc_spm((2, BLOCK_M, BLOCK_N), dtype='float32', init_value=0)

    cur_A_global = io_tensors['A'][row_start: row_start+BLOCK_M, :]
    cur_B_global = io_tensors['B'][:, col_start: col_start+BLOCK_N]
    cur_C_global = io_tensors['C'][row_start: row_start+BLOCK_M, col_start: col_start+BLOCK_N]

    # Load the first tile
    cur_A_tile = A_tile[0]
    cur_B_tile = B_tile[0]
    kdt.load(cur_A_global[:, 0*BLOCK_K: 1*BLOCK_K], cur_A_tile)
    kdt.load(cur_B_global[0*BLOCK_K: 1*BLOCK_K, :], cur_B_tile)
    
    for k in range(0, K//BLOCK_K-1):
        # Load the next tile
        nxt_A_tile = A_tile[(k+1) % NUM_STAGES]
        nxt_B_tile = B_tile[(k+1) % NUM_STAGES]
        kdt.load(cur_A_global[:, (k+1)*BLOCK_K: (k+2)*BLOCK_K], nxt_A_tile)
        kdt.load(cur_B_global[(k+1)*BLOCK_K: (k+2)*BLOCK_K, :], nxt_B_tile)
        # Compute on the current tile
        cur_A_tile = A_tile[k % NUM_STAGES]
        cur_B_tile = B_tile[k % NUM_STAGES]
        kdt.matmul(cur_A_tile, cur_B_tile, C_tmp_tile[k%2], accumulate=False)
        kdt.add(C_tile, C_tmp_tile[k%2], C_tile)

    # Compute the last tile
    last_A_tile = A_tile[(K//BLOCK_K-1) % NUM_STAGES]
    last_B_tile = B_tile[(K//BLOCK_K-1) % NUM_STAGES]
    kdt.matmul(last_A_tile, last_B_tile, C_tile, accumulate=True)

    kdt.store(C_tile, cur_C_global)

@kdt.kernel(num_jobs_calculator=calculate_num_jobs_matmul)
def matmul_kernel_pipelined_direct_accumulate(task_args: Dict[str, int], io_tensors: Dict[str, kdt.Tile]):
    M = task_args['M']
    N = task_args['N']
    K = task_args['K']
    BLOCK_M = 256
    BLOCK_N = 256
    BLOCK_K = 64
    NUM_STAGES = 2  # Number of pipeline stages

    job_id = kdt.get_job_id()
    block_row = job_id // (N // BLOCK_N)
    block_col = job_id % (N // BLOCK_N)

    row_start = block_row * BLOCK_M
    col_start = block_col * BLOCK_N

    A_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_M, BLOCK_K), dtype='float32')
    B_tile = kdt.alloc_spm((NUM_STAGES, BLOCK_K, BLOCK_N), dtype='float32')
    C_tile = kdt.alloc_spm((BLOCK_M, BLOCK_N), dtype='float32', init_value=0)

    cur_A_global = io_tensors['A'][row_start: row_start+BLOCK_M, :]
    cur_B_global = io_tensors['B'][:, col_start: col_start+BLOCK_N]
    cur_C_global = io_tensors['C'][row_start: row_start+BLOCK_M, col_start: col_start+BLOCK_N]

    # Load the first tile
    cur_A_tile = A_tile[0]
    cur_B_tile = B_tile[0]
    kdt.load(cur_A_global[:, 0*BLOCK_K: 1*BLOCK_K], cur_A_tile)
    kdt.load(cur_B_global[0*BLOCK_K: 1*BLOCK_K, :], cur_B_tile)
    
    for k in range(0, K//BLOCK_K-1):
        # Load the next tile
        nxt_A_tile = A_tile[(k+1) % NUM_STAGES]
        nxt_B_tile = B_tile[(k+1) % NUM_STAGES]
        kdt.load(cur_A_global[:, (k+1)*BLOCK_K: (k+2)*BLOCK_K], nxt_A_tile)
        kdt.load(cur_B_global[(k+1)*BLOCK_K: (k+2)*BLOCK_K, :], nxt_B_tile)
        # Compute on the current tile
        cur_A_tile = A_tile[k % NUM_STAGES]
        cur_B_tile = B_tile[k % NUM_STAGES]
        kdt.matmul(cur_A_tile, cur_B_tile, C_tile, accumulate=True)

    # Compute the last tile
    last_A_tile = A_tile[(K//BLOCK_K-1) % NUM_STAGES]
    last_B_tile = B_tile[(K//BLOCK_K-1) % NUM_STAGES]
    kdt.matmul(last_A_tile, last_B_tile, C_tile, accumulate=True)

    kdt.store(C_tile, cur_C_global)

def test_matmul():
    M, N, K = 2048, 2048, 1536
    # M, N, K = 256, 256, 128
    A = (torch.randn((M, K), dtype=torch.float32) / 10).clamp(-1, 1)
    B = (torch.randn((K, N), dtype=torch.float32) / 10).clamp(-1, 1)
    C = torch.zeros((M, N), dtype=torch.float32)

    task_args = {'M': M, 'N': N, 'K': K}
    io_tensors = {'A': A, 'B': B, 'C': C}

    impl_list = [
        ("Standard", matmul_kernel),
        ("Pipelined (pingpong)", matmul_kernel_pipelined_pingpong),
        ("Pipelined (accumulate)", matmul_kernel_pipelined_direct_accumulate),
    ]
    for (impl_name, kernel_func) in impl_list:
        print(f"Testing {impl_name} matmul kernel...")
        compiled_kernel = kernel_func.compile(task_args, io_tensors)
        # compiled_kernel.print_ir()
        tpu_spec = kdt.TPUSpec(num_sms=1, load_store_latency=1000)
        num_cycles = kdt.launch_kernel(compiled_kernel, io_tensors, tpu_spec)

        C_ref = torch.matmul(A, B)
        assert kdt.utils.check_is_allclose("matmul_output", C, C_ref, abs_tol=1e-5, rel_tol=1e-3)
        print("Matrix multiplication test passed!")

        ops_per_cycle = M*N*K / num_cycles
        print(f"Matrix multiplication performance: {num_cycles} cycles, {ops_per_cycle:.2f} ops/cycle ({ops_per_cycle/(tpu_spec.mxm_trpt*tpu_spec.num_sms)*100.0:3.2f}% of peak)")

if __name__ == '__main__':
    torch.random.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    test_matmul()
