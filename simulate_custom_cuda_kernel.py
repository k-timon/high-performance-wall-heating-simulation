from os.path import join
import sys

import numpy as np
from numba import cuda
from time import time


def load_data(load_dir, bid):
    SIZE = 512
    u = np.zeros((SIZE + 2, SIZE + 2))
    u[1:-1, 1:-1] = np.load(join(load_dir, f"{bid}_domain.npy"))
    interior_mask = np.load(join(load_dir, f"{bid}_interior.npy"))
    return u, interior_mask


@cuda.jit
def jacobi_kernel(u, interior_mask, u_new):
    # Row-wise indexing for efficient caching
    j, i = cuda.grid(2)
    if (0 < i < u.shape[0] - 1 and 
        0 < j < u.shape[1] - 1):
        if interior_mask[i-1, j-1] == 1:
            u_new[i, j] = 0.25 * (u[i, j-1] + u[i, j+1] + u[i-1, j] + u[i+1, j])
        else:
            u_new[i, j] = u[i, j]
    
    else:
        u_new[i, j] = u[i, j]


def jacobi_helper(u, interior_mask, iter):
    t = 32
    tpb = (t, t)
    bpg = ((u.shape[0] + t - 1) // t,
           (u.shape[1] + t - 1) // t)

    # Moving data to GPU
    d_u1 = cuda.to_device(u)
    d_u2 = cuda.device_array_like(d_u1)
    d_interior_mask = cuda.to_device(interior_mask)

    for i in range(iter):
        if i % 2 == 0:
            jacobi_kernel[bpg, tpb](d_u1, d_interior_mask, d_u2)       
        else:
            jacobi_kernel[bpg, tpb](d_u2, d_interior_mask, d_u1)

    u_new = d_u1 if iter % 2 == 0 else d_u2

    return u_new.copy_to_host()


def summary_stats(u, interior_mask):
    u_interior = u[1:-1, 1:-1][interior_mask]
    mean_temp = u_interior.mean()
    std_temp = u_interior.std()
    pct_above_18 = np.sum(u_interior > 18) / u_interior.size * 100
    pct_below_15 = np.sum(u_interior < 15) / u_interior.size * 100
    return {
        'mean_temp': mean_temp,
        'std_temp': std_temp,
        'pct_above_18': pct_above_18,
        'pct_below_15': pct_below_15,
    }


if __name__ == '__main__':
    # Load data
    LOAD_DIR = '/dtu/projects/02613_2025/data/modified_swiss_dwellings/'
    with open(join(LOAD_DIR, 'building_ids.txt'), 'r') as f:
        building_ids = f.read().splitlines()

    if len(sys.argv) < 2:
        N = 1
    else:
        N = int(sys.argv[1])
    building_ids = building_ids[:N]

    # Load floor plans
    all_u0 = np.empty((N, 514, 514))
    all_interior_mask = np.empty((N, 512, 512), dtype='bool')
    for i, bid in enumerate(building_ids):
        u0, interior_mask = load_data(LOAD_DIR, bid)
        all_u0[i] = u0
        all_interior_mask[i] = interior_mask

    # Run jacobi iterations for each floor plan
    MAX_ITER = 20_000
    ABS_TOL = 1e-4
    CUDA_ITER = 20_000

    all_u = np.empty_like(all_u0)

    runtime = time()

    for i, (u0, interior_mask) in enumerate(zip(all_u0, all_interior_mask)):
        u = jacobi_helper(u0, interior_mask, CUDA_ITER)
        all_u[i] = u

    cuda.synchronize()
    runtime = time() - runtime

    print(f"\nCalculation runtime for {N} floors and {CUDA_ITER} iterations: {runtime} [s]\n")

    # Print summary statistics in CSV format
    stat_keys = ['mean_temp', 'std_temp', 'pct_above_18', 'pct_below_15']
    print('building_id, ' + ', '.join(stat_keys))  # CSV header
    for bid, u, interior_mask in zip(building_ids, all_u, all_interior_mask):
        stats = summary_stats(u, interior_mask)
        print(f"{bid},", ", ".join(str(stats[k]) for k in stat_keys))