# GPU-Accelerated Thermal Modeling via Jacobi Iteration

This repository contains a high-performance implementation of a 2D heat equation solver using the Jacobi iterative method. The program simulates thermal distribution across architectural floor plans from the "Modified Swiss Dwellings" dataset.

The project was developed and profiled on the Technical University of Denmark High-Performance Computing clusters to demonstrate the efficacy of hardware acceleration in spatial data engineering tasks.

## Technical Overview

The application utilizes Numba’s CUDA JIT compiler to offload computationally intensive stencil operations to the GPU. By parallelizing the Laplace operator across thousands of CUDA threads, the solver can process high-resolution grids (512x512) over 20,000 iterations in a fraction of the time required by standard CPU-bound approaches. The only bottleneck remaining is the kernel call overhead.

### Key Features
* **Parallel Stencil Computation:** Custom CUDA kernels handle the 4-point average calculation for each grid cell simultaneously.
* **Optimized Memory Management:** Employs device-side "ping-pong" buffering to alternate between memory arrays, minimizing the overhead of host-to-device data transfers during the iterative process.
* **Automated Data Pipeline:** Loads boundary conditions and interior masks from binary files and outputs structured summary statistics (mean temperature, standard deviation, and threshold analysis) in CSV format.

## Performance Results

The parallelized implementation achieved a **10.32x speedup** compared to the non-parallelized baseline implementation. This performance gain was realized through:
1. **Thread Parallelization:** Mapping individual grid coordinates to GPU threads to eliminate serial processing bottlenecks.
2. **On-Device Iteration:** Keeping the entire 20,000-iteration loop within the GPU VRAM to prevent PCI-Express bus saturation.
3. **Synchronization:** Utilizing `cuda.synchronize()` to ensure accurate runtime profiling and data integrity before host-side aggregation.

## Environment and Dependencies
* **Hardware:** NVIDIA GPU (CUDA-enabled)
* **Infrastructure:** DTU HPC Cluster
* **Libraries:** `numba`, `numpy`, `cuda-python`

## Usage

To execute the simulation for a specified number of buildings:

```bash
python thermal_solver.py [N_BUILDINGS]