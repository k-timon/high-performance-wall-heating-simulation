# GPU-Accelerated Thermal Modeling

A high-performance 2D heat equation solver simulating thermal distribution on architectural floor plans using Jacobi iterataion, developed and profiled on the DTU HPC cluster.

* **Performance:** Achieved a **10.32x speedup** over the CPU baseline by parallelizing stencil computations across CUDA threads.
* **Optimization:** Utilizes Numba's CUDA JIT and device-side "ping-pong" buffering to keep 20,000+ iterations entirely within the GPU's VRAM.
* **Pipeline:** Automates boundary condition parsing from binary data and exports structured thermal analysis directly to CSV.
* **Tech Stack & Usage:** Python, Numba (CUDA), NumPy | `python thermal_solver.py [N_BUILDINGS]`
