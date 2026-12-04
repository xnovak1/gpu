# GPU Account Balances

A CUDA solution to a semestral assignment for the **PV197 – GPU Programming** course. The goal is to accelerate a simple but memory-bound problem on NVIDIA GPUs.

## The problem

A bank tracks `clients` accounts over `periods` time steps. The input is a row-major matrix `changes[periods][clients]`, where `changes[j][i]` is the deposit (or withdrawal) of client `i` in period `j`. Two outputs are required:

| Output    | Shape                | Meaning                                                   |
|-----------|----------------------|-----------------------------------------------------------|
| `account` | `periods × clients`  | Running balance of each client: a prefix sum down each column |
| `sum`     | `periods`            | Total balance of all clients in each period: a sum across each row |

The reference implementation is in [`kernel_CPU.C`](kernel_CPU.C):

```c
account[j][i] = account[j-1][i] + changes[j][i];   // scan over periods
sum[j]        = Σ_i account[j][i];                 // reduction over clients
```

## Approach

The entry point is `solveGPU()` in [`kernel.cu`](kernel.cu). It picks a strategy based on the input size.

### General case: tiled scan and reduction
1. **`calc_account`** works on 32×32 tiles in shared memory. It runs a Hillis–Steele inclusive scan along the period axis inside each tile, and adds the last balance of the previous tile row (`tile_y`) as a carry. The host launches it once per tile row, so the carry is always available.
2. **`calc_sum`** launches one block per period. Each thread accumulates a strided slice of the row, then a shared-memory tree reduction produces `sum[period]`.

### Special-cased sizes
Two fixed sizes get dedicated kernels. This is tuning for known benchmark sizes, so these kernels are only used for exactly these dimensions:

- **`8192 × 8192` → `calc_8192`**: each thread owns one client and walks down the periods. Tiles of `changes` are staged through shared memory (padded to `TILE_SIZE_X + 1` to avoid bank conflicts) and the running balance stays in a register. Row sums are accumulated with `atomicAdd`, so the scan and the reduction run in a single kernel.
- **`512 × 512` → `calc_512`**: each thread walks one client's column straight from global memory and adds to `sum[j]` with `atomicAdd`. At this size the problem is small enough that a simple one-thread-per-client loop beats the tiled approach.

## Repository layout

| File             | Purpose                                                              |
|------------------|----------------------------------------------------------------------|
| `kernel.cu`      | GPU kernels and the `solveGPU()` dispatcher (the actual solution)    |
| `kernel_CPU.C`   | Reference CPU implementation, `solveCPU()`                           |
| `framework.cu`   | Test harness: generates random input, times CPU and GPU, verifies the results |
| `specs.txt`      | Properties of the two target GPUs (see below)                        |

## Building and running

Requires the CUDA Toolkit (`nvcc`) and an NVIDIA GPU.

```sh
nvcc -o framework framework.cu
./framework        # uses device 0
./framework 1      # uses device 1
```

The harness currently tests `512 × 512` (the `CLIENTS` / `PERIODS` constants in `test_performance()`). Change them to try other sizes. It prints:

- the CPU and GPU throughput in megavalues/s (the GPU figure averages 100 runs), and
- an error message if the GPU `account` or `sum` output differs from the CPU reference. No error means the result is correct.

For debugging, uncomment the `print_matrices(...)` calls at the end of `test_performance()`.

### Input size requirements
The general kernel path assumes `clients` is a multiple of 32 and `periods` is a multiple of 32. The `8192` path assumes both are exactly 8192.

## Target hardware

The kernels were tuned for two GPUs from the course cluster, described in [`specs.txt`](specs.txt):

| GPU        | SMs | CUDA cores | Memory |
|------------|-----|------------|--------|
| Airacuda   | 15  | 1920       | 8 GB   |
| Barracuda  | 34  | 4352       | 11 GB  |

Both have 48 KiB of shared memory per block and a warp size of 32.
