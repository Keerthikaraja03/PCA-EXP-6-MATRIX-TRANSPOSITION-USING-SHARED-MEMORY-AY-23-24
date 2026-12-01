# EX. NO: 6 | MATRIX TRANSPOSITION USING SHARED MEMORY

**Name:** Varshini K M

**Register No:** 212225240179

**Date:** 01-12-2026

## AIM
To implement matrix transposition on the GPU using shared memory, and to compare it with a global-memory-only version using different shared memory access patterns (including padding to avoid bank conflicts).

## EQUIPMENT REQUIRED
- PC with NVIDIA GPU and CUDA toolkit (nvcc), or Google Colab (GPU runtime) with the NVCC compiler

## PROCEDURE
1. Select the GPU device and read its properties.
2. Set the array size from the block dimensions (BDIMX, BDIMY) and use a single-block grid for the access-pattern kernels.
3. Allocate device memory (`d_C`) and a matching host array (`gpuRef`).
4. Launch the shared memory access-pattern kernels (`setRowReadRow`, `setRowReadCol`, `setRowReadColPad`) and copy each result back to the host.
5. Allocate the 1024 x 1024 matrices and launch three transpose kernels: naive (global memory), shared memory tile, and shared memory tile with padding.
6. Time each kernel with CUDA events, copy the results to the host, and verify them against a CPU transpose.
7. Free the device and host memory, then reset the device.

## PROGRAM

Save as `transpose_shared.cu`:

```
%%writefile transpose_shared.cu
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define BDIMX 32
#define BDIMY 32
#define N     1024
#define TILE  32
#define REPS  100

#define CHECK(call)                                                        \
{                                                                          \
    cudaError_t err = (call);                                              \
    if (err != cudaSuccess) {                                              \
        printf("Error: %s:%d, %s\n", __FILE__, __LINE__,                   \
               cudaGetErrorString(err));                                   \
        exit(1);                                                           \
    }                                                                      \
}

/* ---------- Part 1: shared memory access patterns ---------- */

__global__ void setRowReadRow(int *out)
{
    __shared__ int tile[BDIMY][BDIMX];
    unsigned int idx = threadIdx.y * blockDim.x + threadIdx.x;
    tile[threadIdx.y][threadIdx.x] = idx;
    __syncthreads();
    out[idx] = tile[threadIdx.y][threadIdx.x];
}

__global__ void setRowReadCol(int *out)
{
    __shared__ int tile[BDIMY][BDIMX];
    unsigned int idx = threadIdx.y * blockDim.x + threadIdx.x;
    tile[threadIdx.y][threadIdx.x] = idx;
    __syncthreads();
    out[idx] = tile[threadIdx.x][threadIdx.y];
}

__global__ void setRowReadColPad(int *out)
{
    __shared__ int tile[BDIMY][BDIMX + 1];
    unsigned int idx = threadIdx.y * blockDim.x + threadIdx.x;
    tile[threadIdx.y][threadIdx.x] = idx;
    __syncthreads();
    out[idx] = tile[threadIdx.x][threadIdx.y];
}

/* ---------- Part 2: matrix transpose kernels ---------- */

__global__ void transposeNaive(const float *in, float *out)
{
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    out[x * N + y] = in[y * N + x];
}

__global__ void transposeShared(const float *in, float *out)
{
    __shared__ float tile[TILE][TILE];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    out[y * N + x] = tile[threadIdx.x][threadIdx.y];
}

__global__ void transposeSharedPad(const float *in, float *out)
{
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    __syncthreads();

    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    out[y * N + x] = tile[threadIdx.x][threadIdx.y];
}

/* ---------- helpers ---------- */

bool verify(const float *h_in, const float *h_out)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            if (h_out[j * N + i] != h_in[i * N + j]) return false;
    return true;
}

typedef void (*TransposeFn)(const float *, float *);

float runTranspose(const char *name, TransposeFn k, const float *d_in,
                   float *d_out, float *h_out, const float *h_in,
                   dim3 grid, dim3 block)
{
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    k<<<grid, block>>>(d_in, d_out);
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(start));
    for (int r = 0; r < REPS; r++) k<<<grid, block>>>(d_in, d_out);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= REPS;

    CHECK(cudaMemcpy(h_out, d_out, N * N * sizeof(float),
                     cudaMemcpyDeviceToHost));
    printf("%-22s : %8.4f ms   %s\n", name, ms,
           verify(h_in, h_out) ? "PASSED" : "FAILED");

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return ms;
}

int main()
{
    int dev = 0;
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("Device %d: %s\n", dev, prop.name);
    CHECK(cudaSetDevice(dev));

    int nElem = BDIMX * BDIMY;
    size_t nBytes = nElem * sizeof(int);
    int *d_C;
    int *gpuRef = (int *)malloc(nBytes);
    CHECK(cudaMalloc((void **)&d_C, nBytes));

    dim3 block1(BDIMX, BDIMY);
    dim3 grid1(1, 1);

    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s));
    CHECK(cudaEventCreate(&e));
    float ms;

    printf("\n--- Shared memory access patterns (1 block, %dx%d) ---\n",
           BDIMX, BDIMY);

    CHECK(cudaEventRecord(s));
    setRowReadRow<<<grid1, block1>>>(d_C);
    CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
    CHECK(cudaEventElapsedTime(&ms, s, e));
    CHECK(cudaMemcpy(gpuRef, d_C, nBytes, cudaMemcpyDeviceToHost));
    printf("setRowReadRow    : %8.5f ms\n", ms);

    CHECK(cudaEventRecord(s));
    setRowReadCol<<<grid1, block1>>>(d_C);
    CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
    CHECK(cudaEventElapsedTime(&ms, s, e));
    CHECK(cudaMemcpy(gpuRef, d_C, nBytes, cudaMemcpyDeviceToHost));
    printf("setRowReadCol    : %8.5f ms\n", ms);

    CHECK(cudaEventRecord(s));
    setRowReadColPad<<<grid1, block1>>>(d_C);
    CHECK(cudaEventRecord(e)); CHECK(cudaEventSynchronize(e));
    CHECK(cudaEventElapsedTime(&ms, s, e));
    CHECK(cudaMemcpy(gpuRef, d_C, nBytes, cudaMemcpyDeviceToHost));
    printf("setRowReadColPad : %8.5f ms\n", ms);

    CHECK(cudaFree(d_C));
    free(gpuRef);

    printf("\n--- Matrix transpose %d x %d ---\n", N, N);
    size_t mBytes = (size_t)N * N * sizeof(float);
    float *h_in  = (float *)malloc(mBytes);
    float *h_out = (float *)malloc(mBytes);
    for (int i = 0; i < N * N; i++) h_in[i] = (float)i;

    float *d_in, *d_out;
    CHECK(cudaMalloc((void **)&d_in,  mBytes));
    CHECK(cudaMalloc((void **)&d_out, mBytes));
    CHECK(cudaMemcpy(d_in, h_in, mBytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid(N / TILE, N / TILE);

    float t1 = runTranspose("Naive (global mem)", transposeNaive,
                            d_in, d_out, h_out, h_in, grid, block);
    float t2 = runTranspose("Shared memory", transposeShared,
                            d_in, d_out, h_out, h_in, grid, block);
    float t3 = runTranspose("Shared memory + pad", transposeSharedPad,
                            d_in, d_out, h_out, h_in, grid, block);

    printf("\nSpeedup (shared vs naive)     : %.2fx\n", t1 / t2);
    printf("Speedup (shared+pad vs naive) : %.2fx\n", t1 / t3);

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    free(h_in);
    free(h_out);
    CHECK(cudaEventDestroy(s));
    CHECK(cudaEventDestroy(e));
    CHECK(cudaDeviceReset());
    return 0;
}
```

**Compile and run (Google Colab):**

```
!nvcc transpose_shared.cu -o transpose_shared
!./transpose_shared
```

## OUTPUT

<img width="779" height="455" alt="image" src="https://github.com/user-attachments/assets/8d8c7214-e859-4be5-89d9-926a62030b8c" />


## RESULT
Thus the program was executed using CUDA to transpose a 1024 x 1024 matrix on a Tesla T4 GPU, and all three transpose kernels were verified as PASSED.

The shared memory implementation was faster than the global memory (naive) one, because the tile makes both the global read and the global write coalesced. Adding padding (`TILE+1`) removed shared memory bank conflicts and gave a further improvement. In the access-pattern test, `setRowReadColPad` (0.02723 ms) was faster than `setRowReadCol` (0.05232 ms), which also shows the effect of padding. The `setRowReadRow` time (0.28547 ms) is higher only because it was the first kernel launched, so it includes one-time GPU start-up overhead.

The elapsed times recorded were: **Naive = 0.1589 ms, Shared memory = 0.1133 ms, Shared memory with padding = 0.0499 ms.** The speedups over the naive kernel were **1.40x** (shared memory) and **3.19x** (shared memory with padding).
