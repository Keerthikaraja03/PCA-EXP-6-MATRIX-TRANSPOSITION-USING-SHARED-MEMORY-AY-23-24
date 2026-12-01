# PCA-EXP-6-MATRIX-TRANSPOSITION-USING-SHARED-MEMORY-AY-23-24
<h3>ENTER YOUR NAME : VARSHINI K M</h3>
<h3>ENTER YOUR REGISTER NO: 212225240179</h3>
<h3>EX. NO: 6</h3>
<h3>DATE : 01-12-26</h3>
<h1> <align=center> MATRIX TRANSPOSITION USING SHARED MEMORY </h3>
  Implement Matrix transposition using GPU Shared memory.</h3>

## AIM:
To perform Matrix Multiplication using Transposition using shared memory.

## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler

## PROCEDURE:
 CUDA_SharedMemory_AccessPatterns:

1. Begin Device Setup
    1.1 Select the device to be used for computation
    1.2 Retrieve the properties of the selected device
2. End Device Setup

3. Begin Array Size Setup
    3.1 Set the size of the array to be used in the computation
    3.2 The array size is determined by the block dimensions (BDIMX and BDIMY)
4. End Array Size Setup

5. Begin Execution Configuration
    5.1 Set up the execution configuration with a grid and block dimensions
    5.2 In this case, a single block grid is used
6. End Execution Configuration

7. Begin Memory Allocation
    7.1 Allocate device memory for the output array d_C
    7.2 Allocate a corresponding array gpuRef in the host memory
8. End Memory Allocation

9. Begin Kernel Execution
    9.1 Launch several kernel functions with different shared memory access patterns (Use any two patterns)
        9.1.1 setRowReadRow: Each thread writes to and reads from its row in shared memory
        9.1.2 setColReadCol: Each thread writes to and reads from its column in shared memory
        9.1.3 setColReadCol2: Similar to setColReadCol, but with transposed coordinates
        9.1.4 setRowReadCol: Each thread writes to its row and reads from its column in shared memory
        9.1.5 setRowReadColDyn: Similar to setRowReadCol, but with dynamic shared memory allocation
        9.1.6 setRowReadColPad: Similar to setRowReadCol, but with padding to avoid bank conflicts
        9.1.7 setRowReadColDynPad: Similar to setRowReadColPad, but with dynamic shared memory allocation
10. End Kernel Execution

11. Begin Memory Copy
    11.1 After each kernel execution, copy the output array from device memory to host memory
12. End Memory Copy

13. Begin Memory Free
    13.1 Free the device memory and host memory
14. End Memory Free

15. Reset the device

16. End of Algorithm

## PROGRAM:

**Cell 1: check GPU and nvcc**

```
!nvidia-smi
!nvcc --version
```

**Cell 2: write the code to a file**

```cuda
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

**Cell 3: check the file was created**

```
!ls
```

**Cell 4: compile**

```
!nvcc transpose_shared.cu -o transpose_shared
```

**Cell 5: run**

```
!./transpose_shared
```

## OUTPUT:
<img width="779" height="455" alt="Screenshot 2026-12-01 114324" src="https://github.com/user-attachments/assets/ab759570-cc0a-4b67-94b8-0a7cc50e27fc" />

## RESULT:

Thus the program has been executed by using CUDA to transpose a matrix. It is observed that there are variations shared memory and global memory implementation. The elapsed times are recorded as **Naive (global memory) = 0.1589 ms, Shared memory = 0.1133 ms, Shared memory with padding = 0.0499 ms.**


