#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cmath>

// Error checking macro
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

// -----------------------------------------------------------------------------------------
// Simplified Split-K GEMM Kernel (With Shared Memory Tiling)
// -----------------------------------------------------------------------------------------
// Goal: Compute C = A * B using Split-K parallelization and Shared Memory Tiling.
//
// Tiling: We load small blocks (tiles) of A and B into fast Shared Memory.
//         Threads synchronize, compute on the tile, then move to the next tile.
//         This drastically reduces Global Memory bandwidth usage.
//
// Grid Dimensions:  (N / TileW, M / TileH, split_k_slices)
// Block Dimensions: (TileW, TileH)
// -----------------------------------------------------------------------------------------
__global__ void simple_splitk_gemm(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Workspace,
    int M, int N, int K,
    int split_k_slices) {

    // Tile size must match the block size (16x16)
    const int TILE_SIZE = 16;

    // Allocate Shared Memory (Fast, on-chip memory)
    __shared__ float s_A[TILE_SIZE][TILE_SIZE];
    __shared__ float s_B[TILE_SIZE][TILE_SIZE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 1. Identify the output coordinates (row, col)
    int row = blockIdx.y * blockDim.y + ty;
    int col = blockIdx.x * blockDim.x + tx;

    // 2. Identify which K-slice this block is working on
    int slice_idx = blockIdx.z;

    // 3. Calculate the start and end K indices for this slice
    int k_chunk_size = (K + split_k_slices - 1) / split_k_slices;
    int k_start = slice_idx * k_chunk_size;
    int k_end = min(k_start + k_chunk_size, K);

    float acc = 0.0f;

    // 4. Loop over K in chunks of TILE_SIZE
    for (int k = k_start; k < k_end; k += TILE_SIZE) {

        // --- Load Phase ---
        // Each thread loads one element of A and one element of B into Shared Memory

        // Load A[row][k + tx]
        // Check bounds: row must be valid, and column (k + tx) must be within K
        if (row < M && (k + tx) < K)
            s_A[ty][tx] = A[row * K + (k + tx)];
        else
            s_A[ty][tx] = 0.0f;

        // Load B[k + ty][col]
        // Check bounds: row (k + ty) must be within K, and col must be valid
        if ((k + ty) < K && col < N)
            s_B[ty][tx] = B[(k + ty) * N + col];
        else
            s_B[ty][tx] = 0.0f;

        // Wait for all threads to finish loading
        __syncthreads();

        // --- Compute Phase ---
        // Compute dot product for this tile using ONLY Shared Memory
        for (int i = 0; i < TILE_SIZE; ++i) {
            acc += s_A[ty][i] * s_B[i][tx];
        }

        // Wait for all threads to finish computing before overwriting Shared Memory in next iter
        __syncthreads();
    }

    // 5. Write the partial result to the Workspace
    if (row < M && col < N) {
        long long workspace_offset = (long long)slice_idx * (M * N) + (long long)row * N + col;
        Workspace[workspace_offset] = acc;
    }
}

// -----------------------------------------------------------------------------------------
// Reduction Kernel
// -----------------------------------------------------------------------------------------
// Goal: Sum up the partial results from the Workspace to produce the final C matrix.
// Grid Dimensions:  (N / TileW, M / TileH)
// Block Dimensions: (TileW, TileH)
// -----------------------------------------------------------------------------------------
__global__ void simple_reduction(
    const float* __restrict__ Workspace,
    float* __restrict__ C,
    int M, int N, int split_k_slices) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float final_sum = 0.0f;

    // Sum across all K-slices
    for (int s = 0; s < split_k_slices; ++s) {
        long long offset = (long long)s * (M * N) + (long long)row * N + col;
        final_sum += Workspace[offset];
    }

    // Write final result
    C[row * N + col] = final_sum;
}

// -----------------------------------------------------------------------------------------
// Main Host Code
// -----------------------------------------------------------------------------------------
int main() {
    // Problem Size
    int M = 256;
    int N = 256;
    int K = 1024;
    int split_k_slices = 16; // Split K dimension into 16 parts

    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);
    size_t bytes_Workspace = split_k_slices * M * N * sizeof(float);

    // Allocate Host Memory
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N);

    // Allocate Device Memory
    float* d_A, * d_B, * d_C, * d_Workspace;
    CHECK_CUDA(cudaMalloc(&d_A, bytes_A));
    CHECK_CUDA(cudaMalloc(&d_B, bytes_B));
    CHECK_CUDA(cudaMalloc(&d_C, bytes_C));
    CHECK_CUDA(cudaMalloc(&d_Workspace, bytes_Workspace));

    // Copy Data to Device
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    // ----------------------------------------------------------------
    // Launch Split-K GEMM Kernel
    // ----------------------------------------------------------------
    dim3 block(16, 16);
    dim3 grid_splitk((N + block.x - 1) / block.x, (M + block.y - 1) / block.y, split_k_slices);

    std::cout << "Launching Split-K GEMM with " << split_k_slices << " slices..." << std::endl;
    simple_splitk_gemm << <grid_splitk, block >> > (d_A, d_B, d_Workspace, M, N, K, split_k_slices);
    CHECK_CUDA(cudaDeviceSynchronize());

    // ----------------------------------------------------------------
    // Launch Reduction Kernel
    // ----------------------------------------------------------------
    dim3 grid_reduce((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    std::cout << "Launching Reduction..." << std::endl;
    simple_reduction << <grid_reduce, block >> > (d_Workspace, d_C, M, N, split_k_slices);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Copy Result Back
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));

    // Verify (C[0] should be K * 1.0 * 1.0 = 1024.0)
    std::cout << "Verification: C[0] = " << h_C[0] << " (Expected: " << (float)K << ")" << std::endl;

    // Cleanup
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_Workspace);

    return 0;
}
