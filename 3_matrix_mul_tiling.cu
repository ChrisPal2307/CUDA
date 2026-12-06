
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 2000
#define TILE_SIZE 32

// naive matrix multiplication
__global__ void matMul(float *A, float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; k++) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

// Matrix multiplication using shared-memory tiling
__global__ void matMulTiled(float *A, float *B, float *C, int n) {

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;

    // Shared-memory tiles
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    float sum = 0.0f;

    // Number of tiles needed to cover the inner dimension
    int numTiles = (n + TILE_SIZE - 1) / TILE_SIZE;


    for (int t = 0; t < numTiles; t++) {

        // Load a tile of A into shared memory
        int aCol = t * TILE_SIZE + threadIdx.x;

        if (row < n && aCol < n) {
            tileA[threadIdx.y][threadIdx.x] = A[row * n + aCol];
        } else {
            tileA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // Load a tile of B into shared memory
        int bRow = t * TILE_SIZE + threadIdx.y;

        if (bRow < n && col < n) {
            tileB[threadIdx.y][threadIdx.x] = B[bRow * n + col];
        } else {
            tileB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // partial matrix multiplication
        for (int k = 0; k < TILE_SIZE; k++) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

int main() {

    int size = N * N * sizeof(float);

    // Host matrices
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);


    for (int i = 0; i < N * N; i++) {
        h_A[i] = i * 0.0001f;
        h_B[i] = i * 0.0002f;
    }

    // Device pointers
    float *d_A, *d_B, *d_C;

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);


    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);

    dim3 blocksPerGrid(
        (N + TILE_SIZE - 1) / TILE_SIZE,
        (N + TILE_SIZE - 1) / TILE_SIZE
    );

    matMulTiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    matMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaDeviceSynchronize();
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    const int repetitions = 100;
    
    
    
    cudaEventRecord(start);
    for (int i = 0; i < repetitions; i++) {
	    matMulTiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float tiledTime = 0.0f;
    cudaEventElapsedTime(&tiledTime, start, stop);
    float tiledAverage = tiledTime / repetitions;
    printf("Tiled total time: %.4f ms\n", tiledTime);
    	printf("Tiled average: %.6f ms\n", tiledAverage);



	cudaEventRecord(start);
    for (int i = 0; i < repetitions; i++) {
    		matMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float naiveTime = 0.0f;
    cudaEventElapsedTime(&naiveTime, start, stop);
    float naiveAverage = naiveTime / repetitions;
    printf("Naive total time: %.4f ms\n", naiveTime);
    	printf("Naive average: %.6f ms\n", naiveAverage);


	cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(h_A);
    free(h_B);
    free(h_C);

    return 0;
}

