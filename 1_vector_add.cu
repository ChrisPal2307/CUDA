#include <stdio.h>

__global__ void vector_add(int *A, int *B, int *C, int n) {

    //personal thread id + the block where is a single thread + how many threads are in each block  
    int i = threadIdx.x + blockIdx.x * blockDim.x; 
    //i: the global index
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main() {

    int n = 1000000;
    int size = n * sizeof(int);

    int *A = (int *)malloc(size);
    int *B = (int *)malloc(size);
    int *C = (int *)malloc(size);

    for (int i = 0; i < n; i++) {
        A[i] = i;
        B[i] = i * 2;
    }

    int *d_A, *d_B, *d_C;

    // allocate GPU memory
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);

    // copy CPU -> GPU
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocks = (n + threadsPerBlock - 1) / threadsPerBlock;    //ceiling division -> ceil(n/threadsPerBlock)
        															// 3907 blocks will be needed -> 1000192 threads
    // launch kernel <<<blocks, threads per block>>>
    vector_add<<<blocks, threadsPerBlock>>>(d_A, d_B, d_C, n);
	
    cudaDeviceSynchronize();

    // copy GPU -> CPU
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

    // print result
    for (int i = 0; i < 100; i++) {
        printf("%d + %d = %d\n", A[i], B[i], C[i]);
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
