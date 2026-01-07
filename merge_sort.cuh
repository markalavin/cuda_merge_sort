#ifndef MERGE_SORT_H
#define MERGE_SORT_H

#include <cuda_runtime.h>
#include <tuple>   // Required for std::tuple
#include <cstdio>  // printf
#include <cstdlib> // malloc, strtol

// ---------------- Host function declarations ----------------
__host__ long* mergesort(long* data, long size, dim3 threadsPerBlock, dim3 blocksPerGrid);
__host__ long* generateRandomLongArray(int numElements);
__host__ std::tuple<long*, long*> allocateMemory(long* data, int numElements);
__host__ void printHostMemory(long* host_mem, int num_elements);
__host__ std::tuple<dim3, dim3, int> parseCommandLineArguments(int argc, char** argv);

// ---------------- GPU kernel / device functions ----------------
__global__ void gpu_mergesort(long* source, long* dest, long size, long width, long slices/*, dim3* threads, dim3* blocks*/);
__device__ void gpu_bottomUpMerge(long* source, long* dest, long start, long middle, long end);

#include <iostream>
#include <cuda_runtime_api.h>
#include <cstdlib>

// Helper function to handle errors
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort = true)
{
    if (code != cudaSuccess)
    {
        std::cerr << "CUDA error at " << file << ":" << line << " - "
            << cudaGetErrorString(code) << std::endl;
        if (abort) exit(EXIT_FAILURE);
    }
}

// Macro to wrap CUDA API calls
#define CUDA_CHECK(call) { gpuAssert((call), __FILE__, __LINE__); }

__host__ const char* pointer_attributes(const void* ptr);

#endif // MERGE_SORT_H
