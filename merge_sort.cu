#include "merge_sort.cuh"
#include <tuple>
#include <cstdlib>
#include <cstdio>
#include <assert.h>

#define min(a, b) ((a) < (b) ? (a) : (b))

// ---------------- Host Functions ----------------

__host__ std::tuple<dim3, dim3, int> parseCommandLineArguments(int argc, char** argv)
{
    int numElements = 4096;
    dim3 threadsPerBlock(32, 1, 1);
    dim3 blocksPerGrid(8, 1, 1);

    for (int i = 1; i < argc; i++) {
        if (argv[i][0] == '-' && argv[i][1] && !argv[i][2]) {
            char arg = argv[i][1];
            unsigned int* toSet = nullptr;
            switch (arg) {
            case 'x': toSet = &threadsPerBlock.x; break;
            case 'y': toSet = &threadsPerBlock.y; break;
            case 'z': toSet = &threadsPerBlock.z; break;
            case 'X': toSet = &blocksPerGrid.x; break;
            case 'Y': toSet = &blocksPerGrid.y; break;
            case 'Z': toSet = &blocksPerGrid.z; break;
            case 'n': i++; numElements = (int)strtol(argv[i], nullptr, 10); break;
            }
            if (toSet) { i++; *toSet = (unsigned int)strtol(argv[i], nullptr, 10); }
        }
    }
    return { threadsPerBlock, blocksPerGrid, numElements };
}

// Return an array of "numElements" random longs in range [0,100)
__host__ long* generateRandomLongArray(int numElements)
{
    long* randomLongs = (long*)malloc(numElements * sizeof(long));
    for (int i = 0; i < numElements; i++)
        randomLongs[i] = rand() % 100;
    return randomLongs;
}

__host__ void printHostMemory(long* host_mem, int num_elements)
{
    for (int i = 0; i < num_elements; i++)
        printf("%ld ", host_mem[i]);
    printf("\n");
}

// Allocate and return a pair of pointers to two device arrays to act as
// a "ping pong buffer" with "numElements" longs in each array
__host__ std::tuple<long*, long*> allocateMemory(long* data, int numElements)
{
    long* D_data, * D_swp;
    CUDA_CHECK(cudaMalloc((void**)&D_data, numElements * sizeof(long)) );
    CUDA_CHECK(cudaMalloc((void**)&D_swp, numElements * sizeof(long)));
    CUDA_CHECK( cudaMemcpy(D_data, data, numElements * sizeof(long), cudaMemcpyHostToDevice) );
    return { D_data, D_swp };
}

// ---------------- GPU Functions ----------------

#ifdef NEVER // ###
__device__ unsigned int getIdx(dim3* threads, dim3* blocks)
{
    int x;
    return threadIdx.x +
        threadIdx.y * (x = threads->x) +
        threadIdx.z * (x *= threads->y) +
        blockIdx.x * (x *= threads->z) +
        blockIdx.y * (x *= blocks->z) +
        blockIdx.z * (x *= blocks->y);
}
#endif // ###

__device__ unsigned int getIdx()
{
    // Local thread index within the block
    unsigned int threadId = threadIdx.x +
        threadIdx.y * blockDim.x +
        threadIdx.z * (blockDim.x * blockDim.y);

    // How many threads are in one block
    unsigned int blockSize = blockDim.x * blockDim.y * blockDim.z;

    // Which block we are in within the grid
    unsigned int blockId = blockIdx.x +
        blockIdx.y * gridDim.x +
        blockIdx.z * (gridDim.x * gridDim.y);

    // Final global index
    return threadId + (blockId * blockSize);
}

__device__ void gpu_bottomUpMerge(long* source, long* dest, long start, long middle, long end)
{
    long i = start, j = middle;
    for (long k = start; k < end; k++) {
        if (i < middle && (j >= end || source[i] <= source[j])) {
            dest[k] = source[i++];
        }
        else {
            dest[k] = source[j++];
        }
    }
}

__global__ void gpu_mergesort(long* source, long* dest, long size, long width, long slices/*, dim3* threads, dim3* blocks*/)
{
    unsigned int idx = getIdx();   // Thread index for this kernel call
    long start = idx * width * slices;

    for (long slice = 0; slice < slices; slice++) {
        if (start >= size) break;
        long middle = min(start + width / 2, size);
        long end = min(start + width, size);
        gpu_bottomUpMerge(source, dest, start, middle, end);
        start += width;
    }
    ;
}

// ---------------- Host Mergesort ----------------

__host__ long* mergesort(long* data, long size, dim3 threadsPerBlock, dim3 blocksPerGrid)
{
    std::tuple<long*, long*> gpuMem = allocateMemory(data, size);
    long* D_data = std::get<0>(gpuMem);
    long* D_swp = std::get<1>(gpuMem);

    long* A = D_data;
    long* B = D_swp;

    long nThreads = threadsPerBlock.x * threadsPerBlock.y * threadsPerBlock.z *
        blocksPerGrid.x * blocksPerGrid.y * blocksPerGrid.z;

    for (int width = 2; width < (size << 1); width <<= 1) {
        long slices = size / (nThreads * width) + 1;
        gpu_mergesort<<<blocksPerGrid, threadsPerBlock>>>(A, B, size, width, slices);
        CUDA_CHECK( cudaDeviceSynchronize() );
        std::swap(A, B);
    }

    const char* data_pointer_attributes = pointer_attributes(data);
    const char* A_pointer_attributes = pointer_attributes(A);
    
    CUDA_CHECK( cudaMemcpy(data, A, size * sizeof(long), cudaMemcpyDeviceToHost) );
    CUDA_CHECK( cudaFree(D_data) );
    CUDA_CHECK( cudaFree(D_swp) );

    return data;
}

// ---------------- Main ----------------

__host__ int main(int argc, char** argv)
{
    dim3 threadsPerBlock, blocksPerGrid;
    int numElements;
    std::tie(threadsPerBlock, blocksPerGrid, numElements) = parseCommandLineArguments(argc, argv);

    long* data = generateRandomLongArray(numElements);

    printf("Unsorted data: ");
    printHostMemory(data, numElements);

    data = mergesort(data, numElements, threadsPerBlock, blocksPerGrid);

    printf("Sorted data: ");
    printHostMemory(data, numElements);

    free(data);
    return 0;
}

// Return string specifying type of "ptr":
const char* pointer_attributes(const void* ptr) {
    cudaPointerAttributes attributes;
    // Calling cudaPointerGetAttributes stores results in the attributes structure
    cudaError_t status = cudaPointerGetAttributes(&attributes, ptr);
    const char* result = "";

    // If the call was successful (it might return an error for raw, unregistered host pointers in older CUDA versions, 
    // but works for them in CUDA 11.0+ and for all managed/allocated pointers)
    if (status == cudaSuccess) {
        // Use 'type' field from CUDA 11.0 onwards for complete information
        switch (attributes.type) {
        case cudaMemoryTypeUnregistered:
            result = "Type: Unregistered Host Memory";
            break;
        case cudaMemoryTypeHost:
            result = "Type: Registered Host (Pinned) Memory";
            break;
        case cudaMemoryTypeDevice:
            result = "Type: Device Memory (GPU VRAM)";
            break;
        case cudaMemoryTypeManaged:
            result = "Type: Managed (Unified) Memory";
            break;
        default:
            result = "Type: Unknown Memory Type";
            break;
        }
    }
    else {
        // For standard C/C++ malloc'd memory or stack memory, it might return cudaErrorInvalidValue if not registered with CUDA
        if (status == cudaErrorInvalidValue) {
            result = "Type: Standard Host Memory (unregistered with CUDA runtime)\n";
            // Clear the error for subsequent CUDA calls
            cudaGetLastError();
        }
        else {
            result = "Error retrieving pointer attributes";
        }
    }
    return result;
}

