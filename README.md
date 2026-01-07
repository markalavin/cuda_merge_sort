# CUDA Merge Sort – Parallel Sorting Assignment

## Objective
In this assignment, you will implement and test a **parallel merge sort algorithm** using CUDA.  
You will write host and device code that:
- Allocates memory on both host and device,
- Transfers data between host and device,
- Executes a GPU kernel to perform merge sort in parallel,
- Returns the sorted data back to the host.

By the end, you should understand how to divide work among CUDA threads and blocks and synchronize GPU operations to correctly perform sorting.

---

## Files Provided
- `merge_sort.cu` – main program file containing both host and device code.
- `merge_sort.h` – header file that declares the functions and kernel used in the program.

---

## What You Need to Do
1. **Understand the provided code structure**
   - The host functions handle memory allocation, random data generation, and kernel launches.
   - The GPU kernel `gpu_mergesort()` performs merge operations on data slices.
   - The device function `gpu_bottomUpMerge()` merges subarrays on the GPU.

2. **Review key host functions:**
   - `parseCommandLineArguments()` – reads thread/block configuration and number of elements.
   - `generateRandomLongArray()` – generates random input data.
   - `allocateMemory()` – allocates device memory for data and grid/thread configuration.
   - `mergesort()` – launches the GPU merge sort kernel iteratively until the array is sorted.

3. **Review the device functions:**
   - `gpu_mergesort()` – each thread merges a portion of data in parallel.
   - `gpu_bottomUpMerge()` – merges two sorted halves into a single sorted segment.
   - `getIdx()` – calculates each thread’s unique index across blocks and threads.

4. **Ensure kernel execution and memory operations are correct:**
   - Device memory is properly allocated and freed.
   - Data is correctly transferred between host and device.
   - Kernel synchronization (`cudaDeviceSynchronize()`) is used after each launch.

---

## Command Line Arguments
You can configure the program using these command line parameters:

| Argument | Description | Default |
|-----------|--------------|----------|
| `-n` | Number of random elements to sort | 32 |
| `-x` | Threads per block (X dimension) | 32 |
| `-y` | Threads per block (Y dimension) | 1 |
| `-z` | Threads per block (Z dimension) | 1 |
| `-X` | Blocks per grid (X dimension) | 8 |
| `-Y` | Blocks per grid (Y dimension) | 1 |
| `-Z` | Blocks per grid (Z dimension) | 1 |


## Now to run and submit the code:
1. Click on `Clean old builds and output files (Step 1)`
2. Click on `Build (Step 2)`
3. Click on `Run (Step 3)`
4. Click on `Validate Files (Step 4)`
5. Click on `Submt Assignment (Step 5)` 
which are available at the bottom of the IDE. Once you’ve completed the steps, return to your lesson and check the `My Submissions` section to view your grading.
