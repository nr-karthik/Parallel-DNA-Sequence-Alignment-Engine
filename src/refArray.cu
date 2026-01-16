#include "readMapper.cuh"
#include <stdio.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <thrust/binary_search.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

/**
 * Allocates arrays on the GPU device for (i) storing the compressed reference
 * (ii) kmer offsets of the seed table (iii) kmer positions of the seed table
 * Size of the arrays depends on the input reference length and kmer size
 */
void GpuReadMapper::ReferenceArrays::buildReferenceSeedTable(char* r, uint32_t rLen, uint32_t kmerSize) {
    Timer timer;
    refLen = rLen;

    // ================================================================
    // ASSIGNMENT 1 TASK:
    //   Parallelize the twoBitCompress() function.
    //
    //   • You should NOT modify the code below.
    //   • Your changes should be made ONLY inside twoBitCompress()
    //     in src/twoBitCompress.cpp.
    //   • The goal is to parallelize the compression of the reference
    //     sequence using two-bit encoding.
    // ================================================================
    fprintf(stdout, "Compressing input sequence using two-bit encoding.\n");
    timer.Start();
    uint32_t twoBitCompressedSize = (refLen+15)/16;
    uint32_t * twoBitCompressed = new uint32_t[twoBitCompressedSize];
    twoBitCompress(r, rLen, twoBitCompressed);
    uint32_t toPrint = std::min((uint32_t)10, twoBitCompressedSize);
    fprintf(stdout, "Completed in %ld msec \n\n", timer.Stop());
    fprintf(stdout, "First %u values of the compressed sequence:\ni\tHex value\n", toPrint);
    for (uint32_t i=0; i<toPrint; i++) {
        fprintf(stdout, "%u\t%x\n", i, twoBitCompressed[i]);
    }
    

    // Create arrays
    timer.Start();
    fprintf(stdout, "\nAllocating GPU device arrays.\n");
    allocateReferenceArrays(twoBitCompressed, rLen, kmerSize);
    fprintf(stdout, "Completed in %ld msec \n\n", timer.Stop());


    
    // ================================================================
    // ASSIGNMENT 1 TASK:
    //   Parallelize the GPU kernels used in seedTableOnGpu().
    //
    //   • You should NOT modify the code below.
    //   • Your changes should be made ONLY in src/seedTable.cu.
    //   • Focus on parallelizing and optimizing the CUDA kernels
    //     invoked by seedTableOnGpu().
    // ================================================================
    timer.Start();
    fprintf(stdout, "Constructing seed table on GPU.\n");
    seedTableOnGpu(d_compressedRef, rLen, kmerSize, d_kmerOffset, d_kmerPos);
    fprintf(stdout, "Completed in %ld msec \n\n", timer.Stop());
    

    // Check correctness
    uint64_t numValues = 10; // Change this value to display more results
    fprintf(stdout, "First %d values of the seed table.\n", numValues);
    printValues(numValues);

    delete[] twoBitCompressed;
}

/**
 * Allocates arrays on the GPU device for (i) storing the compressed sequence
 * (ii) kmer offsets of the seed table (iii) kmer positions of the seed table
 * Size of the arrays depends on the input sequence length and kmer size
 */
void GpuReadMapper::ReferenceArrays::allocateReferenceArrays (uint32_t* compressedSeq, uint32_t seqLen, uint32_t kmerSize) {
    cudaError_t err;

    refLen = seqLen;
    uint32_t compressedSeqLen = (seqLen+15)/16;
    uint32_t maxKmers = (uint32_t) pow(4,kmerSize)+1;

    // Only (1)allocate and (2)transfer the 2-bit compressed sequence to GPU.
    // This reduces the memory transfer and storage overheads
    // 1. Allocate memory
    err = cudaMalloc(&d_compressedRef, compressedSeqLen*sizeof(uint32_t));
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMalloc failed!\n");
        exit(1);
    }

    // 2. Transfer compressed sequence
    err = cudaMemcpy(d_compressedRef, compressedSeq, compressedSeqLen*sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMemCpy failed!\n");
        exit(1);
    }

    // Allocate memory on GPU device for storing the kmer offset array
    err = cudaMalloc(&d_kmerOffset, maxKmers*sizeof(uint32_t));
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMalloc failed!\n");
        exit(1);
    }

    // Allocate memory on GPU device for storing the kmer position array
    // Each element is size_t (64-bit) because an intermediate step uses the
    // first 32-bits for kmer value and the last 32-bits for kmer positions
    err = cudaMalloc(&d_kmerPos, (seqLen-kmerSize+1)*sizeof(size_t));
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMalloc failed!\n");
        exit(1);
    }
    cudaDeviceSynchronize();
}

/**
 * Prints the fist N(=numValues) values of kmer offset and position tables to
 * help with the debugging of Assignment 2
 */
void GpuReadMapper::ReferenceArrays::printValues(int numValues) {
    uint32_t* kmerOffset = new uint32_t[numValues];
    size_t* kmerPos = new size_t[numValues];

    cudaError_t err;

    err = cudaMemcpy(kmerOffset, d_kmerOffset, numValues*sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMemCpy failed!\n");
        exit(1);
    }

    err = cudaMemcpy(kmerPos, d_kmerPos, numValues*sizeof(size_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMemCpy failed!\n");
        exit(1);
    }

    printf("i\tkmerOffset[i]\tkmerPos[i]\n");
    for (int i=0; i<numValues; i++) {
        printf("%i\t%u\t%zu\n", i, kmerOffset[i], kmerPos[i]);
    }

    delete [] kmerOffset;
    delete [] kmerPos;
}


/**
 * Free allocated GPU device memory for different arrays
 */
void GpuReadMapper::ReferenceArrays::clearAll() {
    cudaFree(d_compressedRef);
    cudaFree(d_kmerOffset);
    cudaFree(d_kmerPos);
}

