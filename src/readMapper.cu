#include "readMapper.cuh"
#include <stdio.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <thrust/binary_search.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>


GpuReadMapper::ReadBatch::ReadBatch(uint64_t len, uint64_t bs) {
    readLen = len;
    batchSize = bs;
    readDesc.reserve(batchSize);

    uint64_t compressedReadLen = (readLen+15)/16;
    compressedReadBatch = new uint32_t[compressedReadLen*batchSize];
    
    cudaError_t err;
    err = cudaMalloc(&d_compressedReadBatch, compressedReadLen*batchSize*sizeof(uint32_t));
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMalloc failed!\n");
        exit(1);
    }

    mappingScores = new uint32_t[batchSize];
    mappingStartCoords = new uint32_t[batchSize];
    mappingEndCoords = new uint32_t[batchSize];
    
    err = cudaMalloc(&d_mappingScores, batchSize*sizeof(uint32_t));
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMalloc failed!\n");
        exit(1);
    }
    err = cudaMalloc(&d_mappingStartCoords, batchSize*sizeof(uint32_t));
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMalloc failed!\n");
        exit(1);
    }
    err = cudaMalloc(&d_mappingEndCoords, batchSize*sizeof(uint32_t));
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMalloc failed!\n");
        exit(1);
    }
}

void GpuReadMapper::transferReadBatch(GpuReadMapper::ReadBatch* readBatch) {
    cudaError_t err;

    uint64_t numReads = readBatch->readDesc.size();
    uint64_t compressedReadLen = (readBatch->readLen+15)/16;
    err = cudaMemcpy(readBatch->d_compressedReadBatch, readBatch->compressedReadBatch, compressedReadLen*numReads*sizeof(uint32_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMemCpy failed!\n");
        exit(1);
    }
}

/* 
 * Print mapping scores and coordinates for each read in the batch
 */
void GpuReadMapper::printReadBatch(GpuReadMapper::ReadBatch* readBatch) {
    if (!GpuReadMapper::headerPrinted) {
        fprintf(stdout, "READ_ID\tMAP_SCORE\tSTART_COORD\tEND_COORD\n");
        GpuReadMapper::headerPrinted = true;
    }
    for (uint64_t i=0; i < readBatch->readDesc.size(); i++) {
        fprintf(stdout, "%s\t%u\t%u\t%u\n", readBatch->readDesc[i].c_str(), readBatch->mappingScores[i],
                readBatch->mappingStartCoords[i], readBatch->mappingEndCoords[i]);
    }
}

/**
 * Free allocated host and GPU device memory for the different arrays
 */
void GpuReadMapper::clearReadBatch(GpuReadMapper::ReadBatch* readBatch) {
    readBatch->readDesc.clear();
    delete[] readBatch->compressedReadBatch;
    delete[] readBatch->mappingScores;
    delete[] readBatch->mappingStartCoords;
    delete[] readBatch->mappingEndCoords;
    
    cudaFree(readBatch->d_compressedReadBatch);
    cudaFree(readBatch->d_mappingScores);
    cudaFree(readBatch->d_mappingStartCoords);
    cudaFree(readBatch->d_mappingEndCoords);

    delete readBatch;
}


/* 
 * Main kernel for mapping reads to reference
 *
 * TODO: Efficiently parallelize this function using the following
 * strategies:
 * 
 *  1. Multiple threads of a thread block map one read at a time
 *  2. Parallel reduction for finding the minimizer seed in a window 
 *  3. Parallel prefix scan for finding the mappingScore in a query block
 *  4. Any additional optimization you can think of that improves performance
 *  5. You may assume a read length (readSize) of 256
 * */
__global__ void readMapper(
        uint64_t batchSize,
        uint32_t readLen,
        uint32_t* d_compressedReadBatch,
        uint32_t* d_kmerOffset,
        uint64_t* d_kmerPos,
        uint32_t kmerSize,
        uint32_t kmerWindow,
        uint32_t* d_compressedRef,
        uint32_t refLen,
        uint32_t* d_mappingScores,
        uint32_t* d_mappingStartCoords,
        uint32_t* d_mappingEndCoords) {

    int tx = threadIdx.x;
    int bx = blockIdx.x;
    // int bs = blockDim.x;
    int gs = gridDim.x;

    
    const uint32_t thread_per_kmer = 64;
    const uint32_t parallel_kmers = 8;
    const uint32_t mapping_memSize = thread_per_kmer * parallel_kmers;

    // Shared Memory
    __shared__ uint64_t windowKmerPos[mapping_memSize];
    __shared__ uint32_t mappingScore[mapping_memSize];
    __shared__ uint32_t ref_mem[17*parallel_kmers];
    __shared__ uint32_t qry_mem[17*parallel_kmers];
    __shared__ uint32_t max_refStart[parallel_kmers];
    __shared__ uint32_t max_alignLen[parallel_kmers];
    uint32_t kmerMask = (1 << 2*kmerSize) - 1;
    uint32_t posMask = (1 << 30) - 1;
    uint32_t twoBitMask = 3;
    uint64_t lastKmerPos = 16;
    uint64_t currKmerPos = 0;

    uint32_t compressedReadLen = (readLen+15)/16;
    /**
     * Multiple threads within a thread block map a single read at a time.
     *
     * TODO: Use multiple blocks to process multiple reads simultaneously.
    //  */
    // if (bx == 0) {
        for (uint64_t readNum=bx; readNum<batchSize; readNum+=gs) { 
            uint32_t startAddress = readNum*compressedReadLen;
            uint32_t bestMappingScore = 0;
            uint32_t bestMappingStartCoords = 0;
            uint32_t bestMappingEndCoords = 0;
            uint32_t numKmers = readLen-kmerSize+1;
            for (uint32_t i=kmerWindow-1; i<numKmers; i++) {
                // Extract k-mers within the specified k-mer window
                if (tx < kmerWindow) {
                    uint64_t currKmerPos_temp = currKmerPos;
                    uint32_t j = i - (kmerWindow-1) + tx;
                    uint32_t index = j/16;
                    uint32_t shift1 = 2*(j%16);
                    uint64_t val1 = d_compressedReadBatch[startAddress+index];
                    uint64_t val2 = (index+1 < compressedReadLen) ? d_compressedReadBatch[startAddress+index+1] : 0;
                    if (shift1 > 0) {
                        uint32_t shift2 = (32-shift1);
                        currKmerPos_temp = ((val1 >> shift1) + (val2 << shift2)) & kmerMask;
                    } else {
                        currKmerPos_temp = val1 & kmerMask;
                    }
                    uint32_t windowIdx = tx;
                    currKmerPos_temp = (currKmerPos_temp << 32) + j;
                    windowKmerPos[windowIdx] = currKmerPos_temp;
                }
                __syncthreads();

                // here i will have all the kmers within one window
                
                /**
                 * Compute minimizer for the k-mer window.
                 *
                 * TODO: Implement this using parallel reduction.
                 */
                
                for (uint32_t stride = kmerWindow/2; stride > 0; stride >>= 1) {

                    if(tx < stride){
                        if(windowKmerPos[stride + tx] > windowKmerPos[tx]){
                            windowKmerPos[tx] = windowKmerPos[stride+tx];
                        }
                    } 
                    __syncthreads();
                    
                }

                
                // __syncthreads(); 
                currKmerPos = windowKmerPos[0]; // Minimizer
                

                if (currKmerPos != lastKmerPos) {
                    uint32_t kmer = (currKmerPos >> 32) & kmerMask; 
                    uint32_t pos = currKmerPos & posMask;
                    uint32_t e = d_kmerOffset[kmer];
                    uint32_t s = 0;
                    if (kmer > 0) {
                        s = d_kmerOffset[kmer-1];
                    }
                    // Total number of k-mer hits in the reference: (e - s)
                    // Compute each seed hit simultaneously 
                    // (up to 8 at a time, controlled by parallel_kmers)
                    for (uint32_t p=s; p<e; p+=parallel_kmers) {
                        if (tx < parallel_kmers) {
                            windowKmerPos[tx] = d_kmerPos[p+tx];
                        }
                        __syncthreads();
                        // Calculate the coordinate 
                        if (tx < parallel_kmers) {
                            uint32_t idx = p+tx;
                            uint32_t hitPos = (idx < e) ? windowKmerPos[tx] : windowKmerPos[e-p-1];
                            uint32_t refStart=0, qStart=0;
                            uint32_t alignLen = readLen;
                            if (hitPos > pos) refStart = hitPos-pos;
                            else qStart = pos-hitPos;
                            if (refStart+readLen > refLen) alignLen = refLen-refStart;
                            if (qStart > 0) alignLen = min(alignLen , readLen-qStart);
                            max_alignLen[tx] = alignLen;
                            max_refStart[tx] = refStart;
                            for (uint32_t w=tx; w<mapping_memSize; w+=parallel_kmers) {
                                mappingScore[w] = qStart;
                                windowKmerPos[w] = refStart;
                            }
                        }
                        __syncthreads();
                        // Load data from global memory to shared memory
                        if (tx < 17) {
                            for (uint32_t k = 0; k < parallel_kmers; k++) {
                                uint32_t rIndex = windowKmerPos[k]/16;
                                uint32_t qIndex = mappingScore[k]/16;
                                ref_mem[17*k+tx] = d_compressedRef[rIndex+tx];
                                qry_mem[17*k+tx] = d_compressedReadBatch[startAddress+qIndex+tx];
                            }
                        }
                        // Calculate the mapping score (ungapped alignment)
                        // Using 64 threads per seed hit, requires 4 iterations for a read length of 256
                        __syncthreads();
                        if (tx < mapping_memSize) {
                            uint32_t refStart = windowKmerPos[tx];
                            uint32_t qStart = mappingScore[tx];
                            mappingScore[tx] = 0;
                            // Threads sharing the same modulo 8 index process the same seed hit
                            // For example:
                            // Threads 0, 8, 16, 24, 32, ... handle seed hit 0
                            // Threads 1, 9, 17, 25, 33, ... handle seed hit 1
                            uint32_t R = tx%parallel_kmers;
                            for (uint32_t k=0; k<(256/thread_per_kmer); k++) {
                                uint32_t l = (tx/parallel_kmers)*(256/thread_per_kmer)+k;
                                uint32_t rIndex = (refStart+l)/16-refStart/16;
                                uint32_t rShift = 2*((refStart+l)%16);
                                uint32_t qIndex = (qStart+l)/16-qStart/16;
                                uint32_t qShift = 2*((qStart+l)%16);
                                if (((ref_mem[R*17+rIndex] >> rShift) & twoBitMask) == 
                                    ((qry_mem[R*17+qIndex] >> qShift) & twoBitMask)) {
                                    mappingScore[tx] += 1;
                                }  
                            }   
                        }
                        __syncthreads();

                        /**
                         * Accumulate mapping scores and select the best seed hit.
                         *
                         * First stage:
                         *   - Sum mapping scores for each seed hit.
                         *
                         * Second stage:
                         *   - Perform a reduction to select the seed hit with the highest score.
                         *   - Break ties by choosing the smaller reference start position.
                         *
                         * TODO: Implement this logic using parallel reduction.
                         */
                        if (tx < parallel_kmers) {
                            uint32_t total = 0;
                            for (int t = tx; t < mapping_memSize; t += parallel_kmers) {
                                total += mappingScore[t];
                            }
                            mappingScore[tx] = total;
                        }
                        __syncthreads();

                        // We reduce the 8 results in mappingScore[0..7] down to 1
                        for (unsigned int stride = parallel_kmers / 2; stride > 0; stride >>= 1) {
                            if (tx < stride) {
                                uint32_t left = tx;
                                uint32_t right = tx + stride;

                                // The tie-breaking logic from your original code
                                bool lt = mappingScore[left] > mappingScore[right];
                                bool eq = mappingScore[left] == mappingScore[right];
                                bool st = max_refStart[left] < max_refStart[right];

                                if (!(lt | (eq & st))) {
                                    // Right side won, move its data to the left position
                                    mappingScore[left] = mappingScore[right];
                                    max_refStart[left] = max_refStart[right];
                                    max_alignLen[left] = max_alignLen[right];
                                }
                            }
                            __syncthreads();
                        }

                        // After the loop, tx 0 has the champion in mappingScore[0], etc.

                        // Store the result of current iteration
                        if (tx == 0) {
                            if (mappingScore[0] > bestMappingScore) {
                                bestMappingScore = mappingScore[0];
                                bestMappingStartCoords = max_refStart[0]; 
                                bestMappingEndCoords = max_refStart[0]+max_alignLen[0]; 
                            }
                        }
                        __syncthreads();
                    }
                }
                lastKmerPos = currKmerPos;
            }
            // Write the result to global memory
            if (tx == 0){
                d_mappingScores[readNum] =  bestMappingScore;
                d_mappingStartCoords[readNum] =  bestMappingStartCoords;
                d_mappingEndCoords[readNum] =  bestMappingEndCoords;
            }

        }
    // }
    
}


/**
 * Accepts (i) referenceArrays containing the reference sequence and its seed
 * table, (ii) a batch of reads, (iii) minimizer seed parameters (k-mer size and
 * minimizer window) and maps each read to a single region in the reference
 * where the match score around the seed hit is the highest 
 * */
void GpuReadMapper::mapReadBatch (
        GpuReadMapper::ReferenceArrays referenceArrays,
        GpuReadMapper::ReadBatch* readBatch,
        uint32_t kmerSize,
        uint32_t kmerWindow) {


    Timer kernelTime;
    kernelTime.Start();
    // TODO:
    int numBlocks = 1024; // You may adjust this value to observe performance differences
    int blockSize = 512;  // Do not modify this value

    uint64_t numReads = readBatch->readDesc.size();

    readMapper<<<numBlocks, blockSize>>>(numReads, readBatch->readLen, readBatch->d_compressedReadBatch, 
            referenceArrays.d_kmerOffset, referenceArrays.d_kmerPos, kmerSize, kmerWindow, 
            referenceArrays.d_compressedRef, referenceArrays.refLen,
            readBatch->d_mappingScores, readBatch->d_mappingStartCoords, readBatch->d_mappingEndCoords); 
    
    cudaError_t err;
    
    err = cudaMemcpy(readBatch->mappingScores, readBatch->d_mappingScores, numReads*sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMemCpy failed!\n");
        exit(1);
    }
    
    err = cudaMemcpy(readBatch->mappingStartCoords, readBatch->d_mappingStartCoords, numReads*sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMemCpy failed!\n");
        exit(1);
    }
    
    err = cudaMemcpy(readBatch->mappingEndCoords, readBatch->d_mappingEndCoords, numReads*sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        fprintf(stderr, "GPU_ERROR: cudaMemCpy failed!\n");
        exit(1);
    }

    cudaDeviceSynchronize();
}