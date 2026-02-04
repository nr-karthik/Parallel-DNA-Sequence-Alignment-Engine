#include "readMapper.cuh"
#include <stdio.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <thrust/binary_search.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

/**
 * Finds kmers for the compressed sequence creates an array with elements
 * containing the 64-bit concatenated value consisting of the kmer value in the
 * first 32 bits and the kmer position in the last 32 bits. The values are
 * stored in the arrary kmerPos, with i-th element corresponding to the i-th
 * kmer in the sequence
 *
 * TODO: parallelize this function
 */
// __global__ void kmerPosConcat(
//     uint32_t* d_compressedSeq,
//     uint32_t d_seqLen,
//     uint32_t kmerSize,
//     size_t* d_kmerPos) {

//     int tx = threadIdx.x;
//     int bx = blockIdx.x;

//     // HINT: Values below could be useful for parallelizing the code
//     //int bs = blockDim.x;
//     //int gs = gridDim.x;

//     uint32_t N = d_seqLen;
//     uint32_t k = kmerSize;

//     // Helps mask the non kmer bits from compressed sequence. E.g. for k=2,
//     // mask=0x1111 and for k=3, mask=0x111111
//     uint32_t mask = (1 << 2*k)-1;
//     size_t kmer = 0;

//     // HINT: the if statement below ensures only the first thread of the first
//     // block does all the computation. This statement might have to be removed
//     // during parallelization

//     if ((bx == 0) && (tx == 0)) {
//         for (uint32_t i = 0; i <= N-k; i++) {
//             uint32_t index = i/16;
//             uint32_t shift1 = 2*(i%16);
//             if (shift1 > 0) {
//                 uint32_t shift2 = 32-shift1;
//                 kmer = ((d_compressedSeq[index] >> shift1) | (d_compressedSeq[index+1] << shift2)) & mask;
//             } else {
//                 kmer = d_compressedSeq[index] & mask;
//             }

//             // Concatenate kmer value (first 32-bits) with its position (last
//             // 32-bits)
//             size_t kPosConcat = (kmer << 32) + i;
//             d_kmerPos[i] = kPosConcat;
//         } 
//     }
    
// }


__global__ void kmerPosConcat(
    uint32_t* d_compressedSeq,
    uint32_t d_seqLen,
    uint32_t kmerSize,
    size_t* d_kmerPos) {

    int tx = threadIdx.x;
    int bx = blockIdx.x;

    // HINT: Values below could be useful for parallelizing the code
    int bs = blockDim.x;
    int gs = gridDim.x;

    uint32_t N = d_seqLen;
    uint32_t k = kmerSize;

    // Helps mask the non kmer bits from compressed sequence. E.g. for k=2,
    // mask=0x1111 and for k=3, mask=0x111111
    uint32_t mask = (1 << 2*k)-1;
    size_t kmer = 0;

    size_t i = bx * bs + tx;
    size_t stride = bs * gs;
    
    for(; i<= N-k; i+=stride){
        uint32_t index = i/16;
        uint32_t shift1 = 2*(i%16);
        if (shift1 > 0) {
            uint32_t shift2 = 32-shift1;
            kmer = ((d_compressedSeq[index] >> shift1) | (d_compressedSeq[index+1] << shift2)) & mask;
        } else {
            kmer = d_compressedSeq[index] & mask;
        }

        // Concatenate kmer value (first 32-bits) with its position (last
        // 32-bits)
        size_t kPosConcat = (kmer << 32) + i;
        d_kmerPos[i] = kPosConcat;

    }   

    // if(i <= N-k){
    //     uint32_t index = i/16;
    //     uint32_t shift1 = 2*(i%16);
    //     if (shift1 > 0) {
    //         uint32_t shift2 = 32-shift1;
    //         kmer = ((d_compressedSeq[index] >> shift1) | (d_compressedSeq[index+1] << shift2)) & mask;
    //     } else {
    //         kmer = d_compressedSeq[index] & mask;
    //     }

    //     // Concatenate kmer value (first 32-bits) with its position (last
    //     // 32-bits)
    //     size_t kPosConcat = (kmer << 32) + i;
    //     d_kmerPos[i] = kPosConcat;
    // }
    
}


/**
 * Generates the kmerOffset array using the sorted kmerPos array consisting of
 * the kmer and positions. Requires iterating through the kmerPos array and
 * finding indexes where the kmer values change, depending on which the
 * kmerOffset values are determined.
 *
 * TODO: parallelize this function
 */

// __global__ void kmerOffsetFill(
//     uint32_t d_seqLen,
//     uint32_t kmerSize,
//     uint32_t numKmers,
//     uint32_t* d_kmerOffset,
//     size_t* d_kmerPos) {

//     int tx = threadIdx.x;
//     int bx = blockIdx.x;
//     // HINT: Values below could be useful for parallelizing the code
//     //int bs = blockDim.x;
//     //int gs = gridDim.x;

//     uint32_t N = d_seqLen;
//     uint32_t k = kmerSize;

//     size_t mask = ((size_t) 1 << 32)-1;
//     uint32_t kmer = 0;
//     uint32_t lastKmer = 0;

//     // HINT: the if statement below ensures only the first thread of the first
//     // block does all the computation. This statement might have to be removed
//     // during parallelization
//     if ((bx == 0) && (tx == 0)) {
//         for (uint32_t i = 0; i <= N-k; i++) {
//             kmer = (d_kmerPos[i] >> 32) & mask;
//             if (kmer != lastKmer) {
//                 for (auto j=lastKmer; j<kmer; j++) {
//                     d_kmerOffset[j] = i;
//                 }
//             }
//             lastKmer = kmer;
//         }

//         // For all kmers lexicographically larger than the lexicographically
//         // largest kmer in the sequence, set offset to N-k
//         // HINT: This loop can also be parallelized (e.g. using thread block
//         // that encounters position N-k)
//         for (auto j=lastKmer; j<numKmers; j++) {
//             d_kmerOffset[j] = N-k;
//         }
//     }
// }

__global__ void kmerOffsetFill(
    uint32_t d_seqLen,
    uint32_t kmerSize,
    uint32_t numKmers,
    uint32_t* d_kmerOffset,
    size_t* d_kmerPos) {

    int tx = threadIdx.x;
    int bx = blockIdx.x;
    // HINT: Values below could be useful for parallelizing the code
    int bs = blockDim.x;
    int gs = gridDim.x;

    uint32_t N = d_seqLen;
    uint32_t k = kmerSize;

    size_t mask = ((size_t) 1 << 32)-1;
    uint32_t kmer = 0;
    uint32_t lastKmer = 0;

    size_t tid = bx*bs + tx;
    uint32_t totalKmers = N - k + 1;
    uint32_t stride = bs * gs;

    for(size_t i = tid; i<totalKmers; i+=stride){
        kmer = (d_kmerPos[i] >> 32) & mask;
        if(i==0){
            
            for (uint32_t j = 0; j <= kmer; j++) {
                d_kmerOffset[j] = 0;
            }
        }else{
            lastKmer = (d_kmerPos[i-1] >> 32) & mask;
            if (kmer != lastKmer){    
                for (uint32_t j = lastKmer ; j<kmer; j++){
                    d_kmerOffset[j] = i;
                }
            }
        }
    }  
    if(totalKmers > 0){
        uint32_t last = (d_kmerPos[totalKmers-1] >> 32) & mask;

        for(int j = last+1+tid; j<numKmers; j+=stride){
            
            d_kmerOffset[j] = N - k;
        }   
    }
}



/**
 * Masks the first 32 bits of the elements in the kmerPos array
 *
 * TODO: parallelize this function
 */
// __global__ void kmerPosMask(
//     uint32_t d_seqLen,
//     uint32_t kmerSize,
//     size_t* d_kmerPos) {

//     int tx = threadIdx.x;
//     int bx = blockIdx.x;

//     // HINT: Values below could be useful for parallelizing the code
//     //int bs = blockDim.x;
//     //int gs = gridDim.x;

//     uint32_t N = d_seqLen;
//     uint32_t k = kmerSize;

//     size_t mask = ((size_t) 1 << 32)-1;
//     if ((bx == 0) && (tx == 0)) {
//         for (uint32_t i = 0; i <= N-k; i++) {
//             d_kmerPos[i] = d_kmerPos[i] & mask;
//         }
//     }
// }

__global__ void kmerPosMask(
    uint32_t d_seqLen,
    uint32_t kmerSize,
    size_t* d_kmerPos) {

    uint32_t N = d_seqLen;
    uint32_t k = kmerSize;

    size_t mask = (((size_t)1) << 32) - 1;

    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    for (; i <= N - k; i += stride) {
        d_kmerPos[i] &= mask;
    }
}


/**
 * Constructs seed table, consisting of kmerOffset and kmerPos arrrays
 * on the GPU.
*/
void GpuReadMapper::seedTableOnGpu (
    uint32_t* compressedSeq,
    uint32_t seqLen,

    uint32_t kmerSize,

    uint32_t* kmerOffset,
    size_t* kmerPos) {

    int numOfKmers = (seqLen - kmerSize) + 1;

    // TODO: make sure to appropriately set the values below
    int blockSize = 512; // i.e. number of GPU threads per thread block
    // int numBlocks = (numOfKmers + blockSize - 1)/blockSize; // i.e. number of thread blocks on the GPU
    int numBlocks = 1024;

    std::string berr = cudaGetErrorString(cudaGetLastError());
    if (berr != "no error") printf("ERROR: Before kernel %s!\n", berr.c_str());
    
    kmerPosConcat<<<numBlocks, blockSize>>>(compressedSeq, seqLen, kmerSize, kmerPos);

    std::string aerr = cudaGetErrorString(cudaGetLastError());
    if (aerr != "no error") printf("ERROR: After kernel %s!\n", aerr.c_str());
    // Parallel sort the kmerPos array on the GPU device using the thrust
    // library (https://thrust.github.io/)
    thrust::device_ptr<size_t> kmerPosPtr(kmerPos);
    thrust::sort(kmerPosPtr, kmerPosPtr+seqLen-kmerSize+1);

    uint32_t numKmers = pow(4, kmerSize);;
    kmerOffsetFill<<<numBlocks, blockSize>>>(seqLen, kmerSize, numKmers, kmerOffset, kmerPos);
    kmerPosMask<<<numBlocks, blockSize>>>(seqLen, kmerSize, kmerPos);

    // Wait for all computation on GPU device to finish. Needed to ensure
    // correct runtime profiling results for this function.
    cudaDeviceSynchronize();
}