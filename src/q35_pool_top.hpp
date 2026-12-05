// Selection set for the pinned libstdc++ partial_sort(score[a] > score[b]).
// Its min-heap keeps the right child on ties, including padded -inf scores.
// The selected order is irrelevant: QSA writes a mask in KV-cell order.
#pragma once

#ifdef __CUDACC__
#define Q35_POOL_HD __host__ __device__
#else
#define Q35_POOL_HD
#endif

namespace fnx::q35 {

Q35_POOL_HD inline void qsa_replace_heap(const float* score, int* heap, int size, int hole, int value) {
    const int start = hole;
    int child = 2 * hole + 2;
    while (child < size) {
        if (score[heap[child]] > score[heap[child - 1]]) --child;
        heap[hole] = heap[child];
        hole = child;
        child = 2 * hole + 2;
    }
    if (child == size) {
        heap[hole] = heap[child - 1];
        hole = child - 1;
    }
    while (hole > start) {
        const int parent = (hole - 1) / 2;
        if (!(score[heap[parent]] > score[value])) break;
        heap[hole] = heap[parent];
        hole = parent;
    }
    heap[hole] = value;
}

// Preconditions: 1 <= top <= count, finite scores or negative infinity.
Q35_POOL_HD inline void qsa_top_pools(const float* score, int count, int* heap, int top) {
    for (int i = 0; i < top; ++i) heap[i] = i;
    for (int i = top / 2 - 1; i >= 0; --i)
        qsa_replace_heap(score, heap, top, i, heap[i]);
    for (int i = top; i < count; ++i)
        if (score[i] > score[heap[0]]) qsa_replace_heap(score, heap, top, 0, i);
}

}  // namespace fnx::q35

#undef Q35_POOL_HD
