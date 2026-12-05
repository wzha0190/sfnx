// The pinned ggml argsort uses libstdc++ std::sort with no tiebreak.
// Keep its partition and small-range insertion order for equal router scores.
#pragma once

#include "q35_pool_top.hpp"
#include "q35_shape.hpp"

#ifdef __CUDACC__
#define Q35_SORT_HD __host__ __device__
#else
#define Q35_SORT_HD
#endif

namespace fnx::q35 {

Q35_SORT_HD inline void swap_route(int& a, int& b) {
    const int t = a;
    a = b;
    b = t;
}

Q35_SORT_HD inline int* router_partition(const float* score, int* begin, int* end) {
    const int a = begin[1], b = begin[(end - begin) / 2], c = end[-1];
    const float sa = score[a], sb = score[b], sc = score[c];
    int* median;
    if (sa > sb) {
        median = sb > sc ? begin + (end - begin) / 2 : sa > sc ? end - 1 : begin + 1;
    } else {
        median = sa > sc ? begin + 1 : sb > sc ? end - 1 : begin + (end - begin) / 2;
    }
    swap_route(*begin, *median);
    const float pivot = score[*begin];
    int* lo = begin + 1, *hi = end;
    for (;;) {
        while (score[*lo] > pivot) ++lo;
        do { --hi; } while (pivot > score[*hi]);
        if (lo >= hi) return lo;
        swap_route(*lo++, *hi);
    }
}

Q35_SORT_HD inline void router_top(const float* score, int* ids) {
    constexpr int small = 16, depth_limit = 16;  // 2 * floor(log2(256))
    static_assert(experts == 256);
    for (int i = 0; i < experts; ++i) ids[i] = i;
    // Finish partition leaves from left to right. Partitions entirely to
    // the right of the requested prefix cannot affect the final insertion
    // pass, which moves only strictly greater scores.
    struct Range { int first; int last; int depth; };
    Range stack[depth_limit + 1] = {{0, experts, depth_limit}};
    int used = 1, sorted_end = 0;
    while (used != 0) {
        Range range = stack[--used];
        int* first = ids + range.first;
        int* last = ids + range.last;
        while (last - first > small && range.depth != 0) {
            --range.depth;
            int* cut = router_partition(score, first, last);
            if (cut < ids + top_experts)
                stack[used++] = {int(cut - ids), int(last - ids), range.depth};
            last = cut;
        }
        if (last - first > small) {
            const int n = int(last - first);
            for (int i = n / 2 - 1; i >= 0; --i)
                qsa_replace_heap(score, first, n, i, first[i]);
            for (int i = n - 1; i > 0; --i) {
                const int value = first[i];
                first[i] = first[0];
                qsa_replace_heap(score, first, i, 0, value);
            }
        }
        sorted_end = int(last - ids);
    }
    for (int i = 1; i < sorted_end; ++i) {
        const int value = ids[i];
        int j = i;
        while (j && score[value] > score[ids[j - 1]]) {
            ids[j] = ids[j - 1];
            --j;
        }
        ids[j] = value;
    }
}

}  // namespace fnx::q35

#undef Q35_SORT_HD
