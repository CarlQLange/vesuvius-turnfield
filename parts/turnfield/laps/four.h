// Four numbers at a time, on any processor: the handful of SSE and FMA calls trace.cpp uses, written with the compiler's own vectors where the machine lacks them.
#pragma once
#if defined(__FMA__) && defined(__SSE4_1__)
#include <immintrin.h>
#else
#include <cmath>
#include <cstdint>
#include <cstring>
typedef float __m128 __attribute__((vector_size(16)));
typedef int32_t __m128i __attribute__((vector_size(16)));
#define _mm_add_ps four_add
#define _mm_sub_ps four_sub
#define _mm_mul_ps four_mul
#define _mm_div_ps four_div
#define _mm_and_ps four_and
#define _mm_cmpge_ps four_ge
#define _mm_cmple_ps four_le
#define _mm_cmpgt_epi32 four_gt
#define _mm_fmadd_ps four_fma
#define _mm_set1_ps four_all
#define _mm_set1_epi32 four_whole
#define _mm_setzero_ps() four_all(0)
#define _mm_loadu_ps four_load
#define _mm_storeu_ps four_store
#define _mm_store_ps four_store
#define _mm_store_si128(p, v) four_keep(p, v)
#define _mm_castsi128_ps(v) ((__m128)(v))
#define _mm_cvtsi32_si128(x) (__m128i{(int32_t)(x), 0, 0, 0})
#define _mm_cvtepu8_epi32 four_bytes
#define _mm_cvtps_epi32 four_round
#define _mm_movemask_ps four_signs
static inline __m128 four_add(__m128 a, __m128 b) { return a + b; }
static inline __m128 four_sub(__m128 a, __m128 b) { return a - b; }
static inline __m128 four_mul(__m128 a, __m128 b) { return a * b; }
static inline __m128 four_div(__m128 a, __m128 b) { return a / b; }
static inline __m128 four_fma(__m128 a, __m128 b, __m128 c) { return a * b + c; }
static inline __m128 four_and(__m128 a, __m128 b) { return (__m128)((__m128i)a & (__m128i)b); }
static inline __m128 four_ge(__m128 a, __m128 b) { return (__m128)(__m128i)(a >= b); }
static inline __m128 four_le(__m128 a, __m128 b) { return (__m128)(__m128i)(a <= b); }
static inline __m128i four_gt(__m128i a, __m128i b) { return (__m128i)(a > b); }
static inline __m128 four_all(float x) { return __m128{x, x, x, x}; }
static inline __m128i four_whole(int32_t x) { return __m128i{x, x, x, x}; }
static inline __m128 four_load(const float *p) { __m128 v; memcpy(&v, p, 16); return v; }
static inline void four_store(float *p, __m128 v) { memcpy(p, &v, 16); }
static inline void four_keep(void *p, __m128i v) { memcpy(p, &v, 16); }
static inline __m128i four_bytes(__m128i v) { uint8_t b[4]; memcpy(b, &v, 4); return __m128i{b[0], b[1], b[2], b[3]}; }
static inline __m128i four_round(__m128 v) { return __m128i{(int32_t)lrintf(v[0]), (int32_t)lrintf(v[1]), (int32_t)lrintf(v[2]), (int32_t)lrintf(v[3])}; }
static inline int four_signs(__m128 v) { __m128i s = (__m128i)v; return (s[0] < 0) | (s[1] < 0) << 1 | (s[2] < 0) << 2 | (s[3] < 0) << 3; }
#endif
