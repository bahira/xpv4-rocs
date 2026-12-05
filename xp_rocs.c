#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}

#include <float.h>
#ifndef N_TOK
#define N_TOK (1u << 20)
#endif
#define N_PAGES (N_TOK / PAGE_SZ)
#define N_CHUNKS (N_TOK / CHUNK_SZ)
static inline float fp32_dot_64(const float *a, const float *b){ return dot64_fp32(a,b); }
static inline int32_t dot_i16_i8_64(const int16_t *q, const int8_t *k){
    return avx2_i8_dot(_mm256_loadu_si256((const __m256i*)q), _mm256_loadu_si256((const __m256i*)(q+16)),
                       _mm256_loadu_si256((const __m256i*)(q+32)), _mm256_loadu_si256((const __m256i*)(q+48)), k); }
static inline int32_t ub_box_dot_64(const int16_t *q, const int8_t *neg, const int8_t *L, const int8_t *U){
    __m256i q0=_mm256_loadu_si256((const __m256i*)q), q1=_mm256_loadu_si256((const __m256i*)(q+16));
    __m256i q2=_mm256_loadu_si256((const __m256i*)(q+32)), q3=_mm256_loadu_si256((const __m256i*)(q+48));
    __m256i n0=_mm256_loadu_si256((const __m256i*)neg), n1=_mm256_loadu_si256((const __m256i*)(neg+32));
    return avx2_box_ub_dot(q0,q1,q2,q3,n0,n1,L,U); }

typedef struct {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t mu_q[D_DIM];
    float  scale;
    float  s_mu;
    float  radius;
    float  pad[13];
} RocsPage;

typedef struct {
    int8_t L_q[D_DIM];
    int8_t U_q[D_DIM];
    int8_t mu_q[D_DIM];
    float  scale;
    float  s_mu;
    float  radius;
} __attribute__((aligned(64))) RocsChunk;

typedef struct {
    float q_f32[D_DIM];
    int16_t q_i16[D_DIM];
    int8_t neg_mask[D_DIM];
    float q_s;
    float eps_Q1;
    float q_norm2;
} RocsQuery;

static void prepare_rq(RocsQuery *qq, const float *q) {
    float q_max = 0.0f, norm2_sq = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        qq->q_f32[d] = q[d];
        if (fabsf(q[d]) > q_max) q_max = fabsf(q[d]);
        norm2_sq += q[d] * q[d];
    }
    qq->q_s = (q_max > 0.0f) ? (q_max / 32767.0f) * (1.0f + 1e-6f) : 1.0f;
    qq->q_norm2 = sqrtf(norm2_sq) * (1.0f + 1e-6f);
    float eps = 0.0f;
    for (int d = 0; d < D_DIM; d++) {
        long v = lrintf(q[d] / qq->q_s);
        if (v > 32767) v = 32767;
        if (v < -32767) v = -32767;
        qq->q_i16[d] = (int16_t)v;
        qq->neg_mask[d] = (v < 0) ? (int8_t)-1 : (int8_t)0;
        eps += fabsf(q[d] - (float)v * qq->q_s);
    }
    qq->eps_Q1 = eps * (1.0f + 1e-6f);
}

static inline float eval_ub(const RocsQuery *qq, const int8_t *L_q, const int8_t *U_q, float sc,
                            const int8_t *mu_q, float s_mu, float radius) {
    float ub_box = (float)ub_box_dot_64(qq->q_i16, qq->neg_mask, L_q, U_q) * qq->q_s * sc + 127.0f * qq->eps_Q1 * sc;
    float ub_ball = (float)dot_i16_i8_64(qq->q_i16, mu_q) * qq->q_s * s_mu + 127.0f * qq->eps_Q1 * s_mu + qq->q_norm2 * radius;
    return (ub_box < ub_ball) ? ub_box : ub_ball;
}

static void build_rocs_index(const float *K_all, RocsPage *pages, RocsChunk *chunks) {
    #pragma omp parallel for schedule(static)
    for (uint32_t g = 0; g < N_CHUNKS; g++) {
        RocsChunk *ck = &chunks[g];
        float kmin[D_DIM], kmax[D_DIM], mean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { kmin[d] = FLT_MAX; kmax[d] = -FLT_MAX; }
        float amax = 0.0f;
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const float *k = K_all + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < kmin[d]) kmin[d] = k[d];
                if (k[d] > kmax[d]) kmax[d] = k[d];
                if (fabsf(k[d]) > amax) amax = fabsf(k[d]);
                mean[d] += k[d];
            }
        }
        ck->scale = (amax > 0.0f) ? (amax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        float mmax = 0.0f;
        for (int d = 0; d < D_DIM; d++) {
            long lq = (long)floorf(kmin[d] / ck->scale), uq = (long)ceilf(kmax[d] / ck->scale);
            ck->L_q[d] = (int8_t)(lq < -127 ? -127 : (lq > 127 ? 127 : lq));
            ck->U_q[d] = (int8_t)(uq > 127 ? 127 : (uq < -127 ? -127 : uq));
            mean[d] *= (1.0f / CHUNK_SZ);
            if (fabsf(mean[d]) > mmax) mmax = fabsf(mean[d]);
        }
        ck->s_mu = (mmax > 0.0f) ? (mmax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long v = lrintf(mean[d] / ck->s_mu);
            ck->mu_q[d] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
        float r2 = 0.0f;
        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
            const float *k = K_all + ((size_t)g * CHUNK_SZ + i) * D_DIM;
            float d2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float df = k[d] - (float)ck->mu_q[d] * ck->s_mu; d2 += df * df; }
            if (d2 > r2) r2 = d2;
        }
        ck->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
    #pragma omp parallel for schedule(static)
    for (uint32_t p = 0; p < N_PAGES; p++) {
        RocsPage *pg = &pages[p];
        float kmin[D_DIM], kmax[D_DIM], mean[D_DIM] = {0};
        for (int d = 0; d < D_DIM; d++) { kmin[d] = FLT_MAX; kmax[d] = -FLT_MAX; }
        float amax = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = K_all + ((size_t)p * PAGE_SZ + i) * D_DIM;
            for (int d = 0; d < D_DIM; d++) {
                if (k[d] < kmin[d]) kmin[d] = k[d];
                if (k[d] > kmax[d]) kmax[d] = k[d];
                if (fabsf(k[d]) > amax) amax = fabsf(k[d]);
                mean[d] += k[d];
            }
        }
        pg->scale = (amax > 0.0f) ? (amax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        float mmax = 0.0f;
        for (int d = 0; d < D_DIM; d++) {
            long lq = (long)floorf(kmin[d] / pg->scale), uq = (long)ceilf(kmax[d] / pg->scale);
            pg->L_q[d] = (int8_t)(lq < -127 ? -127 : (lq > 127 ? 127 : lq));
            pg->U_q[d] = (int8_t)(uq > 127 ? 127 : (uq < -127 ? -127 : uq));
            mean[d] *= (1.0f / PAGE_SZ);
            if (fabsf(mean[d]) > mmax) mmax = fabsf(mean[d]);
        }
        pg->s_mu = (mmax > 0.0f) ? (mmax / 127.0f) * (1.0f + 1e-6f) : 1.0f;
        for (int d = 0; d < D_DIM; d++) {
            long v = lrintf(mean[d] / pg->s_mu);
            pg->mu_q[d] = (int8_t)(v > 127 ? 127 : (v < -127 ? -127 : v));
        }
        float r2 = 0.0f;
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            const float *k = K_all + ((size_t)p * PAGE_SZ + i) * D_DIM;
            float d2 = 0.0f;
            for (int d = 0; d < D_DIM; d++) { float df = k[d] - (float)pg->mu_q[d] * pg->s_mu; d2 += df * df; }
            if (d2 > r2) r2 = d2;
        }
        pg->radius = sqrtf(r2) * (1.0f + 1e-6f);
    }
}

static inline float rocs_tanimoto(const float *q63, float q_n2sq, const float *k) {
    double dot = 0.0;
    for (int d = 0; d < 63; d++) dot += (double)q63[d] * k[d];
    double kn2 = -(double)k[63];
    double denom = (double)q_n2sq + kn2 - dot;
    return (denom > 1e-9) ? (float)(dot / denom) : 0.0f;
}

typedef struct { float score; uint32_t page; } PageCand;

static void xeno_rocs_batch(
    int B, const float *Q_batch,
    const float *K_all, const RocsPage *pages, const RocsChunk *chunks,
    float *out_tau, uint32_t *out_arg, int *out_iters, uint64_t *out_ck_opened)
{
    float q_n2sq[16], tau[16];
    uint32_t best_id[16];
    uint32_t active_q = (1u << B) - 1u;

    RocsQuery warm_q[16];
    for (int b = 0; b < B; b++) {
        float n2 = 0.0f;
        for (int d = 0; d < 63; d++) n2 += Q_batch[b * 63 + d] * Q_batch[b * 63 + d];
        q_n2sq[b] = n2;
        float qt[D_DIM];
        memcpy(qt, Q_batch + b * 63, 63 * sizeof(float));
        qt[63] = 0.5f;
        prepare_rq(&warm_q[b], qt);
        tau[b] = 0.0f; best_id[b] = 0;
    }

    PageCand top8[16][8];
    for (int b = 0; b < B; b++)
        for (int k = 0; k < 8; k++) { top8[b][k].score = -FLT_MAX; top8[b][k].page = 0; }

    for (uint32_t p = 0; p < N_PAGES; p++) {
        const RocsPage *pg = &pages[p];
        for (int b = 0; b < B; b++) {
            float ub = eval_ub(&warm_q[b], pg->L_q, pg->U_q, pg->scale, pg->mu_q, pg->s_mu, pg->radius);
            if (ub > top8[b][7].score) {
                int pos = 7;
                while (pos > 0 && ub > top8[b][pos - 1].score) { top8[b][pos] = top8[b][pos - 1]; pos--; }
                top8[b][pos].score = ub; top8[b][pos].page = p;
            }
        }
    }
    for (int b = 0; b < B; b++) {
        for (int k = 0; k < 8; k++) {
            uint32_t base = top8[b][k].page * PAGE_SZ;
            for (uint32_t i = 0; i < PAGE_SZ; i++) {
                float tv = rocs_tanimoto(Q_batch + b * 63, q_n2sq[b], K_all + (size_t)(base + i) * D_DIM);
                if (tv > tau[b]) { tau[b] = tv; best_id[b] = base + i; }
            }
        }
    }

    int iters = 0;
    uint64_t total_ck = 0;
    while (active_q && iters < 10) {
        iters++;
        RocsQuery rq[16];
        float best_f[16];
        uint32_t round_id[16];
        for (int b = 0; b < B; b++) {
            float qt[D_DIM];
            float c1 = 1.0f + tau[b];
            for (int d = 0; d < 63; d++) qt[d] = c1 * Q_batch[b * 63 + d];
            qt[63] = tau[b];
            prepare_rq(&rq[b], qt);
            best_f[b] = tau[b] * q_n2sq[b];
            round_id[b] = best_id[b];
        }

        #pragma omp parallel reduction(+:total_ck)
        {
            float t_f[16]; uint32_t t_id[16];
            for (int b = 0; b < B; b++) { t_f[b] = best_f[b]; t_id[b] = best_id[b]; }

            #pragma omp for schedule(dynamic, 16)
            for (uint32_t p = 0; p < N_PAGES; p++) {
                const RocsPage *pg = &pages[p];
                uint32_t mp = 0, rem = active_q;
                while (rem) {
                    int b = __builtin_ctz(rem); rem &= (rem - 1);
                    float ub = eval_ub(&rq[b], pg->L_q, pg->U_q, pg->scale, pg->mu_q, pg->s_mu, pg->radius);
                    if (ub > t_f[b] + 1e-5f) mp |= (1u << b);
                }
                if (!mp) continue;

                for (uint32_t cr = 0; cr < 16; cr++) {
                    uint32_t g = p * 16 + cr;
                    const RocsChunk *ck = &chunks[g];
                    uint32_t mc = mp;
                    while (mc) {
                        int b = __builtin_ctz(mc); mc &= (mc - 1);
                        float ubc = eval_ub(&rq[b], ck->L_q, ck->U_q, ck->scale, ck->mu_q, ck->s_mu, ck->radius);
                        if (ubc <= t_f[b] + 1e-5f) continue;
                        total_ck++;
                        uint32_t base = g * CHUNK_SZ;
                        for (uint32_t i = 0; i < CHUNK_SZ; i++) {
                            uint32_t tok = base + i;
                            float fv = fp32_dot_64(rq[b].q_f32, K_all + (size_t)tok * D_DIM);
                            if (fv > t_f[b]) { t_f[b] = fv; t_id[b] = tok; }
                        }
                    }
                }
            }
            #pragma omp critical
            {
                for (int b = 0; b < B; b++) {
                    if (t_f[b] > best_f[b]) { best_f[b] = t_f[b]; round_id[b] = t_id[b]; }
                }
            }
        }

        uint32_t next_active = 0;
        for (int b = 0; b < B; b++) {
            if (!(active_q & (1u << b))) continue;
            float new_t = rocs_tanimoto(Q_batch + b * 63, q_n2sq[b], K_all + (size_t)round_id[b] * D_DIM);
            if (new_t > tau[b] + 1e-5f) {
                tau[b] = new_t;
                best_id[b] = round_id[b];
                next_active |= (1u << b);
            }
        }
        active_q = next_active;
    }

    for (int b = 0; b < B; b++) { out_tau[b] = tau[b]; out_arg[b] = best_id[b]; }
    *out_iters = iters;
    *out_ck_opened = total_ck;
}

static uint32_t rng_s = 0x5150ABCDu;
static float randf01(void) {
    rng_s = rng_s * 1664525u + 1013904223u;
    return (float)(rng_s >> 8) / 16777216.0f;
}

int main(void) {
    float *K_all = aligned_alloc64((size_t)N_TOK * D_DIM * sizeof(float));
    RocsPage *pages = aligned_alloc64((size_t)N_PAGES * sizeof(RocsPage));
    RocsChunk *chunks = aligned_alloc64((size_t)N_CHUNKS * sizeof(RocsChunk));

    for (uint32_t p = 0; p < N_PAGES; p++) {
        float scaf[63];
        for (int d = 0; d < 63; d++) {
            float u = randf01();
            scaf[d] = (u > 0.65f) ? (u * 1.5f) : (u * 0.15f);
        }
        for (uint32_t i = 0; i < PAGE_SZ; i++) {
            float *k = K_all + ((size_t)p * PAGE_SZ + i) * D_DIM;
            float n2 = 0.0f;
            for (int d = 0; d < 63; d++) {
                k[d] = fmaxf(0.0f, scaf[d] + (randf01() - 0.5f) * 0.08f);
                n2 += k[d] * k[d];
            }
            k[63] = -n2;
        }
    }

    float Q_batch[8 * 63];
    for (int b = 0; b < 8; b++) {
        uint32_t tid = 5000u + b * 121007u;
        const float *kt = K_all + (size_t)tid * D_DIM;
        for (int d = 0; d < 63; d++) Q_batch[b * 63 + d] = fmaxf(0.0f, kt[d] + (randf01() - 0.5f) * 0.03f);
    }

    double tb = now_ms();
    build_rocs_index(K_all, pages, chunks);
    printf("XENO-ROCS Build (1,048,576 3D Ligand Conformers, 63D Pocket Field): %.2f ms\n", now_ms() - tb);

    float xp_t[8]; uint32_t xp_id[8]; int iters = 0; uint64_t ck = 0;
    xeno_rocs_batch(8, Q_batch, K_all, pages, chunks, xp_t, xp_id, &iters, &ck);

    double min_ms = 1e9, sum_ms = 0.0;
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        xeno_rocs_batch(8, Q_batch, K_all, pages, chunks, xp_t, xp_id, &iters, &ck);
        double dt = now_ms() - t0;
        if (dt < min_ms) min_ms = dt;
        sum_ms += dt;
    }

    float bf_t[8]; uint32_t bf_id[8];
    double t_bf = now_ms();
    for (int b = 0; b < 8; b++) {
        float qn2 = 0.0f;
        for (int d = 0; d < 63; d++) qn2 += Q_batch[b * 63 + d] * Q_batch[b * 63 + d];
        float bt = -1.0f; uint32_t bi = 0;
        #pragma omp parallel
        {
            float lt = -1.0f; uint32_t li = 0;
            #pragma omp for schedule(static)
            for (uint32_t t = 0; t < N_TOK; t++) {
                float tv = rocs_tanimoto(Q_batch + b * 63, qn2, K_all + (size_t)t * D_DIM);
                if (tv > lt) { lt = tv; li = t; }
            }
            #pragma omp critical
            { if (lt > bt) { bt = lt; bi = li; } }
        }
        bf_t[b] = bt; bf_id[b] = bi;
    }
    double dt_bf = now_ms() - t_bf;

    int exact = 0;
    for (int b = 0; b < 8; b++) if (fabsf(xp_t[b] - bf_t[b]) < 1e-4f) exact++;
    printf("[B=8 ROCS-Tanimoto 1M] XPv4-Dinkelbach: min=%.3f ms avg=%.3f ms (%d iters, ck=%llu/%llu=%.4f%%) | BF: %.2f ms -> %.1fx | Exact=%d/8 (Tanimoto[0]=%.5f vs %.5f, id=%u/%u)\n",
           min_ms, sum_ms / 5.0, iters, (unsigned long long)ck, (8ULL * N_CHUNKS),
           100.0 * ck / (double)(8ULL * N_CHUNKS), dt_bf, dt_bf / min_ms, exact, xp_t[0], bf_t[0], xp_id[0], bf_id[0]);

    free(K_all); free(pages); free(chunks);
    return (exact == 8) ? 0 : 1;
}
