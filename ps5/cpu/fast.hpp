#pragma once
#include <cmath>
#include <vector>
#include <cstdint>
#include <algorithm>
#ifndef STRATA_BITS
#define STRATA_BITS 32
#endif
#ifndef STRATA_THREADS
#define STRATA_THREADS 1
#endif
#if STRATA_THREADS > 1
#include <thread>
#include <mutex>
#include <condition_variable>
#endif
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define STRATA_SIMD 1
#endif
namespace fast {
static_assert(STRATA_BITS==32 || STRATA_BITS==8 || STRATA_BITS==4);
static_assert(STRATA_THREADS>=1 && STRATA_THREADS<=16);
struct Matrix {
    std::vector<float> f;
    std::vector<uint8_t> q;
    void pack(const float *p, size_t n) {
#if STRATA_BITS == 32
        f.assign(p,p+n);
#else
        constexpr int limit=STRATA_BITS==8?127:7;
        f.resize(n/32); q.resize(n*STRATA_BITS/8);
        for(size_t i=0;i<n;i+=32) {
            float peak=0;
            for(int j=0;j<32;j++) peak=std::max(peak,std::abs(p[i+j]));
            float scale=f[i/32]=peak/limit;
            for(int j=0;j<32;j++) {
                int v=scale ? int(std::round(p[i+j]/scale)) : 0;
#if STRATA_BITS == 8
                q[i+j]=uint8_t(v);
#else
                q[i/2+j%16]|=uint8_t((v+8)<<(j>=16?4:0));
#endif
            }
        }
#endif
    }
    float get(size_t i) const {
#if STRATA_BITS == 32
        return f[i];
#elif STRATA_BITS == 8
        return f[i/32]*int8_t(q[i]);
#else
        return f[i/32]*(int((q[i/32*16+i%16]>>(i%32>=16?4:0))&15)-8);
#endif
    }
    // All SmolLM2 projection widths are multiples of 32.
    float dot(size_t off,const float *x,size_t n) const {
#ifdef STRATA_SIMD
        __m256 a[4]={};
        for(size_t i=0;i<n;i+=32) {
#if STRATA_BITS != 32
            auto scale=_mm256_set1_ps(f[(off+i)/32]);
#endif
            for(int j=0;j<4;j++) {
                size_t k=off+i+j*8;
#if STRATA_BITS == 32
                auto w=_mm256_loadu_ps(f.data()+k);
#else
#if STRATA_BITS == 8
                auto b=_mm_loadl_epi64((const __m128i*)(q.data()+k));
#else
                auto b=_mm_loadl_epi64((const __m128i*)(q.data()+(off+i)/2+k%16));
                if(j>=2) b=_mm_srli_epi16(b,4);
                b=_mm_sub_epi8(_mm_and_si128(b,_mm_set1_epi8(15)),_mm_set1_epi8(8));
#endif
                auto w=_mm256_mul_ps(scale,_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)));
#endif
                a[j]=_mm256_fmadd_ps(w,_mm256_loadu_ps(x+i+j*8),a[j]);
            }
        }
        auto v=_mm256_add_ps(_mm256_add_ps(a[0],a[1]),_mm256_add_ps(a[2],a[3]));
        auto u=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));
        u=_mm_hadd_ps(u,u); return _mm_cvtss_f32(_mm_hadd_ps(u,u));
#else
        float sum=0; for(size_t i=0;i<n;i++) sum+=get(off+i)*x[i]; return sum;
#endif
    }
};
class Pool {
    const Matrix *m; const float *x; float *y; size_t rows,cols;
    void run(size_t id) {
        for(size_t i=rows*id/STRATA_THREADS;i<rows*(id+1)/STRATA_THREADS;i++)
            y[i]=m->dot(i*cols,x,cols);
    }
#if STRATA_THREADS > 1
    std::mutex mu; std::condition_variable start,done;
    size_t epoch=0,left=0; bool stop=false;
    std::vector<std::thread> workers;
    void worker(size_t id) {
        size_t seen=0; std::unique_lock<std::mutex> lock(mu);
        for(;;) {
            start.wait(lock,[&]{return stop || seen!=epoch;});
            if(stop) return;
            seen=epoch; lock.unlock(); run(id); lock.lock();
            if(!--left) done.notify_one();
        }
    }
    void close() {
        {std::lock_guard<std::mutex> lock(mu); stop=true;}
        start.notify_all(); for(auto &t:workers) t.join();
    }
public:
    Pool() {
        try { for(int i=1;i<STRATA_THREADS;i++) workers.emplace_back(&Pool::worker,this,i); }
        catch(...) { close(); throw; }
    }
    ~Pool(){close();}
#endif
public:
    void operator()(const Matrix &w,const float *in,float *out,size_t r,size_t c) {
#if STRATA_THREADS > 1
        std::unique_lock<std::mutex> lock(mu);
#endif
        m=&w; x=in; y=out; rows=r; cols=c;
#if STRATA_THREADS > 1
        left=workers.size(); ++epoch; lock.unlock(); start.notify_all();
#endif
        run(0);
#if STRATA_THREADS > 1
        lock.lock(); done.wait(lock,[&]{return !left;});
#endif
    }
    // Batch API no-ops: the CPU pool computes synchronously, so begin/flush
    // exist only to keep the shared decode.cpp source compiling for both backends.
    void begin() {}
    void flush() {}
};
}
