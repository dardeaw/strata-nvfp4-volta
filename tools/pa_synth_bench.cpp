// synthetic prompt-attention bench for V100: k8v4 (mode 3) or int8 (mode 1), random sorted selections
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)
using namespace strata::kernels;
int main(int argc, char** argv) {
    const int64_t p0 = argc > 1 ? std::atoll(argv[1]) : 16384;
    const int64_t T = argc > 2 ? std::atoll(argv[2]) : 4096;
    const int mode = argc > 3 ? std::atoi(argv[3]) : 3;
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    QsaShapes s = qsa_real_shapes();
    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
    const int64_t cells = p0 + T, HD = s.head_dim, KVH = s.n_head_kv, NH = s.n_head;
    const int64_t pages = (cells + s.page_size - 1) / s.page_size;
    std::printf("p0 %lld T %lld cap %lld mode %d heads %lld kv %lld page %lld\n", (long long) p0, (long long) T, (long long) cap, mode,
                (long long) NH, (long long) KVH, (long long) s.page_size);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int32_t> ids((size_t) (T * cap)), steps((size_t) (T * kStepCount));
    for (int64_t t = 0; t < T; ++t) {
        const int64_t n_kv = p0 + t + 1;
        const int64_t w = qsa_selection_width(n_kv, s);
        std::vector<int32_t> sel;
        if (n_kv <= w) { for (int64_t i = 0; i < n_kv; ++i) sel.push_back((int32_t) i); }
        else {   // blocks of idx_block cells: contiguous runs, biased to recent positions
            std::vector<int32_t> blk;
            const int64_t nb = n_kv / s.idx_block;
            std::vector<int32_t> all(nb);
            for (int64_t i = 0; i < nb; ++i) all[i] = (int32_t) i;
            std::shuffle(all.begin(), all.end(), rng);
            const int64_t want = s.idx_top_k;
            all.resize(std::min<int64_t>(want, nb));
            std::sort(all.begin(), all.end());
            for (int32_t b : all) for (int j = 0; j < s.idx_block; ++j) sel.push_back((int32_t) (b * s.idx_block + j));
            for (int64_t c = nb * s.idx_block; c < n_kv; ++c) sel.push_back((int32_t) c);
            if ((int64_t) sel.size() > w) sel.resize(w);
        }
        const int64_t wd = (int64_t) sel.size();
        for (int64_t i = 0; i < cap; ++i) ids[(size_t) (t * cap + i)] = i < wd ? sel[i] : 0;
        qsa_step_fill(steps.data() + t * kStepCount, p0 + t, s);
    }
    std::vector<float> q((size_t) (T * NH * HD));
    for (auto& x : q) x = nd(rng);
    const size_t rows = (size_t) (pages * KVH * s.page_size);
    std::vector<int8_t> kq(rows * HD), vq(rows * HD);
    std::uniform_int_distribution<int> u8(-127, 127);
    for (auto& x : kq) x = (int8_t) u8(rng);
    for (auto& x : vq) x = (int8_t) u8(rng);
    std::vector<uint8_t> v4(rows * (HD / 32) * 18);
    for (auto& x : v4) x = (uint8_t) u8(rng);
    for (size_t b = 0; b < rows * (HD / 32); ++b) { v4[b * 18] = 0x00; v4[b * 18 + 1] = 0x2c; }   // d = 0.0625-ish fp16
    const size_t sc_n = rows * (HD / 64);
    std::vector<uint16_t> ks(sc_n), vs(sc_n);
    for (size_t i = 0; i < sc_n; ++i) { ks[i] = 0x2000 + (uint16_t) (i % 512); vs[i] = 0x2000 + (uint16_t) ((i * 7) % 512); }
    std::vector<int32_t> pt((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) pt[(size_t) i] = (int32_t) i;
    float *dq, *dattn; int8_t *dk, *dv; uint8_t* dv4; uint16_t *dks, *dvs; int32_t *dids, *dsteps, *dpt;
    CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dattn, (size_t) (T * NH * HD) * 4));
    CK(cudaMalloc(&dk, kq.size())); CK(cudaMalloc(&dv, vq.size())); CK(cudaMalloc(&dv4, v4.size()));
    CK(cudaMalloc(&dks, sc_n * 2)); CK(cudaMalloc(&dvs, sc_n * 2));
    CK(cudaMalloc(&dids, ids.size() * 4)); CK(cudaMalloc(&dsteps, steps.size() * 4)); CK(cudaMalloc(&dpt, pt.size() * 4));
    CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, kq.data(), kq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, vq.data(), vq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv4, v4.data(), v4.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dks, ks.data(), sc_n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dvs, vs.data(), sc_n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsteps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dpt, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
    QsaAttnPools pools;
    pools.k_q = dk; pools.k_scale = dks; pools.page_table = dpt;
    if (mode == 3) pools.v_q4 = dv4; else { pools.v_q = dv; pools.v_scale = dvs; }
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < reps + 1; ++r) {
        CK(cudaEventRecord(e0, st));
        if (!qsa_prompt_attn_batch(dq, pools, dids, dsteps, cap, s, dattn, T, st)) { std::fprintf(stderr, "declined\n"); return 1; }
        CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
        float t = 0; CK(cudaEventElapsedTime(&t, e0, e1)); if (r > 0) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    std::vector<float> out((size_t) (T * NH * HD));
    CK(cudaMemcpy(out.data(), dattn, out.size() * 4, cudaMemcpyDeviceToHost));
    double ss = 0; for (float x : out) ss += (double) x * x;
    std::printf("median %.3f ms (min %.3f): %.2f us per query (both kv heads), rms %.6g\n", ms[ms.size() / 2], ms[0],
                ms[ms.size() / 2] * 1000.0 / T, std::sqrt(ss / out.size()));
    if (const char* rf = std::getenv("PA_REF")) {
        std::vector<float> ref(out.size());
        if (std::FILE* g = std::fopen(rf, "rb")) {
            size_t got = std::fread(ref.data(), 4, ref.size(), g); std::fclose(g);
            if (got == ref.size()) {
                double e2 = 0, r2 = 0, worst = 0;
                for (size_t i = 0; i < out.size(); ++i) { double d = (double) out[i] - ref[i]; e2 += d * d; r2 += (double) ref[i] * ref[i]; worst = std::max(worst, std::fabs(d)); }
                std::printf("vs ref: rel RMS %.3e worst %.3e\n", std::sqrt(e2 / std::max(r2, 1e-30)), worst);
            }
        }
    }
    if (const char* o = std::getenv("PA_OUT")) { if (std::FILE* g = std::fopen(o, "wb")) { std::fwrite(out.data(), 4, out.size(), g); std::fclose(g); } }
    return 0;
}
