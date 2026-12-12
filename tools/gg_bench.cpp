// timing bench for gemm_iq_f16_grouped (NVFP4 ty=40): E experts x M rows each; gate/up (K2048,n1024) and down (K512,n2048)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "strata/kernels/iq_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e) { std::fprintf(stderr, "CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)
struct Block { uint8_t d[4]; uint8_t qs[32]; };
int main(int argc, char** argv) {
    const int E = argc > 1 ? std::atoi(argv[1]) : 64;
    const int M = argc > 2 ? std::atoi(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    struct Cfg { const char* name; int K, N, tail; } cfgs[2] = {{"gate/up", 2048, 1024, -1}, {"down", 512, 2048, 2}};
    std::mt19937 rng(5);
    for (auto& c : cfgs) {
        const size_t row_bytes = (size_t) (c.K / 64) * sizeof(Block), eb = (size_t) c.N * row_bytes;
        std::vector<uint8_t> W((size_t) E * eb);
        for (auto& x : W) x = (uint8_t) rng();
        Block* b = (Block*) W.data();
        for (size_t i = 0; i < (size_t) E * c.N * (c.K / 64); ++i) for (int s = 0; s < 4; ++s) b[i].d[s] = (uint8_t) (0x20 + rng() % 0x40);
        const int rows = E * M;
        std::vector<__half> X((size_t) rows * c.K);
        for (auto& x : X) x = __float2half(((int) (rng() % 2000) - 1000) / 1000.0f);
        std::vector<int32_t> bounds(E + 1);
        for (int e = 0; e <= E; ++e) bounds[e] = e * M;
        std::vector<float> tails(E * 4, 1.0f);
        uint8_t* dW; __half* dX; float* dY; int32_t* db; float* dt;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dX, X.size() * 2)); CK(cudaMalloc(&dY, (size_t) rows * c.N * 4));
        CK(cudaMalloc(&db, bounds.size() * 4)); CK(cudaMalloc(&dt, tails.size() * 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dX, X.data(), X.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(db, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dt, tails.data(), tails.size() * 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::vector<float> ms;
        for (int r = 0; r < reps + 1; ++r) {
            cudaEventRecord(e0, 0);
            if (!strata::kernels::gemm_iq_f16_grouped(40, dW, eb, c.N, c.K, dX, c.K, db, E, M, dY, c.N, nullptr, dt, c.tail)) { std::fprintf(stderr, "launch failed\n"); return 1; }
            cudaEventRecord(e1, 0); { cudaError_t ee = cudaEventSynchronize(e1); if (ee) { std::fprintf(stderr, "kernel error: %s\n", cudaGetErrorString(ee)); return 1; } }
            float t; cudaEventElapsedTime(&t, e0, e1); if (r) ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const double flop = 2.0 * rows * (double) c.N * c.K;
        std::vector<float> Y((size_t) rows * c.N);
        CK(cudaMemcpy(Y.data(), dY, Y.size() * 4, cudaMemcpyDeviceToHost));
        double s = 0; size_t nn = 0, fn = (size_t)-1; for (size_t i = 0; i < Y.size(); ++i) { if (!std::isfinite(Y[i])) { if (!nn) fn = i; ++nn; } else s += (double) Y[i] * Y[i]; } if (nn) std::printf("   non-finite %zu, first at row %zu col %zu\n", nn, fn / c.N, fn % c.N);
        std::printf("%-8s E=%d M=%d: median %.3f ms  %.1f TFLOP/s  (rms %.4g)\n", c.name, E, M, ms[ms.size() / 2], flop / (ms[ms.size() / 2] * 1e-3) / 1e12, std::sqrt(s / Y.size()));
        if (const char* o = std::getenv("GG_OUT")) { char fn[256]; std::snprintf(fn, sizeof fn, "%s.%s", o, c.tail < 0 ? "gu" : "d"); if (FILE* f = std::fopen(fn, "wb")) { std::fwrite(Y.data(), 4, Y.size(), f); std::fclose(f); } }
        if (const char* o = std::getenv("GG_REF")) {
            char fn[256]; std::snprintf(fn, sizeof fn, "%s.%s", o, c.tail < 0 ? "gu" : "d");
            std::vector<float> R(Y.size());
            if (FILE* f = std::fopen(fn, "rb")) { size_t g = std::fread(R.data(), 4, R.size(), f); std::fclose(f); if (g == R.size()) { double e2 = 0, r2 = 0, w = 0; for (size_t i = 0; i < Y.size(); ++i) { double d = (double) Y[i] - R[i]; e2 += d * d; r2 += (double) R[i] * R[i]; w = std::max(w, std::fabs(d)); } std::printf("   vs ref: rel RMS %.3e worst %.3e\n", std::sqrt(e2 / std::max(r2, 1e-30)), w); } }
        }
        cudaFree(dW); cudaFree(dX); cudaFree(dY); cudaFree(db); cudaFree(dt);
    }
    return 0;
}
