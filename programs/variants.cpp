//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// variants: does the A725 (LITTLE) want other code than the
// X925 (big)? Both cores run the same SVE2 code, but they differ in how much
// work they keep in flight, so unrolling and software prefetch may pay off
// differently. Two kernels, each built 12 ways (unroll 1/2/4/8 x prefetch
// distance 0/2/8 rows), each timed alone on one big core and one LITTLE core.
// No HPX: one thread, pinned (variants <big cpu> <LITTLE cpu>, else
// picked by cpuinfo_max_freq). About 10 seconds.

#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {
    constexpr int N =
        1000;    // gemm: C(N x N) += A(N x N) B(N x N), rows of C per call
    constexpr int R = 48;
    constexpr int M = 2000;    // jacobi: M x M, rows per call
    constexpr int JR = 480;

    std::vector<double> A(std::size_t(N) * N, 1.0), Bm(std::size_t(N) * N, 0.5),
        C(std::size_t(N) * N, 0.0);
    std::vector<double> X(std::size_t(M) * M, 1.0), Y(std::size_t(M) * M, 0.0);

#define UNR_1 _Pragma("clang loop unroll(disable)")
#define UNR_2 _Pragma("clang loop unroll_count(2)")
#define UNR_4 _Pragma("clang loop unroll_count(4)")
#define UNR_8 _Pragma("clang loop unroll_count(8)")
#define GEMM_V(U, PD)                                                                        \
    void gemm_u##U##_p##PD(int r0)                                                           \
    {                                                                                        \
        for (int i = r0; i < r0 + R; ++i)                                                    \
            for (int k = 0; k < N; ++k)                                                      \
            {                                                                                \
                double const a = A[std::size_t(i) * N + k];                                  \
                double* c = &C[std::size_t(i) * N];                                          \
                double const* b = &Bm[std::size_t(k) * N];                                   \
                if (PD && k + PD < N)                                                        \
                    __builtin_prefetch(&Bm[std::size_t(k + PD) * N], 0, 1);                  \
                UNR_##U \
                for (int j = 0; j < N; ++j)                                                  \
                    c[j] += a * b[j];                                                        \
            }                                                                                \
    }
#define JAC_V(U, PD)                                                                         \
    void jac_u##U##_p##PD(int r0)                                                            \
    {                                                                                        \
        for (int i = r0; i < r0 + JR; ++i)                                                   \
        {                                                                                    \
            if (PD && i + 1 + PD < M)                                                        \
                for (int j = 0; j < M; j += 8)                                               \
                    __builtin_prefetch(&X[std::size_t(i + 1 + PD) * M + j], 0, 1);           \
            double const* up = &X[std::size_t(i - 1) * M];                                   \
            double const* mid = &X[std::size_t(i) * M];                                      \
            double const* dn = &X[std::size_t(i + 1) * M];                                   \
            double* y = &Y[std::size_t(i) * M];                                              \
            UNR_##U \
            for (int j = 1; j < M - 1; ++j)                                                  \
                y[j] = 0.2 * (mid[j] + mid[j - 1] + mid[j + 1] + up[j] + dn[j]);             \
        }                                                                                    \
    }
    GEMM_V(1, 0)
    GEMM_V(2, 0)
    GEMM_V(4, 0)
    GEMM_V(8, 0)
    GEMM_V(1, 2)
    GEMM_V(2, 2)
    GEMM_V(4, 2)
    GEMM_V(8, 2)
    GEMM_V(1, 8)
    GEMM_V(2, 8)
    GEMM_V(4, 8)
    GEMM_V(8, 8)
    JAC_V(1, 0)
    JAC_V(2, 0)
    JAC_V(4, 0)
    JAC_V(8, 0)
    JAC_V(1, 2)
    JAC_V(2, 2)
    JAC_V(4, 2)
    JAC_V(8, 2)
    JAC_V(1, 8)
    JAC_V(2, 8)
    JAC_V(4, 8)
    JAC_V(8, 8)
    // the compiler's own choice (no pragma, no prefetch): the reference
    void gemm_default(int r0)
    {
        for (int i = r0; i < r0 + R; ++i)
            for (int k = 0; k < N; ++k)
            {
                double const a = A[std::size_t(i) * N + k];
                double* c = &C[std::size_t(i) * N];
                double const* b = &Bm[std::size_t(k) * N];
                for (int j = 0; j < N; ++j)
                    c[j] += a * b[j];
            }
    }
    void jac_default(int r0)
    {
        for (int i = r0; i < r0 + JR; ++i)
        {
            double const* up = &X[std::size_t(i - 1) * M];
            double const* mid = &X[std::size_t(i) * M];
            double const* dn = &X[std::size_t(i + 1) * M];
            double* y = &Y[std::size_t(i) * M];
            for (int j = 1; j < M - 1; ++j)
                y[j] = 0.2 * (mid[j] + mid[j - 1] + mid[j + 1] + up[j] + dn[j]);
        }
    }

    struct variant
    {
        std::string kernel, name;
        std::function<void(int)> f;
        int rows_total;
        int rows_per_call;
    };

    long max_khz(int cpu)
    {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
            "/cpufreq/cpuinfo_max_freq");
        long v = 0;
        f >> v;
        return v;
    }

    double time_ms(variant const& v)
    {
        using clk = std::chrono::steady_clock;
        std::vector<double> t;
        int r = 1;
        for (int rep = 0; rep != 15; ++rep)
        {
            auto const t0 = clk::now();
            v.f(r);    // a different block each time, so it is not all in cache
            t.push_back(
                std::chrono::duration<double, std::milli>(clk::now() - t0)
                    .count());
            r += v.rows_per_call;
            if (r + v.rows_per_call >= v.rows_total - 1)
                r = 1;
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    }
}    // namespace

int main(int argc, char** argv)
{
    int const ncpu = int(sysconf(_SC_NPROCESSORS_ONLN));
    long hi = 0, lo = 1L << 40;
    for (int c = 0; c != ncpu; ++c)
    {
        long const f = max_khz(c);
        if (f > 0)
        {
            hi = std::max(hi, f);
            lo = std::min(lo, f);
        }
    }
    int big = -1, little = -1;
    for (int c = 0; c != ncpu; ++c)
    {
        long const f = max_khz(c);
        if (f == hi && big < 0)
            big = c;
        if (f == lo && lo != hi && little < 0)
            little = c;
    }
    if (argc == 3)    // variants <big cpu> <LITTLE cpu>
    {
        big = std::atoi(argv[1]);
        little = std::atoi(argv[2]);
    }
    if (big < 0)
        big = 0;
    std::printf(
        "variants: big core cpu %d (%ld kHz), LITTLE core cpu %d (%ld kHz)\n",
        big, hi, little, lo);
    std::vector<variant> vs;
#define ADDG(U, PD) vs.push_back({"gemm", "u" #U "-p" #PD, gemm_u##U##_p##PD, N, R});
#define ADDJ(U, PD) vs.push_back({"jacobi", "u" #U "-p" #PD, jac_u##U##_p##PD, M, JR});
    vs.push_back({"gemm", "default", gemm_default, N, R});
    ADDG(1, 0)
    ADDG(2, 0)
    ADDG(4, 0)
    ADDG(8, 0)
    ADDG(1, 2)
    ADDG(2, 2)
    ADDG(4, 2)
    ADDG(8, 2)
    ADDG(1, 8)
    ADDG(2, 8)
    ADDG(4, 8)
    ADDG(8, 8)
    vs.push_back({"jacobi", "default", jac_default, M, JR});
    ADDJ(1, 0)
    ADDJ(2, 0)
    ADDJ(4, 0)
    ADDJ(8, 0)
    ADDJ(1, 2)
    ADDJ(2, 2)
    ADDJ(4, 2)
    ADDJ(8, 2)
    ADDJ(1, 8)
    ADDJ(2, 8)
    ADDJ(4, 8)
    ADDJ(8, 8)
    std::printf("kernel,variant,class,cpu,ms\n");
    for (int cls = 0; cls != 2; ++cls)
    {
        int const cpu = cls == 0 ? big : little;
        if (cpu < 0)
            continue;
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpu, &s);
        if (sched_setaffinity(0, sizeof s, &s) != 0)
            std::printf("# could not pin to cpu %d\n", cpu);
        for (auto const& v : vs)
            std::printf("%s,%s,%s,%d,%.4f\n", v.kernel.c_str(), v.name.c_str(),
                cls == 0 ? "big" : "little", cpu, time_ms(v));
        std::fflush(stdout);
    }
    double sink = 0;
    for (std::size_t i = 0; i < C.size(); i += 4099)
        sink += C[i] + Y[i % Y.size()];
    std::printf("# checksum %g\n", sink);
}
