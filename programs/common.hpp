//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Shared helpers for benchmark timing and result output.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <unistd.h>

// Keep x in a register and make the compiler believe it changed, so a loop
// is not folded away. "w" = FP/SIMD register on Arm, "x" on x86.
#if defined(__aarch64__)
#define KEEP(x) asm volatile("" : "+w"(x))
#else
#define KEEP(x) asm volatile("" : "+x"(x))
#endif
#define KEEP_INT(x) asm volatile("" : "+r"(x))

inline double now_s()
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline double median(std::vector<double> values)
{
    if (values.empty())
        return 0;
    std::sort(values.begin(), values.end());
    std::size_t const count = values.size();
    return count % 2 ? values[count / 2] :
                       0.5 * (values[count / 2 - 1] + values[count / 2]);
}

inline double min_of(std::vector<double> const& values)
{
    return values.empty() ? 0 : *std::min_element(values.begin(), values.end());
}

inline std::string hostname()
{
    char host[256] = {0};
    gethostname(host, sizeof host - 1);
    return host;
}

// Opens <dir>/<name> for a CSV copy of the results; dir from --out.
inline std::FILE* open_csv(std::string const& dir, std::string const& name)
{
    if (dir.empty())
        return nullptr;
    std::string const path = dir + "/" + name;
    std::FILE* file = std::fopen(path.c_str(), "w");
    if (!file)
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return file;
}

// A simple spin barrier for threads that are known to run at the same time
// (one per core). n = number of threads.
struct spin_barrier
{
    explicit spin_barrier(int n)
      : n_(n)
    {
    }
    void wait()
    {
        int const g = gen_.load(std::memory_order_acquire);
        if (count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_)
        {
            count_.store(0, std::memory_order_relaxed);
            gen_.fetch_add(1, std::memory_order_release);
        }
        else
            while (gen_.load(std::memory_order_acquire) == g)
            {
#if defined(__aarch64__)
                asm volatile("yield");
#endif
            }
    }
    int n_;
    std::atomic<int> count_{0}, gen_{0};
};
