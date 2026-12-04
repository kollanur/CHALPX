//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// corunner: a REAL neighbour for the interference benchmarks (instead
// of a bare spin loop). One thread per cpu in --cpus, pinned, until killed.
//   corunner --kind=triad --cpus=12,17       STREAM triad on 64 MiB per thread
//                                               (takes time slices AND memory bandwidth)
//   corunner --kind=fma   --cpus=17          dense FMA chains (compute-bound)
//   corunner --kind=burst --cpus=17 --on-ms=20 --off-ms=20
//                                               triad for on-ms, sleep off-ms (a
//                                               bursty service, like a request handler)
//   corunner --kind=spin  --cpus=17          a plain spin loop (a busy core)
// Prints its work rate every 10 s to stderr (to see it was running).

#include <sched.h>
#include <pthread.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {
    std::atomic<unsigned long> g_work{0};

    double now_s()
    {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void pin(int cpu)
    {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cpu, &s);
        pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    }

    void run(int cpu, std::string kind, double on_s, double off_s)
    {
        pin(cpu);
        std::size_t const n = (64u << 20) / sizeof(double) / 3;
        std::vector<double> a, b, c;
        if (kind != "fma" && kind != "spin")
        {
            a.assign(n, 1.0);
            b.assign(n, 2.0);
            c.assign(n, 0.0);
        }
        bool const burst = kind == "triad-burst";
        double x0 = 1.0, x1 = 1.1, x2 = 1.2, x3 = 1.3;
        for (;;)
        {
            double const t0 = now_s();
            do
            {
                if (kind == "spin")
                {
                    for (volatile int i = 0; i < 100000; i = i + 1)
                    {
                    }
                }
                else if (kind == "fma")
                {
                    for (int i = 0; i != 1000000; ++i)
                    {
                        x0 = x0 * 0.999999 + 1e-7;
                        x1 = x1 * 0.999999 + 1e-7;
                        x2 = x2 * 0.999999 + 1e-7;
                        x3 = x3 * 0.999999 + 1e-7;
                    }
                }
                else
                {
                    for (std::size_t i = 0; i != n; ++i)
                        a[i] = b[i] + 3.0 * c[i];
                    std::swap(a, c);
                }
                g_work.fetch_add(1, std::memory_order_relaxed);
            } while (!burst || now_s() - t0 < on_s);
            if (burst)
                std::this_thread::sleep_for(
                    std::chrono::duration<double>(off_s));
            if (x0 + x1 + x2 + x3 == 42.0)    // keep the FMA chains alive
                std::printf(" ");
        }
    }
}    // namespace

int main(int argc, char** argv)
{
    std::string kind = "triad", cpus = "17";
    double on_ms = 20, off_ms = 20;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        if (a.rfind("--kind=", 0) == 0)
            kind = a.substr(7);
        else if (a.rfind("--cpus=", 0) == 0)
            cpus = a.substr(7);
        else if (a.rfind("--on-ms=", 0) == 0)
            on_ms = std::atof(a.c_str() + 8);
        else if (a.rfind("--off-ms=", 0) == 0)
            off_ms = std::atof(a.c_str() + 9);
        else
        {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 1;
        }
    }
    if (kind == "burst" && on_ms < 1)
        on_ms = 1;
    std::vector<std::thread> ts;
    for (char* p = std::strtok(cpus.data(), ","); p;
         p = std::strtok(nullptr, ","))
        ts.emplace_back(run, std::atoi(p),
            kind == "burst" ? std::string("triad-burst") : kind, on_ms * 1e-3,
            off_ms * 1e-3);
    for (;;)
    {
        unsigned long const w0 = g_work.load();
        std::this_thread::sleep_for(std::chrono::seconds(10));
        std::fprintf(stderr, "corunner %s on %zu cpus: %.1f work units/s\n",
            kind.c_str(), ts.size(), (g_work.load() - w0) / 10.0);
    }
}
