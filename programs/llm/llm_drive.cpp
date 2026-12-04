//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// llm_drive: the LLM serving loop of llm_drive.hpp as a process of its own
// (two-process co-run baselines). ggml's own thread pool, pinned to
// --cpus; CHALPX inside ggml is on when GGML_CHALPX=1.
//
//   llm_drive --model=M.gguf --trace=azure_conv.csv --rate=0.5 --dur=120
//             --threads=20 --cpus=0-19 --out=requests.jsonl --tag=name
//             [--wait-file=F]   start only once file F exists (the simulation is warm)

#include "llm_drive.hpp"

#include <sys/stat.h>

int main(int argc, char** argv)
{
    llmd::options o;
    std::string wait_file;
    for (int i = 1; i < argc; ++i)
    {
        std::string a = argv[i];
        auto val = [&](char const* k) -> char const* {
            std::size_t const n = std::strlen(k);
            return a.compare(0, n, k) == 0 ? a.c_str() + n : nullptr;
        };
        if (auto v = val("--model="))
            o.model = v;
        else if (auto v = val("--trace="))
            o.trace = v;
        else if (auto v = val("--rate="))
            o.rate = std::atof(v);
        else if (auto v = val("--dur="))
            o.dur_s = std::atof(v);
        else if (auto v = val("--max-ctx="))
            o.max_ctx = std::atoi(v);
        else if (auto v = val("--max-gen="))
            o.max_gen = std::atoi(v);
        else if (auto v = val("--start="))
            o.start_row = std::atoi(v);
        else if (auto v = val("--threads="))
            o.n_threads = std::atoi(v);
        else if (auto v = val("--cpus="))
            o.cpus = v;
        else if (auto v = val("--out="))
            o.out = v;
        else if (auto v = val("--tag="))
            o.tag = v;
        else if (auto v = val("--seed="))
            o.seed = unsigned(std::atoi(v));
        else if (auto v = val("--grace="))
            o.grace_s = std::atof(v);
        else if (auto v = val("--greedy="))
            o.greedy_n = std::atoi(v);
        else if (auto v = val("--greedy-out="))
            o.greedy_out = v;
        else if (auto v = val("--wait-file="))
            wait_file = v;
        else
        {
            std::fprintf(stderr, "llm_drive: unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (o.model.empty())
    {
        std::fprintf(stderr, "llm_drive: --model= is required\n");
        return 2;
    }
    if (!wait_file.empty())
    {
        struct stat st;
        double const t0 = llmd::real_s();
        while (stat(wait_file.c_str(), &st) != 0)
        {
            if (llmd::real_s() - t0 > 900)
            {
                std::fprintf(stderr, "llm_drive: %s never appeared\n",
                    wait_file.c_str());
                return 3;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    llmd::hooks h;
    h.label = [&] { return o.cpus.empty() ? std::string("all") : o.cpus; };
    return llmd::run(o, h) < 0 ? 1 : 0;
}
