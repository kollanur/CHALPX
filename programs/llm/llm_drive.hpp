//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// An LLM serving loop for co-run experiments (an LLM and an HPC program
// sharing one node).
//
// One llama.cpp model and context, one request at a time (first come, first
// served). Requests arrive at the Azure LLM inference trace's times (Patel et
// al., Splitwise, ISCA 2024: AzureLLMInferenceTrace_conv.csv), with the gaps
// rescaled to a mean rate, prompt and output lengths from the trace, capped.
// Every request: clear the KV cache, one prompt batch of `ctx` tokens, then
// `gen` - 1 single-token steps (the first output token comes from the prompt
// batch). Tokens are random (seeded), as in llama-bench: the work per token is
// what counts here, not the text.
//
// Used two ways, with the same code:
//   * llm_drive.cpp: a process of its own, ggml's own thread pool (pinned
//     with a cpu list, CHALPX on or off by GGML_CHALPX) - the two-process
//     baselines;
//   * chalpx_bench --colo: inside the CHALPX/HPX process, beside a simulation;
//     ggml's graphs then run as HPX tasks (ggml_chalpx_set_launcher) on the
//     cores the runtime lends the LLM for each request (hooks.begin/end).
//
// One JSON line per request: arrival, start, first token and end times
// (CLOCK_REALTIME seconds, so another process's step times can be matched),
// latency = end - arrival (queueing included), ttft = first token - arrival,
// tpot = (end - first token) / (gen - 1), and the label of the core set used.

#pragma once

#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace llmd {

    inline double real_s()
    {
        timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
    }

    struct options
    {
        std::string model, trace, out;
        double rate = 0.5;     // requests per second (mean)
        double dur_s = 120;    // send requests for this long
        double grace_s =
            30;    // stop serving this long after dur_s (the rest counts as dropped)
        int max_ctx = 256, max_gen = 64;
        int start_row = 2000;    // first trace row (the trace starts sparse)
        int n_threads = 20;
        std::string cpus;    // "0-19" or "5-9,15-19" (empty = no mask)
        bool strict = true;
        unsigned seed = 7;
        std::string tag;    // written into every JSON line
        int greedy_n =
            0;    // > 0: first, greedy decoding of a fixed prompt, token ids to greedy_out
        std::string
            greedy_out;    //      (the same-tokens check: compare files between configurations)
    };

    // what the host does around each request (the one-process co-run lends
    // cores here); label() names the core set for the JSON line
    struct hooks
    {
        std::function<void(int i, int ctx, int gen)>
            begin;    // before the request's first graph
        std::function<void(int i, double tpot_s, double ttft_s)>
            end;    // after its last graph
        std::function<std::string()> label;
    };

    struct request
    {
        double gap;
        int ctx, gen;
    };

    inline std::vector<int> parse_cpus(std::string const& s)
    {
        std::vector<int> v;
        std::stringstream ss(s);
        std::string part;
        while (std::getline(ss, part, ','))
        {
            if (part.empty())
                continue;
            auto d = part.find('-');
            int a = std::atoi(part.c_str()),
                b = d == std::string::npos ? a :
                                             std::atoi(part.c_str() + d + 1);
            for (int c = a; c <= b; ++c)
                v.push_back(c);
        }
        return v;
    }

    // the trace (TIMESTAMP,ContextTokens,GeneratedTokens), gaps rescaled to
    // `rate`; without it, a seeded Poisson process (said in `source`)
    inline std::vector<request> load_trace(
        options const& o, std::string& source)
    {
        std::vector<request> r;
        std::ifstream f(o.trace);
        std::string line;
        std::vector<double> ts;
        std::vector<int> c, g;
        if (f && std::getline(f, line))
        {
            while (std::getline(f, line))
            {
                // 2023-11-16 18:15:46.6805900,374,44
                auto p1 = line.find(','), p2 = line.find(',', p1 + 1);
                auto sp = line.find(' ');
                if (p1 == std::string::npos || p2 == std::string::npos ||
                    sp == std::string::npos || sp > p1)
                    continue;
                int hh = 0, mm = 0;
                double ss = 0;
                if (std::sscanf(
                        line.c_str() + sp + 1, "%d:%d:%lf", &hh, &mm, &ss) != 3)
                    continue;
                ts.push_back(hh * 3600.0 + mm * 60.0 + ss);
                c.push_back(std::atoi(line.c_str() + p1 + 1));
                g.push_back(std::atoi(line.c_str() + p2 + 1));
            }
        }
        if (ts.size() > 10)
        {
            double sum = 0;
            std::vector<double> gaps;
            for (std::size_t i = 0; i + 1 < ts.size(); ++i)
            {
                gaps.push_back(std::max(0.0, ts[i + 1] - ts[i]));
                sum += gaps.back();
            }
            double const mean = sum / double(gaps.size());
            for (std::size_t i = 0; i < gaps.size(); ++i)
                r.push_back({gaps[i] / mean / o.rate, c[i], g[i]});
            source = "azure-trace";
            std::rotate(
                r.begin(), r.begin() + (o.start_row % r.size()), r.end());
            return r;
        }
        std::mt19937 rng(o.seed);
        std::exponential_distribution<double> ex(o.rate);
        std::lognormal_distribution<double> lc(6.0, 1.0), lg(5.0, 0.8);
        for (int i = 0; i < 100000; ++i)
            r.push_back({ex(rng), int(lc(rng)), int(lg(rng))});
        source = "synthetic";
        return r;
    }

    inline void quiet_log(ggml_log_level level, char const* text, void*)
    {
        if (level == GGML_LOG_LEVEL_ERROR)
            std::fputs(text, stderr);
    }

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    // returns the number of requests served (-1: model or context failed)
    inline int run(options const& o, hooks const& h)
    {
        llama_log_set(quiet_log, nullptr);
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model* model = llama_model_load_from_file(o.model.c_str(), mp);
        if (!model)
        {
            std::fprintf(
                stderr, "llm_drive: cannot load %s\n", o.model.c_str());
            return -1;
        }
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = uint32_t(std::max(512, o.max_ctx + o.max_gen + 16));
        cp.n_batch = cp.n_ctx;
        cp.n_ubatch = cp.n_ctx;
        cp.n_threads = o.n_threads;
        cp.n_threads_batch = o.n_threads;
        cp.no_perf = true;
        llama_context* ctx = llama_init_from_model(model, cp);
        if (!ctx)
        {
            std::fprintf(stderr, "llm_drive: cannot create a context\n");
            llama_model_free(model);
            return -1;
        }
        ggml_threadpool_params tpp =
            ggml_threadpool_params_default(o.n_threads);
        if (!o.cpus.empty())
        {
            for (int c : parse_cpus(o.cpus))
                if (c >= 0 && c < GGML_MAX_N_THREADS)
                    tpp.cpumask[c] = true;
            tpp.strict_cpu = o.strict;
        }
        tpp.poll = 50;
        ggml_threadpool* tp = ggml_threadpool_new(&tpp);
        llama_attach_threadpool(ctx, tp, nullptr);
        llama_set_n_threads(ctx, o.n_threads, o.n_threads);

        llama_vocab const* vocab = llama_model_get_vocab(model);
        int const n_vocab = llama_vocab_n_tokens(vocab);
        std::mt19937 rng(o.seed);
        auto tok = [&] { return llama_token(rng() % unsigned(n_vocab)); };

        std::vector<llama_token> buf(std::size_t(o.max_ctx) + 8);
        // one request; returns false on a decode error
        auto serve = [&](int n_ctx, int n_gen, double& t_first) {
            llama_memory_clear(llama_get_memory(ctx), false);
            buf[0] =
                llama_vocab_get_add_bos(vocab) ? llama_vocab_bos(vocab) : tok();
            for (int i = 1; i < n_ctx; ++i)
                buf[std::size_t(i)] = tok();
            if (llama_decode(ctx, llama_batch_get_one(buf.data(), n_ctx)) != 0)
                return false;
            llama_synchronize(ctx);
            t_first = real_s();
            for (int i = 1; i < n_gen; ++i)
            {
                llama_token t = tok();
                if (llama_decode(ctx, llama_batch_get_one(&t, 1)) != 0)
                    return false;
                llama_synchronize(ctx);
            }
            return true;
        };

        // same-tokens check: a fixed prompt, greedy, greedy_n tokens
        if (o.greedy_n > 0)
        {
            char const* text =
                "The history of high performance computing begins with";
            std::vector<llama_token> pt(256);
            int const np = llama_tokenize(vocab, text, int(std::strlen(text)),
                pt.data(), int(pt.size()), true, false);
            if (h.begin)
                h.begin(-2, np, o.greedy_n);
            llama_memory_clear(llama_get_memory(ctx), false);
            std::vector<llama_token> ids;
            bool ok = np > 0 &&
                llama_decode(ctx, llama_batch_get_one(pt.data(), np)) == 0;
            for (int i = 0; ok && i < o.greedy_n; ++i)
            {
                float const* lg = llama_get_logits_ith(ctx, -1);
                llama_token best = 0;
                for (int v = 1; v < n_vocab; ++v)
                    if (lg[v] > lg[best])
                        best = v;
                ids.push_back(best);
                ok = llama_decode(ctx, llama_batch_get_one(&best, 1)) == 0;
            }
            if (h.end)
                h.end(-2, 0, 0);
            if (std::FILE* g = o.greedy_out.empty() ?
                    nullptr :
                    std::fopen(o.greedy_out.c_str(), "w"))
            {
                for (llama_token t : ids)
                    std::fprintf(g, "%d\n", int(t));
                std::fclose(g);
            }
            std::printf("llm_drive %s: greedy %zu tokens%s\n", o.tag.c_str(),
                ids.size(), ok ? "" : " (decode error)");
        }

        std::string source;
        std::vector<request> R = load_trace(o, source);
        std::FILE* out =
            o.out.empty() ? nullptr : std::fopen(o.out.c_str(), "a");

        // warm-up (not recorded): pages of the model, the first graphs
        {
            double tf = 0;
            if (h.begin)
                h.begin(-1, 32, 8);
            serve(32, 8, tf);
            if (h.end)
                h.end(-1, 0, 0);
        }

        double const t0 = real_s();
        double arrive = t0;
        int served = 0, dropped = 0;
        std::vector<double> lat, tpots;
        for (std::size_t i = 0; i < R.size(); ++i)
        {
            arrive += R[i].gap;
            if (arrive - t0 > o.dur_s)
                break;
            if (real_s() - t0 >
                o.dur_s + o.grace_s)    // far behind: count what is left, stop
            {
                ++dropped;
                continue;
            }
            int const n_ctx = std::max(8, std::min(R[i].ctx, o.max_ctx));
            int const n_gen = std::max(4, std::min(R[i].gen, o.max_gen));
            double now = real_s();
            if (now < arrive)
                std::this_thread::sleep_for(
                    std::chrono::duration<double>(arrive - now));
            if (h.begin)
                h.begin(int(i), n_ctx, n_gen);
            double const t_start = real_s();
            double t_first = t_start;
            bool const ok = serve(n_ctx, n_gen, t_first);
            double const t_end = real_s();
            double const tpot =
                n_gen > 1 ? (t_end - t_first) / (n_gen - 1) : 0.0;
            std::string const label = h.label ? h.label() : std::string();
            if (h.end)
                h.end(int(i), tpot, t_first - arrive);
            ++served;
            lat.push_back(t_end - arrive);
            tpots.push_back(tpot);
            if (out)
            {
                std::fprintf(out,
                    "{\"i\":%zu,\"tag\":\"%s\",\"source\":\"%s\",\"ok\":%d,\"ctx\":%d,\"gen\":%d,\"t_arrive\":%.6f,"
                    "\"t_start\":%.6f,\"t_first\":%.6f,\"t_end\":%.6f,\"latency\":%.6f,\"queue\":%.6f,\"ttft\":%.6f,"
                    "\"tpot\":%.6f,\"cores\":\"%s\"}\n",
                    i, o.tag.c_str(), source.c_str(), int(ok), n_ctx, n_gen,
                    arrive, t_start, t_first, t_end, t_end - arrive,
                    t_start - arrive, t_first - arrive, tpot, label.c_str());
                std::fflush(out);
            }
            if (!ok)
                break;
        }
        double const t_stop = real_s();
        if (out)
        {
            std::fprintf(out,
                "{\"window\":1,\"tag\":\"%s\",\"t0\":%.6f,\"t1\":%.6f,\"served\":%d,\"dropped\":%d}\n",
                o.tag.c_str(), t0, t_stop, served, dropped);
            std::fclose(out);
        }
        auto med = [](std::vector<double> v) {
            if (v.empty())
                return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::printf(
            "llm_drive %s: %d requests (%s) in %.1f s, %d dropped, median latency %.3f s, median %.2f ms/token\n",
            o.tag.c_str(), served, source.c_str(), t_stop - t0, dropped,
            med(lat), 1e3 * med(tpots));
        std::fflush(stdout);
        llama_detach_threadpool(ctx);
        llama_free(ctx);
        ggml_threadpool_free(tp);
        llama_model_free(model);
        return served;
    }
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

}    // namespace llmd
