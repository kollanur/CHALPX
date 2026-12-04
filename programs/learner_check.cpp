//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A self-test of the quick learner (sticky.hpp), without HPX and without
// the machine. A made-up "machine" (GB10-like: 5+5 big and
// 5+5 LITTLE cores in two clusters) answers each call with the call_stats a
// real call would give: every core's time is its items over its rate, and
// for memory kinds the rates of all working cores are scaled down when
// together they want more than the memory bandwidth. 2% noise per core and
// call. For every case the learner runs until it is in exploit; then its plan
// is compared (without noise) with the best plan found by trying every LITTLE
// share in steps of 0.005 and each class alone.
// PASS: every case within 3% of the best, in at most 40 rounds.

#include <chalpx/sticky.hpp>

#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

    struct machine_model
    {
        char const* name;
        chalpx::loop_kind kind;
        double rate[2]
                   [2];    // per core, [class][cluster], items per microsecond
        double cap;    // items per microsecond for all cores together (0: none)
    };

    std::vector<chalpx::member> spark_members()
    {
        std::vector<chalpx::member> ms;
        // the runner's order: big first, each class in cluster order
        for (int c = 0; c != 2; ++c)
            for (int cl = 0; cl != 2; ++cl)
                for (int i = 0; i != 5; ++i)
                {
                    chalpx::member m;
                    m.worker = ms.size();
                    m.cls = c == 0 ? chalpx::core_class::big :
                                     chalpx::core_class::little;
                    m.cluster = cl;
                    ms.push_back(m);
                }
        return ms;
    }

    chalpx::call_stats run_call(machine_model const& M,
        std::vector<chalpx::member> const& ms, chalpx::split_plan const& p,
        std::uint32_t n, std::mt19937* rng)
    {
        std::vector<std::uint32_t> const first = chalpx::make_first(ms, p, n);
        chalpx::call_stats s;
        s.items.resize(ms.size());
        s.busy_s.resize(ms.size());
        double want = 0;
        for (std::size_t k = 0; k != ms.size(); ++k)
            if (first[k + 1] > first[k])
                want += M.rate[chalpx::ci(ms[k].cls)][ms[k].cluster];
        double const scale = (M.cap > 0 && want > M.cap) ? M.cap / want : 1.0;
        std::normal_distribution<double> noise(1.0, 0.02);
        double wall = 0;
        for (std::size_t k = 0; k != ms.size(); ++k)
        {
            std::uint32_t const items = first[k + 1] - first[k];
            int const c = chalpx::ci(ms[k].cls);
            double t =
                items ? items / (M.rate[c][ms[k].cluster] * scale) * 1e-6 : 0;
            if (rng && items)
                t *= std::max(0.5, noise(*rng));
            s.items[k] = items;
            s.busy_s[k] = t;
            s.class_items[c] += items;
            s.done_s[c] = std::max(s.done_s[c], t);
            wall = std::max(wall, t);
        }
        s.wall_s = wall + 5e-6;
        return s;
    }

    // the best plan by brute force (no noise): per class the cluster weights
    // of the true rates, every LITTLE share, and each class alone
    double best_wall(machine_model const& M,
        std::vector<chalpx::member> const& ms, std::uint32_t n, double* best_f)
    {
        double best = 1e300;
        for (int e = 0; e != 3; ++e)
            for (int i = 0; i <= 200; ++i)
            {
                if (e != 0 && i)
                    break;
                chalpx::split_plan p;
                p.steal[0] = p.steal[1] = false;
                double const f = i / 200.0;
                p.set = e == 0 ? chalpx::core_set::both :
                    e == 1     ? chalpx::core_set::big :
                                 chalpx::core_set::little;
                double B = 5 * (M.rate[0][0] + M.rate[0][1]),
                       L = 5 * (M.rate[1][0] + M.rate[1][1]);
                double const a = (f < 1 && L > 0) ? f * B / ((1 - f) * L) : 1e9;
                for (int c = 0; c != 2; ++c)
                    for (int cl = 0; cl != 2; ++cl)
                        p.w[c][cl] = M.rate[c][cl] * (c == 1 ? a : 1.0);
                if (e == 0 && f >= 1)
                    continue;
                double const t = run_call(M, ms, p, n, nullptr).wall_s;
                if (t < best)
                {
                    best = t;
                    *best_f = e == 1 ? 0.0 : e == 2 ? 1.0 : f;
                }
            }
        return best;
    }

}    // namespace

int main(int argc, char** argv)
{
    std::vector<machine_model> const cases = {
        {"compute (LITTLE 0.36x)", chalpx::loop_kind::compute,
            {{1.0, 1.0}, {0.36, 0.36}}, 0},
        {"latency (LITTLE 0.72x)", chalpx::loop_kind::latency,
            {{1.0, 1.0}, {0.72, 0.72}}, 0},
        {"compute, kind unknown", chalpx::loop_kind::unknown,
            {{1.0, 1.0}, {0.36, 0.36}}, 0},
        {"stream, cluster 1 1.6x", chalpx::loop_kind::stream,
            {{1.0, 1.6}, {0.93, 1.49}}, 0},
        {"stream, one class saturates", chalpx::loop_kind::stream,
            {{1.0, 1.0}, {0.93, 0.93}}, 9.0},
        {"store, LITTLE writes 2x", chalpx::loop_kind::store,
            {{0.66, 0.66}, {1.44, 1.44}}, 12.0},
        {"gather, bandwidth-bound", chalpx::loop_kind::gather,
            {{1.0, 1.0}, {0.5, 0.5}}, 8.0},
        {"cache, cluster-uneven", chalpx::loop_kind::cache,
            {{1.0, 1.1}, {0.5, 0.6}}, 0},
    };
    std::vector<chalpx::member> const ms = spark_members();
    std::uint32_t const n = 20000;
    // --trace: the LITTLE share and the time of every round, for the PDF's figure
    if (argc > 1 && std::string(argv[1]) == "--trace")
    {
        std::printf("case,round,phase,share,wall_over_best\n");
        for (std::size_t ci : {std::size_t(0), std::size_t(4), std::size_t(5)})
        {
            machine_model const& M = cases[ci];
            double bf = 0;
            double const tb = best_wall(M, ms, n, &bf);
            std::mt19937 rng(1234u);
            chalpx::quick_learner Q(ms, chalpx::quick_options{}, M.kind);
            for (int r = 0; r != 40; ++r)
            {
                int const ph = int(Q.current_phase());
                double const f = Q.little_share();
                double const t = run_call(M, ms, Q.plan(), n, nullptr).wall_s;
                std::printf(
                    "\"%s\",%d,%d,%.4f,%.4f\n", M.name, r, ph, f, t / tb);
                for (int c = 0; c != 3; ++c)
                    Q.observe(run_call(M, ms, Q.plan(), n, &rng));
                Q.end_round();
            }
        }
        return 0;
    }
    int fails = 0;
    std::printf(
        "learner_check: the quick learner on a model machine (2%% noise per core and call), 20 seeds per case\n\n");
    std::printf("  %-30s %8s %10s %10s %10s\n", "case", "best f", "worst/best",
        "mean/best", "max rounds");
    for (auto const& M : cases)
    {
        double bf = 0;
        double const tb = best_wall(M, ms, n, &bf);
        double worst = 0, mean = 0;
        int max_rounds = 0;
        for (int seed = 0; seed != 20; ++seed)
        {
            std::mt19937 rng(1234u + unsigned(seed));
            chalpx::quick_learner Q(ms, chalpx::quick_options{}, M.kind);
            int r = 0;
            while (Q.learning() && r < 200)
            {
                // a round = 3 calls of the same plan (a step with 3 loops)
                for (int c = 0; c != 3; ++c)
                    Q.observe(run_call(M, ms, Q.plan(), n, &rng));
                Q.end_round();
                ++r;
            }
            double const t = run_call(M, ms, Q.plan(), n, nullptr).wall_s;
            worst = std::max(worst, t / tb);
            mean += t / tb / 20;
            max_rounds = std::max(max_rounds, r);
        }
        bool const ok = worst <= 1.03 && max_rounds <= 40;
        fails += !ok;
        std::printf("  %-30s %8.3f %10.3f %10.3f %10d  %s\n", M.name, bf, worst,
            mean, max_rounds, ok ? "ok" : "FAIL");
    }
    // a plan stays the same between rounds in exploit (sticky): check it
    {
        machine_model const& M = cases[3];
        std::mt19937 rng(7);
        chalpx::quick_learner Q(ms, chalpx::quick_options{}, M.kind);
        while (Q.learning())
        {
            Q.observe(run_call(M, ms, Q.plan(), n, &rng));
            Q.end_round();
        }
        std::vector<std::uint32_t> const f0 =
            chalpx::make_first(ms, Q.plan(), n);
        bool same = true;
        for (int r = 0; r != 50; ++r)
        {
            Q.observe(run_call(M, ms, Q.plan(), n, &rng));
            Q.end_round();
            same = same && chalpx::make_first(ms, Q.plan(), n) == f0 &&
                !Q.plan().steal[0] && !Q.plan().steal[1];
        }
        std::printf(
            "\n  exploit keeps every core's rows for 50 rounds, no stealing: %s\n",
            same ? "ok" : "FAIL");
        fails += !same;
    }
    std::printf(
        "\nlearner_check: %s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
