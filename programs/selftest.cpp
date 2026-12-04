//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// CHALPX self-test without HPX; runs on any Linux machine in a minute or two.
//   1. stripe_map: the striped layout gives every item to exactly one class
//   2. split_runner with plain threads, every layout: every item exactly once
//   3. loop_learner on a simulated GB10 node: share, then schemes; with and
//      without a loop kind from the compiler
//   4. drift: hiccups must not trigger a re-learn, a real change must
//   7. measured curves (l3_sweep.hpp) with noise: learner versions compared
//   8. the plugin's "uneven" flag on mandel's curves
//   9. drift that watches the LITTLE/big speed ratio
//  10. grains and fewer writers: every item exactly once, idle cores idle
//  11. surfaces where grain or writers matter: does the learner find them?
//  12. measured curves (l4_sweep.hpp) with bursty noise: each learner version,
//      and one piece changed at a time
//  13. the record's seed against the measured best shares
//  14. graph_runner with plain threads: random graphs and plans, every item
//      exactly once, and no loop starts before the loops it waits for end
//  15. graph_driver with hand-written records: what runs together, what
//      waits, the address check of "may alias" edges, the fallbacks
//  16. graph_learner on a model of a batch: the model point and balanced
//      moves against plain coordinate moves; keeps "seq" when that is best
//  17. learner v6: the class that sat out with few cores; the plain
//      point in the confirm
//  18. the plan file: save, load, start from it
//  19. the three programs, small, through the plugin's records, the driver
//      and the graph runner on threads: the serial result, bit for bit
//   ./selftest

#include <chalpx/graph.hpp>
#include <chalpx/plans.hpp>
#include <chalpx/split.hpp>

#include <chalpx/model.hpp>
#include <chalpx/steps.hpp>
#include <chalpx/team.hpp>

#include "apps.hpp"       // the three programs (test 19)
#include "kernels.hpp"    // hand_kind (the kinds for the curves)
#include "l3_sweep.hpp"
#include "l4_sweep.hpp"

#include <algorithm>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

    int failures = 0;

    chalpx::loop_kind kern_kind(char const* loop)
    {
        return kern::hand_kind(loop);
    }

    void expect(bool ok, std::string const& what)
    {
        std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
        failures += !ok;
    }

    // the Spark's 20 members: big 5-9 (c0), 15-19 (c1); LITTLE 0-4, 10-14
    std::vector<chalpx::member> spark_members()
    {
        std::vector<chalpx::member> ms;
        for (int cpu = 0; cpu != 20; ++cpu)
        {
            bool const big = cpu % 10 >= 5;
            ms.push_back({std::size_t(cpu),
                big ? chalpx::core_class::big : chalpx::core_class::little,
                cpu / 10, cpu});
        }
        return ms;
    }

    // plain threads in place of HPX workers
    struct thread_launch
    {
        template <typename F>
        void operator()(std::vector<std::size_t> const& ids, F&& f) const
        {
            std::vector<std::thread> ts;
            for (std::size_t k : ids)
                ts.emplace_back([&f, k] { f(k); });
            for (auto& t : ts)
                t.join();
        }
    };

    void spin(std::uint32_t i)
    {
        volatile double x = 0;
        for (std::uint32_t k = 0; k != (i % 7) * 150; ++k)
            x = x + 1;
    }

    // ------------------------------------------------------------------ 1
    void test_stripes()
    {
        std::printf("1. stripe_map\n");
        int bad = 0, cases = 0;
        for (std::uint32_t n : {1u, 7u, 40u, 41u, 256u, 997u, 4096u})
            for (std::uint32_t S : {1u, 3u, 8u, 40u, 64u})
                for (double fb : {0.0, 0.1, 0.37, 0.5, 0.9, 1.0})
                {
                    ++cases;
                    chalpx::stripe_map const m(
                        n, S, std::uint32_t(std::lround(fb * n)));
                    std::vector<int> seen(n, 0);
                    bool range_ok = true;
                    for (int c = 0; c != 2; ++c)
                    {
                        std::uint32_t const cnt = m.count(c);
                        // walk the class's virtual items in odd-sized chunks
                        for (std::uint32_t v = 0; v < cnt; v += 5)
                            m.real(c, v, std::min(cnt, v + 5),
                                [&](std::uint32_t b, std::uint32_t e) {
                                    if (b >= e || e > n)
                                        range_ok = false;
                                    for (std::uint32_t i = b; i < e && i < n;
                                         ++i)
                                        ++seen[i];
                                });
                    }
                    bool ok = range_ok && m.count(0) + m.count(1) == n;
                    for (int x : seen)
                        ok &= x == 1;
                    bad += !ok;
                }
        expect(bad == 0,
            std::to_string(cases) +
                " (n, stripe, share) cases: every item in exactly one class, once");
        chalpx::stripe_map const m(20, 8, 8);    // sb = 3 of 8
        std::uint32_t got = 0;
        m.real(0, 3, 4, [&](std::uint32_t b, std::uint32_t) { got = b; });
        std::uint32_t got_l = 0;
        m.real(1, 5, 6, [&](std::uint32_t b, std::uint32_t) { got_l = b; });
        expect(got == 8 && got_l == 11,
            "the example in split.hpp: big's 3 -> 8, LITTLE's 5 -> 11");
    }

    // ------------------------------------------------------------------ 2
    void test_runner()
    {
        std::printf("2. split_runner on threads (every item exactly once)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms, {chalpx::victim_mode::cluster_first, true});
        int t = 0;
        for (chalpx::layout lay : {chalpx::layout::block,
                 chalpx::layout::shared, chalpx::layout::striped})
            for (int v = 0; v != 5; ++v, ++t)
            {
                chalpx::split_plan p;
                p.lay = lay;
                p.set = v == 3 ? chalpx::core_set::big :
                    v == 4     ? chalpx::core_set::little :
                                 chalpx::core_set::both;
                p.set_class(chalpx::core_class::little,
                    v == 1     ? 0.36 :
                        v == 2 ? 3.0 :
                                 1.0);
                p.steal[0] = v != 1;
                p.steal[1] = v % 2 == 0;
                std::uint32_t const n = 997 + 13 * std::uint32_t(t);
                std::vector<std::atomic<int>> seen(n);
                for (auto& x : seen)
                    x = 0;
                auto s = R.run(p, n, 3, thread_launch{},
                    [&](std::uint32_t b, std::uint32_t e) {
                        for (std::uint32_t i = b; i != e; ++i)
                        {
                            seen[i].fetch_add(1);
                            spin(i);
                        }
                    });
                int wrong = 0;
                for (auto& x : seen)
                    wrong += x.load() != 1;
                std::uint32_t ran = 0;
                for (auto x : s.items)
                    ran += x;
                expect(wrong == 0 && ran == n &&
                        s.class_items[0] + s.class_items[1] == n,
                    std::string(chalpx::name(lay)) + ", plan " +
                        std::to_string(v) + ": " + std::to_string(n) +
                        " items, LITTLE share " +
                        std::to_string(s.little_share()).substr(0, 5));
            }
    }

    // ------------------------------------------------------------------ 3
    // A simulated GB10 node for one loop: per-core speed
    // of each class, cluster-1 factor, memory caps (items/s, all cores):
    // `cap` while both classes run, `cap_alone[c]` when only class c runs.
    // New: a time factor per scheme (block+steal, block no steal, shared,
    // striped), a fixed cost per call, and an optional hiccup.
    struct sim
    {
        double big = 1, little = 1;
        double c1 = 1.0;
        double cap = 0;
        double cap_alone[2] = {0, 0};
        double fac[4] = {1, 1, 1, 1};
        double overhead = 20e-6;

        static int scheme_of(chalpx::split_plan const& p)
        {
            if (p.lay == chalpx::layout::shared)
                return 2;
            if (p.lay ==
                chalpx::layout::striped)    // one class only: same as shared
                return p.set == chalpx::core_set::both ? 3 : 2;
            bool const st = (p.set != chalpx::core_set::little && p.steal[0]) ||
                (p.set != chalpx::core_set::big && p.steal[1]);
            return st ? 0 : 1;
        }

        chalpx::call_stats run(std::vector<chalpx::member> const& ms,
            chalpx::split_plan const& p, std::uint32_t n) const
        {
            chalpx::call_stats s;
            auto const first = chalpx::make_first(ms, p, n);
            std::vector<double> v(ms.size());
            double V[2] = {0, 0}, left[2] = {0, 0};
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                int const c = chalpx::ci(ms[k].cls);
                double const items = first[k + 1] - first[k];
                left[c] += items;
                s.class_items[c] += std::uint32_t(items);
            }
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                int const c = chalpx::ci(ms[k].cls);
                if (left[c] <= 0)
                    continue;
                v[k] =
                    (c == 0 ? big : little) * (ms[k].cluster == 1 ? c1 : 1.0);
                V[c] += v[k];
            }
            auto scale = [&](bool b0, bool b1) {
                double const tot = (b0 ? V[0] : 0) + (b1 ? V[1] : 0);
                double const cp = b0 && b1 ? cap :
                    b0                     ? cap_alone[0] :
                                             cap_alone[1];
                return cp > 0 && tot > cp ? cp / tot : 1.0;
            };
            double done[2] = {0, 0};
            double t = 0;
            bool act[2] = {left[0] > 0, left[1] > 0};
            while (act[0] || act[1])
            {
                double const sc = scale(act[0], act[1]);
                double dt = 1e30;
                for (int c = 0; c != 2; ++c)
                    if (act[c])
                        dt = std::min(dt, left[c] / (V[c] * sc));
                for (int c = 0; c != 2; ++c)
                    if (act[c])
                    {
                        left[c] -= V[c] * sc * dt;
                        if (left[c] <= 1e-9)
                        {
                            act[c] = false;
                            done[c] = t + dt;
                        }
                    }
                t += dt;
            }
            double const f = fac[scheme_of(p)];
            s.items.resize(ms.size());
            s.busy_s.resize(ms.size());
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                int const c = chalpx::ci(ms[k].cls);
                if (v[k] <= 0)
                    continue;
                s.busy_s[k] = done[c] * f;
                s.items[k] =
                    std::uint32_t(std::lround(s.class_items[c] * v[k] / V[c]));
            }
            s.done_s[0] = done[0] * f;
            s.done_s[1] = done[1] * f;
            s.wall_s = std::max(done[0], done[1]) * f + overhead;
            s.lay = p.lay;
            return s;
        }
    };

    // the simulated members are not this machine's CPUs: no sysfs prior
    chalpx::learn_options test_opts()
    {
        chalpx::learn_options o;
        o.capacity_prior = false;
        o.probe_min_s = 0;
        o.probe_min_mem_s = 0;
        return o;
    }

    struct outcome
    {
        double share = 0;
        chalpx::scheme sch = chalpx::scheme::block_rule;
        int calls = 0;
        std::size_t tried = 0;
        double time = 0;
    };
    outcome learn_on(std::vector<chalpx::member> const& m, sim const& s,
        std::uint32_t n, chalpx::learn_options o = test_opts())
    {
        chalpx::loop_learner L(m, o);
        outcome r;
        for (int call = 0; call != 600; ++call)
        {
            auto const p = L.next(n);
            auto const st = s.run(m, p, n);
            L.observe(p, st, n);
            r.share = st.little_share();
            r.time = st.wall_s;
            if (L.current_phase() == chalpx::loop_learner::phase::exploit &&
                call > L.learning_calls() + 5)
                break;
        }
        r.sch = L.best_scheme();
        r.calls = L.learning_calls();
        r.tried = L.probes().size();
        return r;
    }

    // the best (share, scheme) by brute force (the oracle)
    double oracle(std::vector<chalpx::member> const& m, sim const& s,
        std::uint32_t n, double* share = nullptr)
    {
        double best = 1e30;
        for (int sc = 0; sc != 4; ++sc)
            for (int i = 0; i <= 200; ++i)
            {
                double const f = i / 200.0;
                chalpx::split_plan p;
                p.set = f <= 0 ? chalpx::core_set::big :
                    f >= 1     ? chalpx::core_set::little :
                                 chalpx::core_set::both;
                if (f > 0 && f < 1)
                    p.set_class(chalpx::core_class::little, f / (1 - f));
                p.steal[0] = p.steal[1] = sc == 0;
                p.lay = sc == 2 ? chalpx::layout::shared :
                    sc == 3     ? chalpx::layout::striped :
                                  chalpx::layout::block;
                auto const st = s.run(m, p, n);
                if (st.wall_s < best * 0.9999)
                {
                    best = st.wall_s;
                    if (share)
                        *share = st.little_share();
                }
            }
        return best;
    }

    void test_learner()
    {
        std::printf(
            "3. loop_learner on a simulated Spark (share, then schemes)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        struct cse
        {
            char const* name;
            sim s;
            chalpx::loop_kind kind;
            chalpx::scheme want;    // the scheme the learner should end on
            bool any = false;    // flat: every scheme is as fast (any is right)
        };
        cse cases[] = {
            {"compute (LITTLE 0.36x)",
                {1000, 360, 1.0, 0, {0, 0}, {1, 1, 1, 1}},
                chalpx::loop_kind::compute, chalpx::scheme::block_rule},
            {"latency (0.72x)", {1000, 720, 1.0, 0, {0, 0}, {1, 1, 1, 1}},
                chalpx::loop_kind::latency, chalpx::scheme::block_rule},
            {"cluster 1 cores 1.6x", {1000, 930, 1.6, 0, {0, 0}, {1, 1, 1, 1}},
                chalpx::loop_kind::stream, chalpx::scheme::block_rule},
            {"stream, one class saturates",
                {1000, 930, 1.0, 9000, {9000, 9000}, {1, 1, 1, 1}},
                chalpx::loop_kind::stream, chalpx::scheme::block_rule, true},
            {"store: no steal 9% faster",
                {1000, 1000, 1.0, 11000, {6000, 8500}, {1, 0.91, 0.97, 0.97}},
                chalpx::loop_kind::store, chalpx::scheme::block_nosteal},
            {"store: stripes 15% faster",
                {1000, 1000, 1.0, 11000, {6000, 8500}, {1, 0.95, 0.9, 0.85}},
                chalpx::loop_kind::store, chalpx::scheme::striped},
            {"gather: LITTLE slows big",
                {1000, 500, 1.0, 9000, {20000, 4000}, {1, 1.2, 1.05, 1.05}},
                chalpx::loop_kind::gather, chalpx::scheme::block_rule},
        };
        std::uint32_t const n = 20000;
        for (auto const& c : cases)
        {
            double const best = oracle(m, c.s, n);
            for (bool with_kind : {false, true})
            {
                chalpx::learn_options o = test_opts();
                if (with_kind)
                    o.kind = c.kind;
                outcome const r = learn_on(m, c.s, n, o);
                double const slow = r.time / best;
                char buf[260];
                std::snprintf(buf, sizeof buf,
                    "%-29s %-6s -> share %.3f %-13s %.3fx oracle, %2d calls, %2zu points",
                    c.name, with_kind ? "+kind" : "", r.share,
                    chalpx::name(r.sch), slow, r.calls, r.tried);
                expect(slow < 1.03 && (c.any || r.sch == c.want), buf);
            }
        }
        {
            // the compiler's kind must make compute loops cheaper to learn
            sim const s{1000, 360, 1.0, 0, {0, 0}, {1, 1, 1, 1}};
            chalpx::learn_options o = test_opts();
            int const plain = learn_on(m, s, n, o).calls;
            o.kind = chalpx::loop_kind::compute;
            int const kinded = learn_on(m, s, n, o).calls;
            expect(kinded * 2 <= plain,
                "compute loop: kind cuts learning from " +
                    std::to_string(plain) + " to " + std::to_string(kinded) +
                    " calls");
        }
        {
            chalpx::loop_learner L(m, test_opts());
            sim s{1000, 930, 1.6, 0, {0, 0}, {1, 1, 1, 1}};
            for (int call = 0; call != 6; ++call)
            {
                auto const p = L.next(n);
                L.observe(p, s.run(m, p, n), n);
            }
            double const w1 = L.rate(0, 1) / L.rate(0, 0);
            char buf[120];
            std::snprintf(buf, sizeof buf,
                "learned cluster-1 weight %.2f (want 1.60)", w1);
            expect(std::fabs(w1 - 1.6) < 0.05, buf);
        }
        {
            chalpx::learn_options o = test_opts();
            sim s{1e6, 3.6e5, 1, 0, {0, 0},
                {1, 1, 1, 1}};              // 1 us per item on a big core
            std::uint32_t const k = 400;    // ~ 30 us per call
            chalpx::loop_learner L(m, o);
            for (int call = 0; call != 200; ++call)
            {
                auto const p = L.next(k);
                L.observe(p, s.run(m, p, k), k);
            }
            auto const p = L.next(k);
            expect(p.lay != chalpx::layout::block ||
                    (!p.steal[0] && !p.steal[1]) ||
                    L.best_scheme() != chalpx::scheme::block_rule,
                "a 30 us loop: the stealing rule turns stealing off");
        }
    }

    // ------------------------------------------------------------------ 4
    // A 46 us loop (like jacobi) with a hiccup now and then: 1 call in 60 is
    // 4x slower and the calls have 10% noise. The learner must not re-learn
    // on these hiccups. Then the loop really changes (cost x2.5 after 2 s):
    // the learner must re-learn.
    int relearns_on(std::vector<chalpx::member> const& m, bool by_time,
        double change_at_s, int* first_relearn_call, int* calls_out)
    {
        chalpx::learn_options o = test_opts();
        o.probe_min_s = 1e-3;
        o.probe_min_mem_s = 1e-3;
        o.drift_by_time = by_time;
        chalpx::loop_learner L(m, o);
        // n items, 46 us per call on 20 cores
        sim s;
        std::uint32_t const n = 256;
        s.big = n / 20.0 / 46e-6;
        s.little = s.big * 0.6;
        s.overhead = 2e-6;
        std::mt19937 rng(5);
        std::normal_distribution<double> noise(1.0, 0.10);
        double clock = 0;
        int first = -1, call = 0;
        for (; clock < 4.0; ++call)
        {
            auto const p = L.next(n);
            sim t = s;
            if (change_at_s > 0 && clock > change_at_s)
            {
                t.big /= 2.5;
                t.little /= 2.5;
            }
            auto st = t.run(m, p, n);
            double const f =
                std::max(0.5, noise(rng)) * (call % 60 == 59 ? 4.0 : 1.0);
            st.wall_s *= f;
            for (auto& b : st.busy_s)
                b *= f;
            clock += st.wall_s;
            int const before = L.relearns();
            L.observe(p, st, n);
            if (L.relearns() > before && first < 0 && clock > change_at_s)
                first = call;
        }
        if (first_relearn_call)
            *first_relearn_call = first;
        if (calls_out)
            *calls_out = call;
        return L.relearns();
    }

    void test_drift()
    {
        std::printf("4. drift on a 46 us loop with hiccups\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        int calls = 0;
        int const old_r = relearns_on(m, false, -1, nullptr, &calls);
        int const new_r = relearns_on(m, true, -1, nullptr, &calls);
        expect(new_r == 0,
            "4 s, no change: learner v3 (10 ms windows) re-learns " +
                std::to_string(new_r) + "x; learner v2 (calls) " +
                std::to_string(old_r) + "x, over " + std::to_string(calls) +
                " calls");
        int first = -1;
        int const real = relearns_on(m, true, 2.0, &first, &calls);
        expect(real >= 1 && real <= 3 && first >= 0,
            "cost x2.5 after 2 s: learner v3 re-learns " +
                std::to_string(real) + "x (first at call " +
                std::to_string(first) + ")");
    }

    // ------------------------------------------------------------------ 7
    // Measured curves (l3_sweep.hpp) with noise as seen on a shared node:
    // 3% per call, and 1 call in 25 hit by a hiccup that makes it 1.3-3x
    // slower (another service waking up). Many trials per loop with different noise:
    // how far from the curve's best does each learner end up?
    struct surface
    {
        l3_curve const* c = nullptr;
        double ratio =
            0.5;    // per-core speed LITTLE / big (for the busy times)
        double scale = 1.0;    // multiplies every time
        mutable std::mt19937 rng{1};
        bool noisy = true;

        // the true time (ms) at LITTLE share f with scheme s (linear between points)
        double truth(double f, int s) const
        {
            f = std::clamp(f, 0.0, 1.0);
            double const x = f * 10;
            int const i = std::min(9, int(x));
            double const w = x - i;
            return scale * ((1 - w) * c->ms[s][i] + w * c->ms[s][i + 1]);
        }
        double best() const
        {
            double b = 1e30;
            for (int s = 0; s != 4; ++s)
                for (int i = 0; i <= 1000; ++i)
                    b = std::min(b, truth(i / 1000.0, s));
            return b;
        }

        chalpx::call_stats run(std::vector<chalpx::member> const& ms,
            chalpx::split_plan const& p, std::uint32_t n) const
        {
            chalpx::call_stats s;
            auto const first = chalpx::make_first(ms, p, n);
            std::uint32_t const S = std::uint32_t(2 * ms.size());
            chalpx::stripe_map const sm(n, S, first[10]);
            for (std::size_t k = 0; k != ms.size(); ++k)
                s.class_items[chalpx::ci(ms[k].cls)] += first[k + 1] - first[k];
            int const sch = sim::scheme_of(p);
            double t = truth(s.little_share(), sch) * 1e-3;
            if (noisy)
            {
                std::lognormal_distribution<double> ln(0.0, 0.03);
                std::uniform_real_distribution<double> u(0, 1);
                t *= ln(rng);
                if (u(rng) < 0.04)
                    t *= 1.3 + 1.7 * u(rng);
            }
            s.wall_s = t;
            s.items.resize(ms.size());
            s.busy_s.resize(ms.size());
            double mx = 0;
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                s.items[k] = first[k + 1] - first[k];
                double const sp =
                    ms[k].cls == chalpx::core_class::big ? 1.0 : ratio;
                s.busy_s[k] = s.items[k] / sp;
                mx = std::max(mx, s.busy_s[k]);
            }
            for (auto& b : s.busy_s)
                b = mx > 0 ? b / mx * t * 0.95 : 0;
            s.lay = p.lay;
            return s;
        }
    };

    struct trial
    {
        double regret =
            0;    // true time of the chosen point / the curve's best
        int calls = 0;
        double learn_ms = 0;
    };

    trial learn_surface(std::vector<chalpx::member> const& m, surface const& sf,
        chalpx::learn_options o)
    {
        chalpx::loop_learner L(m, o);
        std::uint32_t const n = 2000;
        for (int call = 0; call != 20000 &&
             L.current_phase() != chalpx::loop_learner::phase::exploit;
             ++call)
        {
            auto const p = L.next(n);
            L.observe(p, sf.run(m, p, n), n);
        }
        // the true time of what it chose
        auto const p = L.next(n);
        surface quiet = sf;
        quiet.noisy = false;
        auto const st = quiet.run(m, p, n);
        trial t;
        t.regret = st.wall_s * 1e3 / sf.best();
        t.calls = L.learning_calls();
        t.learn_ms = L.learning_s() * 1e3;
        return t;
    }

    void test_noisy_curves()
    {
        std::printf(
            "7. the learners on the measured curves, with shared-node-like noise (60 trials per loop)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        std::printf("  %-8s %-9s | %-38s | %-38s\n", "loop", "kind",
            "median/worst/>5% off, cost", "median/worst/>5% off, cost");
        double g3 = 0, g4 = 0, w3 = 1, w4 = 1;
        int n3 = 0, n4 = 0, loops = 0;
        for (auto const& c : l3_sweep)
        {
            chalpx::loop_kind const k = kern_kind(c.loop);
            chalpx::kind_profile const kp = chalpx::kind_base_profile(k);
            surface sf;
            sf.c = &c;
            sf.ratio = kp.little_per_big > 0 ? kp.little_per_big : 0.6;
            std::vector<double> r[2];
            int calls[2] = {0, 0};
            double lms[2] = {0, 0};
            int over[2] = {0, 0};
            for (int v = 0; v != 2; ++v)
                for (int t = 0; t != 60; ++t)
                {
                    sf.rng.seed(std::uint32_t(1000 * t + 7));
                    chalpx::learn_options o = test_opts();
                    o.probe_min_s = 1e-3;
                    o.probe_min_mem_s = 5e-3;
                    if (v == 0)
                        o = chalpx::learner_v3_options(o);
                    trial const x = learn_surface(m, sf, o);
                    r[v].push_back(x.regret);
                    calls[v] += x.calls;
                    lms[v] += x.learn_ms;
                    over[v] += x.regret > 1.05;
                }
            double med[2], worst[2];
            for (int v = 0; v != 2; ++v)
            {
                std::sort(r[v].begin(), r[v].end());
                med[v] = r[v][r[v].size() / 2];
                worst[v] = r[v].back();
            }
            std::printf(
                "  %-8s %-9s | %.3f / %.3f / %2d, %4d calls %4.0f ms | %.3f / %.3f / %2d, %4d calls %4.0f ms\n",
                c.loop, chalpx::name(k), med[0], worst[0], over[0],
                calls[0] / 60, lms[0] / 60, med[1], worst[1], over[1],
                calls[1] / 60, lms[1] / 60);
            g3 += std::log(med[0]);
            g4 += std::log(med[1]);
            w3 = std::max(w3, worst[0]);
            w4 = std::max(w4, worst[1]);
            n3 += over[0];
            n4 += over[1];
            ++loops;
        }
        char buf[200];
        std::snprintf(buf, sizeof buf,
            "learner v6 lands closer: median regret geomean %.3f vs %.3f, >5%% off in %d vs %d of %d trials, worst %.2f vs %.2f",
            std::exp(g4 / loops), std::exp(g3 / loops), n4, n3, 60 * loops, w4,
            w3);
        expect(
            n4 * 2 <= n3 && std::exp(g4 / loops) <= std::exp(g3 / loops), buf);
    }

    // ------------------------------------------------------------------ 8
    // mandel is a latency loop with a data-dependent trip count. Without
    // the plugin's "uneven" flag, learn-kind skips the scheme stage for
    // latency loops and misses the dealt schemes' 7-20%; with it, it keeps them.
    void test_uneven()
    {
        std::printf("8. latency kind + uneven trip counts (mandel's curves)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        surface sf;
        for (auto const& c : l3_sweep)
            if (std::string(c.loop) == "mandel")
                sf.c = &c;
        sf.ratio = 0.72;
        double reg[2] = {0, 0};
        for (int v = 0; v != 2; ++v)
        {
            std::vector<double> r;
            for (int t = 0; t != 30; ++t)
            {
                sf.rng.seed(std::uint32_t(77 * t + 3));
                chalpx::learn_options o = test_opts();
                o.probe_min_s = 1e-3;
                o.kind = chalpx::loop_kind::latency;
                o.uneven = v == 1;
                r.push_back(learn_surface(m, sf, o).regret);
            }
            std::sort(r.begin(), r.end());
            reg[v] = r[r.size() / 2];
        }
        char buf[160];
        std::snprintf(buf, sizeof buf,
            "learn-kind on mandel: median %.3fx the best without the flag, %.3fx with it",
            reg[0], reg[1]);
        expect(reg[1] < reg[0] * 0.95 && reg[1] < 1.05, buf);
    }

    // ------------------------------------------------------------------ 9
    // Phased test: fma and store take turns every second and take the SAME
    // time per call, so a time-only drift test sees nothing. The per-core
    // speed ratio LITTLE/big changes (0.36 -> ~1), and the ratio watch sees it.
    int phased_relearns(std::vector<chalpx::member> const& m, bool watch_ratio,
        double* fma_ms, double* store_ms)
    {
        l3_curve const *cf = nullptr, *cs = nullptr;
        for (auto const& c : l3_sweep)
        {
            if (std::string(c.loop) == "fma")
                cf = &c;
            if (std::string(c.loop) == "store")
                cs = &c;
        }
        surface a, b;
        a.c = cf;
        a.ratio = 0.36;
        b.c = cs;
        b.ratio = 1.0;
        // scale the store phase so both phases take the same time at the fma best
        a.scale = 0.55 / a.best();
        b.scale = 1.0;
        b.scale = a.truth(0.27, 0) / b.truth(0.27, 0);
        chalpx::learn_options o = test_opts();
        o.probe_min_s = 1e-3;
        o.probe_min_mem_s = 5e-3;
        o.watch_ratio = watch_ratio;
        chalpx::loop_learner L(m, o);
        std::uint32_t const n = 2000;
        double clock = 0, tf = 0, ts = 0;
        int nf = 0, ns = 0;
        while (clock < 8.0)
        {
            bool const store = int(clock) % 2 == 1;
            surface const& s = store ? b : a;
            auto const p = L.next(n);
            auto const st = s.run(m, p, n);
            clock += st.wall_s;
            (store ? ts : tf) += st.wall_s;
            ++(store ? ns : nf);
            L.observe(p, st, n);
        }
        *fma_ms = tf / nf * 1e3;
        *store_ms = ts / ns * 1e3;
        return L.relearns_by_ratio() + (L.relearns() - L.relearns_by_ratio());
    }

    void test_ratio_drift()
    {
        std::printf(
            "9. drift that changes the best split but not the time (the phased test)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        double f3, s3, f4, s4;
        int const r3 = phased_relearns(m, false, &f3, &s3);
        int const r4 = phased_relearns(m, true, &f4, &s4);
        char buf[220];
        std::snprintf(buf, sizeof buf,
            "8 s, 7 changes: time only re-learns %d x (fma %.3f, store %.3f ms); time + ratio %d x (fma %.3f, store %.3f ms)",
            r3, f3, s3, r4, f4, s4);
        expect(r4 >= 5 && r4 > r3 && s4 < 0.8 * s3, buf);
    }

    // ================================================================
    // ----------------------------------------------------------------- 10
    // fewer writers and chunks of g items: still every item exactly once
    void test_runner5()
    {
        std::printf(
            "10. split_runner with grains and fewer writers (every item exactly once)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms, {chalpx::victim_mode::cluster_first, true});
        // which members take part with 4 of 10: two per cluster?
        {
            chalpx::split_plan p;
            p.active[0] = 4;
            p.active[1] = 7;
            auto const on = chalpx::active_mask(R.members(), p);
            int cnt[2][2] = {};
            for (std::size_t k = 0; k != on.size(); ++k)
                if (on[k])
                    ++cnt[chalpx::ci(R.members()[k].cls)]
                         [R.members()[k].cluster];
            char buf[160];
            std::snprintf(buf, sizeof buf,
                "4 big writers = %d + %d per cluster, 7 LITTLE = %d + %d",
                cnt[0][0], cnt[0][1], cnt[1][0], cnt[1][1]);
            expect(cnt[0][0] == 2 && cnt[0][1] == 2 &&
                    cnt[1][0] + cnt[1][1] == 7 &&
                    std::abs(cnt[1][0] - cnt[1][1]) == 1,
                buf);
        }
        int bad = 0, cases = 0, idle_ran = 0;
        for (chalpx::layout lay : {chalpx::layout::block,
                 chalpx::layout::shared, chalpx::layout::striped})
            for (std::uint32_t g : {1u, 3u, 8u, 40u})
                for (int a : {0, 1, 4, 9})
                {
                    ++cases;
                    chalpx::split_plan p;
                    p.lay = lay;
                    p.grain[0] = p.grain[1] = g;
                    p.active[0] = std::uint8_t(a);
                    p.active[1] = std::uint8_t(a == 9 ? 3 : a);
                    p.set_class(chalpx::core_class::little, 0.7);
                    p.steal[0] = p.steal[1] = g != 3;
                    std::uint32_t const n = 1013 + g;
                    std::vector<std::atomic<int>> seen(n);
                    for (auto& x : seen)
                        x = 0;
                    auto s = R.run(p, n, 1, thread_launch{},
                        [&](std::uint32_t b, std::uint32_t e) {
                            for (std::uint32_t i = b; i != e; ++i)
                                seen[i].fetch_add(1);
                        });
                    int wrong = 0;
                    for (auto& x : seen)
                        wrong += x.load() != 1;
                    auto const on = chalpx::active_mask(R.members(), p);
                    for (std::size_t k = 0; k != on.size(); ++k)
                        idle_ran += !on[k] && s.items[k] != 0;
                    bad += wrong != 0;
                }
        expect(bad == 0 && idle_ran == 0,
            std::to_string(cases) +
                " (layout, grain, writers) cases: every item once, and cores that sit out run nothing");
    }

    // ----------------------------------------------------------------- 11+
    // A surface with every learner dimension: time(f, scheme, grain, writers).
    // Noise: 3% per call, 1 call in 25 a hiccup (1.3-3x), and, if bursty,
    // slow periods: the clock is cut into 10 ms windows and 1 in 5 windows
    // runs 1.3x slower (a co-runner such as vLLM waking up for a while).
    struct surface5
    {
        std::function<double(
            double f, int sch, std::uint32_t g, int a0, int a1)>
            truth;    // ms
        // optional: when each class finishes, as a fraction of the call (big, LITTLE)
        std::function<std::pair<double, double>(double f, int a0, int a1)>
            finish;
        // optional: the per-call spread (lognormal sigma) at grain g; default 3%
        std::function<double(std::uint32_t g)> sigma;
        double ratio = 0.6;
        bool noisy = true, bursty = false;
        mutable std::mt19937 rng{1};
        mutable double clock = 0;
        std::uint32_t burst_seed = 0;

        double best() const
        {
            double b = 1e30;
            for (int s = 0; s != 4; ++s)
                for (std::uint32_t g : {1u, 2u, 4u, 8u, 16u, 32u})
                    for (int a0 : {0, 4, 7})
                        for (int a1 : {0, 4, 7})
                            for (int i = 0; i <= 200; ++i)
                                b = std::min(b, truth(i / 200.0, s, g, a0, a1));
            return b;
        }

        chalpx::call_stats run(std::vector<chalpx::member> const& ms,
            chalpx::split_plan const& p, std::uint32_t n) const
        {
            chalpx::call_stats s;
            auto const first = chalpx::make_first(ms, p, n);
            for (std::size_t k = 0; k != ms.size(); ++k)
                s.class_items[chalpx::ci(ms[k].cls)] += first[k + 1] - first[k];
            std::uint32_t const g =
                std::max<std::uint32_t>(1, std::max(p.grain[0], p.grain[1]));
            double t = truth(s.little_share(), sim::scheme_of(p), g,
                           p.active[0], p.active[1]) *
                1e-3;
            if (noisy)
            {
                std::lognormal_distribution<double> ln(
                    0.0, sigma ? sigma(g) : 0.03);
                std::uniform_real_distribution<double> u(0, 1);
                t *= ln(rng);
                if (u(rng) < 0.04)
                    t *= 1.3 + 1.7 * u(rng);
                if (bursty)
                {
                    std::uint32_t h =
                        std::uint32_t(clock / 10e-3) * 2654435761u ^
                        burst_seed * 40503u;
                    h ^= h >> 13;
                    h *= 0x5bd1e995u;
                    h ^= h >> 15;
                    if (h % 5 == 0)
                        t *= 1.3;
                }
            }
            clock += t;
            s.wall_s = t;
            s.items.resize(ms.size());
            s.busy_s.resize(ms.size());
            double mx = 0;
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                s.items[k] = first[k + 1] - first[k];
                double const sp =
                    ms[k].cls == chalpx::core_class::big ? 1.0 : ratio;
                s.busy_s[k] = s.items[k] / sp;
                mx = std::max(mx, s.busy_s[k]);
            }
            for (auto& b : s.busy_s)
                b = mx > 0 ? b / mx * t * 0.95 : 0;
            double fin[2] = {1, 1};
            if (finish)
            {
                auto const x =
                    finish(s.little_share(), p.active[0], p.active[1]);
                double const m2 = std::max(x.first, x.second);
                fin[0] = m2 > 0 ? x.first / m2 : 1;
                fin[1] = m2 > 0 ? x.second / m2 : 1;
            }
            for (int c = 0; c != 2; ++c)
                s.done_s[c] = s.class_items[c] ? t * fin[c] : 0;
            s.lay = p.lay;
            return s;
        }
    };

    struct trial5
    {
        double regret = 0;
        int calls = 0;
        double learn_ms = 0;
        std::size_t points = 0;
        std::uint32_t g = 0;
        int a0 = 0, a1 = 0, cliff = -1;
        double f = 0;
    };

    trial5 learn5(std::vector<chalpx::member> const& m, surface5 const& sf,
        chalpx::learn_options o, double best)
    {
        chalpx::loop_learner L(m, o);
        std::uint32_t const n = 2000;
        sf.clock = 0;
        for (int call = 0; call != 40000 &&
             L.current_phase() != chalpx::loop_learner::phase::exploit;
             ++call)
        {
            auto const p = L.next(n);
            L.observe(p, sf.run(m, p, n), n);
        }
        auto const p = L.next(n);
        surface5 quiet = sf;
        quiet.noisy = false;
        auto const st = quiet.run(m, p, n);
        trial5 t;
        t.regret = st.wall_s * 1e3 / best;
        t.calls = L.learning_calls();
        t.learn_ms = L.learning_s() * 1e3;
        t.points = L.probes().size();
        t.g = std::max(1u, L.best_grain());
        t.a0 = L.best_active(0);
        t.a1 = L.best_active(1);
        t.cliff = L.cliff_moved();
        t.f = L.best_share();
        return t;
    }

    chalpx::learn_options opts5(
        chalpx::loop_kind k = chalpx::loop_kind::unknown)
    {
        chalpx::learn_options o = test_opts();
        o.probe_min_s = 1e-3;
        o.probe_min_mem_s = 5e-3;
        o.kind = k;
        return o;
    }

    struct summary
    {
        double med = 0, worst = 0;
        int over = 0, calls = 0;
        double ms = 0;
    };
    summary summarize(std::vector<trial5> const& v)
    {
        summary s;
        std::vector<double> r;
        for (auto const& t : v)
        {
            r.push_back(t.regret);
            s.over += t.regret > 1.05;
            s.calls += t.calls;
            s.ms += t.learn_ms;
        }
        std::sort(r.begin(), r.end());
        s.med = r[r.size() / 2];
        s.worst = r.back();
        s.calls /= int(v.size());
        s.ms /= double(v.size());
        return s;
    }

    // 11. the two new dimensions, on surfaces where they matter
    void test_grain_writers()
    {
        std::printf(
            "11. grain and writers on surfaces where they matter (30 trials each)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        // (a) a store loop: big cores write fastest with 4 writers;
        //     LITTLE scale linearly. Bandwidth (GB/s) per class by writers:
        auto big_bw = [](int a) {
            return a <= 4 ? 21.0 * a : 84.0 - 6.0 * (a - 4);
        };
        auto lit_bw = [](int a) { return 15.0 * a; };
        surface5 store_sf;
        store_sf.ratio = 1.0;
        store_sf.truth = [&](double f, int sch, std::uint32_t g, int a0,
                             int a1) {
            double const bytes =
                64.0;    // MiB per call, in units that give ~0.3-0.6 ms
            int const nb = a0 ? a0 : 10, nl = a1 ? a1 : 10;
            double const tb = f < 1 ? (1 - f) * bytes / big_bw(nb) : 0;
            double const tl = f > 0 ? f * bytes / lit_bw(nl) : 0;
            double const fac = sch == 0 ? 1.03 :
                sch == 1                ? 1.0 :
                                          (g >= 4 ? 1.01 : 1.08);
            return std::max(tb, tl) * fac + 0.01;
        };
        store_sf.finish = [&](double f, int a0, int a1) {
            int const nb = a0 ? a0 : 10, nl = a1 ? a1 : 10;
            return std::make_pair(
                (1 - f) * 64.0 / big_bw(nb), f * 64.0 / lit_bw(nl));
        };
        // (b) a stream loop where dealt chunks of 8-16 items beat own ranges
        //     by 12% (the HPX question of 18.8), and fewer writers
        //     only cost
        auto gfac = [](std::uint32_t g) {
            return g <= 1 ? 1.15 :
                g == 2    ? 1.08 :
                g == 4    ? 1.0 :
                g == 8    ? 0.88 :
                g == 16   ? 0.89 :
                g == 32   ? 0.96 :
                            1.05;
        };
        surface5 chunk_sf;
        chunk_sf.ratio = 0.93;
        chunk_sf.truth = [&](double f, int sch, std::uint32_t g, int a0,
                             int a1) {
            double const base = 0.55 +
                0.25 * (f - 0.55) * (f - 0.55);    // a shallow bowl at 0.55
            double const fac = sch == 0 ? 1.0 : sch == 1 ? 1.02 : gfac(g);
            double const wf = (a0 ? 1 + 0.25 * (10 - a0) / 10.0 : 1) *
                (a1 ? 1 + 0.25 * (10 - a1) / 10.0 : 1);
            return base * fac * wf;
        };
        struct cse
        {
            char const* name;
            surface5* sf;
            chalpx::loop_kind kind;
        };
        for (cse c : {cse{"store, big peaks at 4 writers", &store_sf,
                          chalpx::loop_kind::store},
                 cse{"stream, chunks of 8 win by 12%", &chunk_sf,
                     chalpx::loop_kind::stream}})
        {
            double const best = c.sf->best();
            std::vector<trial5> v4, v5;
            int right_dim = 0;
            for (int t = 0; t != 30; ++t)
            {
                c.sf->rng.seed(std::uint32_t(31 * t + 5));
                v4.push_back(learn5(
                    m, *c.sf, chalpx::learner_v4_options(opts5(c.kind)), best));
                c.sf->rng.seed(std::uint32_t(31 * t + 5));
                trial5 const x = learn5(m, *c.sf, opts5(c.kind), best);
                v5.push_back(x);
                right_dim +=
                    c.sf == &store_sf ? x.a0 == 4 : (x.g == 8 || x.g == 16);
            }
            summary const s4 = summarize(v4), s5 = summarize(v5);
            char buf[300];
            std::snprintf(buf, sizeof buf,
                "%-31s learner v4 median %.3fx the best (%d calls), learner v6 %.3fx (%d calls); "
                "learner v6 found the %s in %d of 30",
                c.name, s4.med, s4.calls, s5.med, s5.calls,
                c.sf == &store_sf ? "4 big writers" : "8-16 item chunks",
                right_dim);
            expect(s5.med < 1.03 && s4.med > 1.08 && right_dim >= 24, buf);
        }
    }

    // the measured sweep (l4_sweep.hpp) as a surface5: grain and writers have
    // no effect on these curves except that fewer writers cost time (an
    // honest test: the new stages must not find gains that are not there)
    surface5 l4_surface(l3_curve const& c, double ratio)
    {
        surface5 sf;
        sf.ratio = ratio;
        sf.truth = [&c](double f, int s, std::uint32_t, int a0, int a1) {
            f = std::clamp(f, 0.0, 1.0);
            double const x = f * 10;
            int const i = std::min(9, int(x));
            double const w = x - i;
            double const t = (1 - w) * c.ms[s][i] + w * c.ms[s][i + 1];
            double const wf = (a0 ? 1 + 0.25 * (10 - a0) / 10.0 : 1) *
                (a1 ? 1 + 0.25 * (10 - a1) / 10.0 : 1);
            return t * wf;
        };
        return sf;
    }

    // the plugin's records for the kernel loops (the same on clang 18 and 24)
    chalpx::site_record rec_of(char const* loop)
    {
        struct row
        {
            char const* n;
            chalpx::loop_kind k;
            std::uint32_t flags;
            float flops, ld, st, ind, cf;
        };
        using K = chalpx::loop_kind;
        static constexpr row t[] = {
            {"fma", K::compute, 4, 565, 128, 8, 0, 0.03f},
            {"chain", K::latency, 4, 32, 8, 8, 0, 1.0f},
            {"l2", K::cache, 4 | 16, 512, 2048, 2048, 0, 0},
            {"triad", K::stream, 0, 2, 16, 8, 0, 0},
            {"store", K::store, 0, 2, 0, 8, 0, 0},
            {"gather", K::gather, 0, 8, 96, 8, 64, 1.0f},
            {"jacobi", K::stream, 0, 7, 40, 8, 0, 0},
            {"spmv", K::gather, 1 | 4, 32, 388, 8, 128, 0.5f},
            {"stencil", K::stream, 4, 96, 640, 128, 0, 0},
            {"gemm", K::compute, 4, 32768, 40960, 8192, 0, 0},
            {"nbody", K::compute, 4, 416, 536, 24, 0, 0.12f},
            {"mandel", K::latency, 1 | 4, 2662, 0, 32, 0, 0.96f}};
        chalpx::site_record r{};
        r.magic = chalpx::site_magic;
        for (auto const& x : t)
            if (std::string(x.n) == loop)
            {
                std::snprintf(r.name, sizeof r.name, "%s", loop);
                r.kind = std::uint32_t(x.k);
                r.flags = x.flags;
                r.flops = x.flops;
                r.load_bytes = x.ld;
                r.store_bytes = x.st;
                r.indirect_bytes = x.ind;
                r.chain_fraction = x.cf;
                r.chain_flops = x.cf * x.flops;
                double const b = double(x.ld) + x.st;
                r.intensity = float(b > 0 ? x.flops / b : 1e8);
            }
        return r;
    }

    // 12. measured curves with bursty noise: each learner version, and the
    //     current learner with its pieces changed one at a time
    void test_l4_curves()
    {
        std::printf(
            "12. the learners on the measured curves, iid + BURSTY noise (40 trials per loop)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        struct variant
        {
            char const* name;
            std::function<chalpx::learn_options(
                chalpx::loop_kind, chalpx::site_record const&)>
                make;
        };
        auto kindopts = [](chalpx::loop_kind k, chalpx::site_record const& r) {
            chalpx::learn_options o = opts5(k);
            o.uneven = r.flags & 3;
            o.one_pass = chalpx::model_seed(r).one_pass;
            return o;    // no seed by default (see kind-seed)
        };
        auto seeded = [&](chalpx::loop_kind k, chalpx::site_record const& r) {
            auto o = kindopts(k, r);
            o.seed_share = chalpx::model_seed(r).share;
            return o;
        };
        auto with = [&](auto change) {
            return [=](chalpx::loop_kind k, chalpx::site_record const& r) {
                auto o = kindopts(k, r);
                change(o);
                return o;
            };
        };
        std::vector<variant> vs = {
            {"learn4",
                [](chalpx::loop_kind, chalpx::site_record const&) {
                    return chalpx::learner_v4_options(opts5());
                }},
            {"learn4-kind",
                [&](chalpx::loop_kind k, chalpx::site_record const& r) {
                    auto o = chalpx::learner_v4_options(opts5(k));
                    o.uneven = r.flags & 3;
                    return o;
                }},
            {"learn5-kind",
                [&](chalpx::loop_kind k, chalpx::site_record const& r) {
                    auto o = chalpx::learner_v5_options(kindopts(k, r));
                    o.probe_min_s = 1e-3;
                    return o;
                }},
            {"learn",
                [](chalpx::loop_kind, chalpx::site_record const&) {
                    return opts5();
                }},
            {"kind", kindopts},
            {"kind+cliff",
                with([](chalpx::learn_options& o) { o.cliff = true; })},
            {"kind-noplain", with([](chalpx::learn_options& o) {
                 o.confirm_plain = false;
             })},
            {"kind-noother", with([](chalpx::learn_options& o) {
                 o.writers_other = false;
             })},
            {"kind-seed", seeded},
        };
        int const trials = 40;
        std::printf(
            "  >5%% off out of %d trials (median regret), per loop and learner; last rows: learning calls\n",
            trials);
        std::printf("  %-8s", "loop");
        for (auto const& v : vs)
            std::printf(" %15s", v.name);
        std::printf("\n");
        std::vector<int> tot(vs.size(), 0);
        std::vector<double> calls(vs.size(), 0), gmed(vs.size(), 0);
        std::vector<int> stencil_over(vs.size(), 0), gather_over(vs.size(), 0),
            jacobi_over(vs.size(), 0), store_over(vs.size(), 0);
        int loops = 0;
        for (auto const& c : l4_sweep)
        {
            chalpx::site_record const r = rec_of(c.loop);
            chalpx::loop_kind const k = r.kind_of();
            chalpx::kind_profile const kp = chalpx::kind_base_profile(k);
            surface5 sf =
                l4_surface(c, kp.little_per_big > 0 ? kp.little_per_big : 0.6);
            sf.bursty = true;
            double const best = sf.best();
            std::printf("  %-8s", c.loop);
            for (std::size_t v = 0; v != vs.size(); ++v)
            {
                std::vector<trial5> x;
                for (int t = 0; t != trials; ++t)
                {
                    sf.rng.seed(std::uint32_t(1000 * t + 7));
                    sf.burst_seed = std::uint32_t(t * 7 + 1);
                    x.push_back(learn5(m, sf, vs[v].make(k, r), best));
                }
                summary const s = summarize(x);
                std::printf("  %2d (%.3f) %4d", s.over, s.med, s.calls);
                tot[v] += s.over;
                calls[v] += s.calls;
                gmed[v] += std::log(s.med);
                if (std::string(c.loop) == "stencil")
                    stencil_over[v] = s.over;
                if (std::string(c.loop) == "gather")
                    gather_over[v] = s.over;
                if (std::string(c.loop) == "jacobi")
                    jacobi_over[v] = s.over;
                if (std::string(c.loop) == "store")
                    store_over[v] = s.over;
            }
            std::printf("\n");
            ++loops;
        }
        std::printf("  %-8s", "all");
        for (std::size_t v = 0; v != vs.size(); ++v)
            std::printf("  %3d (%.3f) %4.0f", tot[v], std::exp(gmed[v] / loops),
                calls[v] / loops);
        std::printf(
            "\n  (columns: trials >5%% off, median regret, learning calls)\n");
        // jacobi is left out of the sums: its measured curve falls 25% from
        // share 0 to 0.1, so a share of 0.025 is already "7% off" on the
        // straight line between the two points (the real loop is not that steep)
        auto x = [&](std::size_t v) { return tot[v] - jacobi_over[v]; };
        int const n8 = trials * (loops - 1);
        char buf[300];
        std::snprintf(buf, sizeof buf,
            "without jacobi: learner v6 + kind lands >5%% off in %d of %d trials, learner v5 + kind %d, learner v4 + kind %d "
            "(no kind: learner v6 %d, learner v4 %d)",
            x(4), n8, x(2), x(1), x(3), x(0));
        expect(x(4) <= x(1) && x(3) <= x(0) + 2, buf);
        std::snprintf(buf, sizeof buf,
            "edition 6 pieces, >5%% off without jacobi: all %d, + cliff check %d, no plain point in the confirm %d, "
            "no other-class writers %d (gather: %d / %d / %d / %d)",
            x(4), x(5), x(6), x(7), gather_over[4], gather_over[5],
            gather_over[6], gather_over[7]);
        expect(x(4) <= x(2) + 2, buf);
        std::printf(
            "  note  the seed as an extra coarse point: >5%% off in %d of %d without jacobi (no seed: %d), "
            "store %d vs %d; off by default, measured on the Spark as learn-kind-seed\n",
            x(8), n8, x(4), store_over[8], store_over[4]);
        (void) stencil_over;
    }

    // 13. the seed against the measured best shares
    void test_seed()
    {
        std::printf(
            "13. the record's seed (model.hpp) against the measured best share\n");
        int near = 0, n = 0;
        for (auto const& c : l4_sweep)
        {
            chalpx::site_record const r = rec_of(c.loop);
            chalpx::seed_guess const g = chalpx::model_seed(r);
            // the sweep's best share (any scheme)
            double bt = 1e30, bf = 0;
            for (int s = 0; s != 4; ++s)
                for (int i = 0; i <= 10; ++i)
                    if (c.ms[s][i] < bt)
                    {
                        bt = c.ms[s][i];
                        bf = i / 10.0;
                    }
            if (g.share < 0)
            {
                std::printf(
                    "       %-8s %-8s no seed (%s); measured best %.1f\n",
                    c.loop, chalpx::name(r.kind_of()), g.why, bf);
                continue;
            }
            ++n;
            bool const ok = std::fabs(g.share - bf) <= 0.15;
            near += ok;
            std::printf("       %-8s %-8s seed %.2f, measured best %.1f  %s\n",
                c.loop, chalpx::name(r.kind_of()), g.share, bf,
                ok ? "(within 0.15)" : "(off)");
        }
        expect(near * 2 >= n,
            "the seed is within 0.15 of the measured best on " +
                std::to_string(near) + " of " + std::to_string(n) +
                " loops it guesses");
    }

    // ================================================================
    // ----------------------------------------------------------------- 14
    // graph_runner with plain threads: random graphs and random plans. Every
    // item of every node exactly once, and no item of a node before every
    // item of the nodes it waits for (tickets from one global counter).
    void test_graph_runner()
    {
        std::printf(
            "14. graph_runner on threads: random graphs, random plans\n");
        auto ms = spark_members();
        chalpx::graph_runner G(ms);
        std::mt19937 rng(11);
        int bad_once = 0, bad_order = 0, cases = 0, overlapped = 0;
        std::uint32_t sum_items = 0, sum_class = 0;
        for (int t = 0; t != 60; ++t)
        {
            ++cases;
            std::size_t const N = 1 + rng() % 7;
            chalpx::graph_batch b;
            b.step = "rand";
            std::vector<std::vector<std::atomic<long>>> ticket;
            ticket.reserve(N);
            std::atomic<long> clock{0};
            std::vector<std::uint32_t> ns(N);
            for (std::size_t j = 0; j != N; ++j)
            {
                ns[j] = 50 + rng() % 700;
                if (t % 10 == 9 && j == 1)
                    ns[j] = 0;    // an empty loop must not hang the graph
                ticket.emplace_back(ns[j]);
                for (auto& x : ticket.back())
                    x = -1;
            }
            std::vector<std::atomic<int>> seen_total(N);
            for (std::size_t j = 0; j != N; ++j)
            {
                chalpx::graph_node x;
                x.index = int(j);
                x.name = "n" + std::to_string(j);
                x.n = ns[j];
                for (std::size_t i = 0; i != j; ++i)
                    if (rng() % 3 == 0)
                        x.preds.push_back(int(i));
                auto* tk = &ticket[j];
                auto* ck = &clock;
                x.body = [tk, ck](std::uint32_t lo, std::uint32_t hi) {
                    for (std::uint32_t i = lo; i != hi; ++i)
                    {
                        long const old = (*tk)[i].exchange(ck->fetch_add(1));
                        if (old != -1)
                            (*tk)[i] = -1000000;    // ran twice
                        spin(i);
                    }
                };
                b.nodes.push_back(std::move(x));
            }
            std::vector<chalpx::split_plan> plans(N);
            std::vector<std::uint32_t> chunk(N, 1 + rng() % 4);
            for (std::size_t j = 0; j != N; ++j)
            {
                chalpx::split_plan& p = plans[j];
                int const v = int(rng() % 6);
                double const f = v == 0 ? 0.0 :
                    v == 1              ? 1.0 :
                                          0.1 + 0.8 * (rng() % 100) / 100.0;
                p.set = f <= 0 ? chalpx::core_set::big :
                    f >= 1     ? chalpx::core_set::little :
                                 chalpx::core_set::both;
                if (f > 0 && f < 1)
                    p.set_class(chalpx::core_class::little, f / (1 - f));
                int const l = int(rng() % 3);
                p.lay = l == 0 ? chalpx::layout::block :
                    l == 1     ? chalpx::layout::shared :
                                 chalpx::layout::striped;
                p.steal[0] = rng() % 2;
                p.steal[1] = rng() % 2;
                p.grain[0] = p.grain[1] = rng() % 3 == 0 ? 1 + rng() % 8 : 0;
                if (rng() % 4 == 0)
                    p.active[0] = std::uint8_t(1 + rng() % 9);
                if (rng() % 4 == 0)
                    p.active[1] = std::uint8_t(1 + rng() % 9);
            }
            auto const s = G.run(b, plans, chunk, t % 2 == 0, thread_launch{});
            overlapped += s.overlapped;
            for (std::size_t j = 0; j != N; ++j)
            {
                long lo = 1L << 60, hi = -1;
                for (auto& x : ticket[j])
                {
                    long const v = x.load();
                    if (v < 0)
                        ++bad_once;
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
                sum_items += ns[j];
                sum_class += s.items[0][j] + s.items[1][j];
                for (int p : b.nodes[j].preds)
                {
                    long phi = -1;
                    for (auto& x : ticket[std::size_t(p)])
                        phi = std::max(phi, x.load());
                    if (ns[j] && ns[std::size_t(p)] && phi > lo)
                        ++bad_order;
                }
            }
        }
        expect(bad_once == 0 && sum_items == sum_class,
            std::to_string(cases) +
                " random graphs (1-7 loops, every layout, grain, writers, both scan orders): "
                "every item exactly once");
        expect(bad_order == 0,
            "no item of a loop ran before the last item of a loop it waits for");
        std::printf(
            "       (%d loops started before an earlier loop was done: the graph overlaps loops)\n",
            overlapped);

        // free_nodes: which loops may run next to another one
        chalpx::graph_batch b;
        for (int j = 0; j != 6; ++j)
        {
            chalpx::graph_node x;
            x.index = j;
            b.nodes.push_back(std::move(x));
        }
        // the mp graph: 4 waits for 0, 1; 5 waits for 0, 4
        b.nodes[4].preds = {0, 1};
        b.nodes[5].preds = {0, 4};
        auto const f = chalpx::free_nodes(b);
        chalpx::graph_batch c;
        for (int j = 0; j != 3; ++j)
        {
            chalpx::graph_node x;
            x.index = j;
            c.nodes.push_back(std::move(x));
        }
        c.nodes[1].preds = {0};
        c.nodes[2].preds = {1};    // a chain: nothing is free
        auto const g = chalpx::free_nodes(c);
        expect(f == std::vector<char>{1, 1, 1, 1, 1, 1} &&
                g == std::vector<char>{0, 0, 0},
            "free nodes: every loop of mp's graph may run next to another; none of a chain");
    }

    // ----------------------------------------------------------------- 15
    // graph_driver with records written by hand (the plugin's format, in this
    // binary's chalpx_graph section). Step "t-drv":
    //   0 a(X)        writes X
    //   1 c(Z)        writes Z
    //   2 d(W)        writes W; "may alias" 1 (Z and W have one type)
    //   3 b(X, Y)     reads X, writes Y: waits for 0 (RAW); a statement after
    //                 it reads Y: flush 0x8
    //   4 e(Y, X)     reads Y, writes X: waits for 0 (WAW), 3 (RAW)
    struct drv_data
    {
        std::vector<int> v = std::vector<int>(8, 0);
    };
    [[gnu::noinline]] void drv_w(drv_data& x, std::uint32_t, std::uint32_t)
    {
        x.v[0] += 1;
    }
    [[gnu::noinline]] void drv_rw(
        drv_data const& in, drv_data& out, std::uint32_t, std::uint32_t)
    {
        out.v[1] = in.v[0] + 1;
    }

}    // namespace

#define DRV(id, idx, loopname, deps, alias, flush, writes, nargs, ...)                                         \
    CHALPX_GRAPH_RECORD(id) = {chalpx::graph_magic, chalpx::graph_version, "t-drv", loopname, idx, 5,   \
        deps, alias, flush, writes, nargs, idx == 4 ? 2u : 0u, {__VA_ARGS__}, {}}
DRV(drv0, 0, "a", 0, 0, 0, 1, 1, 0);
DRV(drv1, 1, "c", 0, 0, 0, 1, 1, 0);
DRV(drv2, 2, "d", 0x2, 0x2, 0, 1, 1, 0, chalpx::edge_alias);
DRV(drv3, 3, "b", 0x1, 0, 0x8, 2, 2, chalpx::edge_raw);
DRV(drv4, 4, "e", 0x9, 0, 0, 2, 2, chalpx::edge_waw, 0, 0, chalpx::edge_raw);
#undef DRV

namespace {

    // runs a batch in program order, checks every pred is earlier, logs "0 1 2<1 3<0"
    std::string run_logged(chalpx::graph_batch& b)
    {
        std::string s = b.sequential ? "seq[" : "[";
        for (std::size_t j = 0; j != b.nodes.size(); ++j)
        {
            auto& x = b.nodes[j];
            s += (j ? " " : "") + std::to_string(x.index);
            for (int p : x.preds)
                s += "<" + std::to_string(b.nodes[std::size_t(p)].index);
            x.body(0, x.n);
        }
        return s + "]";
    }

    std::string drive(bool use_graph, bool check_alias, bool flush_all,
        bool same_zw = false, char const* name2 = "d",
        char const* step = "t-drv", int* dropped = nullptr)
    {
        std::string log;
        chalpx::graph_driver D(
            [&](chalpx::graph_batch& b) { log += run_logged(b); }, use_graph,
            check_alias, flush_all);
        drv_data X, Y, Z, W;
        D.begin(step);
        chalpx::step_runner& R = D;
        R.loop("a", 4, drv_w, X);
        R.loop("c", 4, drv_w, Z);
        R.loop(name2, 4, drv_w, same_zw ? Z : W);
        R.loop("b", 4, drv_rw, X, Y);
        log += " stmt ";    // the statement after loop 3 (it reads Y)
        R.loop("e", 4, drv_rw, Y, X);
        R.end();
        if (dropped)
            *dropped = D.alias_dropped();
        return log;
    }

    void test_graph_driver()
    {
        std::printf(
            "15. graph_driver with hand-written records (what runs together, what waits)\n");
        int dropped = 0;
        std::string s = drive(true, true, true, false, "d", "t-drv", &dropped);
        expect(s == "[0 1 2 3<0] stmt [4]" && dropped == 1,
            "default: the statement runs every held loop first, Z and W differ so 2 does not wait for 1: " +
                s);
        s = drive(true, true, false);
        expect(s == "[0 3<0] stmt [1 2 4]",
            "minimal flush: only 3 and what it waits for; the rest later: " +
                s);
        s = drive(true, false, true);
        expect(s == "[0 1 2<1 3<0] stmt [4]",
            "no address check: the may-alias edge stays: " + s);
        s = drive(true, true, true, true);
        expect(s == "[0 1 2<1 3<0] stmt [4]",
            "Z passed twice: the address check keeps the edge: " + s);
        s = drive(false, true, true);
        expect(s == "seq[0]seq[1]seq[2]seq[3] stmt seq[4]",
            "no graph: every loop alone, at once: " + s);
        s = drive(true, true, true, false, "dd");
        expect(s == "[0 1]seq[2]seq[3] stmt seq[4]",
            "loop 2 is not the loop the plugin saw: what is held runs, then everything as written: " +
                s);
        s = drive(true, true, true, false, "d", "no-such-step");
        expect(s == "seq[0]seq[1]seq[2]seq[3] stmt seq[4]",
            "a step without records runs as written: " + s);
    }

    // ----------------------------------------------------------------- 16
    // graph_learner on a model of a batch of independent loops: the two
    // classes work through their parts at the same time, so the batch takes
    // max(big work, LITTLE work) plus a start cost; one after the other it is
    // the sum of each loop's best alone time plus a start cost per loop.
    // Noise 3% per call. The learner gets each loop's class times with an
    // error (as its loops' learners would measure them).
    struct batch_model
    {
        std::vector<double> tb, tl;    // ms of each loop on each class alone
        double start = 0.03;           // ms per run (seq: per loop)
        double interfere =
            1.0;    // graph slower by this factor (memory loops fighting)
        mutable std::mt19937 rng{3};
        bool noisy = true;

        double alone(std::size_t j) const
        {
            return tb[j] * tl[j] / (tb[j] + tl[j]);
        }
        double truth(chalpx::graph_point const& p) const
        {
            if (p.seq)
            {
                double t = 0;
                for (std::size_t j = 0; j != tb.size(); ++j)
                    t += alone(j) + start;
                return t;
            }
            double B = 0, L = 0;
            for (std::size_t j = 0; j != tb.size(); ++j)
            {
                B += (1 - p.f[j]) * tb[j];
                L += p.f[j] * tl[j];
            }
            return std::max(B, L) * interfere + start;
        }
        // one call: wall time and when each class finished (ms)
        double sample(chalpx::graph_point const& p, double* big = nullptr,
            double* little = nullptr) const
        {
            double t = truth(p);
            double f = 1;
            if (noisy)
            {
                std::lognormal_distribution<double> ln(0.0, 0.03);
                f = ln(rng);
                t *= f;
            }
            if (big && little && !p.seq)
            {
                double B = 0, L = 0;
                for (std::size_t j = 0; j != tb.size(); ++j)
                {
                    B += (1 - p.f[j]) * tb[j];
                    L += p.f[j] * tl[j];
                }
                *big = B * interfere * f;
                *little = L * interfere * f;
            }
            return t;
        }
        // the best point: seq, or the balanced split (fractional knapsack
        // is exact for this model)
        double best() const
        {
            std::size_t const N = tb.size();
            std::vector<std::size_t> o(N);
            for (std::size_t j = 0; j != N; ++j)
                o[j] = j;
            std::sort(o.begin(), o.end(),
                [&](auto a, auto b) { return tl[a] / tb[a] < tl[b] / tb[b]; });
            chalpx::graph_point p;
            p.f.assign(N, 0.0);
            double B = 0, L = 0;
            for (double x : tb)
                B += x;
            for (std::size_t j : o)
            {
                if (B - tb[j] >= L + tl[j])
                {
                    p.f[j] = 1;
                    B -= tb[j];
                    L += tl[j];
                    continue;
                }
                p.f[j] = (B - L) / (tb[j] + tl[j]);
                break;
            }
            chalpx::graph_point s;
            s.seq = true;
            return std::min(truth(p), truth(s));
        }
    };

    struct graph_trial
    {
        double regret = 0;
        int calls = 0;
        bool seq = false;
        std::size_t points = 0;
    };

    graph_trial learn_graph(batch_model const& m, double model_error,
        bool use_model, std::uint32_t seed, bool graph_v6 = false)
    {
        std::size_t const N = m.tb.size();
        std::mt19937 er(seed);
        std::uniform_real_distribution<double> u(
            1 - model_error, 1 + model_error);
        std::vector<double> alone(N), tb(N), tl(N);
        for (std::size_t j = 0; j != N; ++j)
        {
            alone[j] =
                m.tl[j] / (m.tb[j] + m.tl[j]);    // the loop's own best share
            tb[j] = m.tb[j] * u(er);
            tl[j] = m.tl[j] * u(er);
        }
        chalpx::graph_learn_options o;
        if (graph_v6)
            o = chalpx::graph_v6_options(o);
        o.probe_min_s = 0;
        o.confirm_min_s = 0;
        o.model = use_model;
        chalpx::graph_learner L(alone, std::vector<char>(N, 1), o, tb, tl);
        m.rng.seed(seed);
        for (int c = 0; c != 5000 && !L.done(); ++c)
        {
            double b = -1, l = -1;
            double const t = m.sample(L.next(), &b, &l);
            L.observe(t * 1e-3, b * 1e-3, l * 1e-3);
        }
        graph_trial t;
        t.regret = m.truth(L.best()) / m.best();
        t.calls = L.learning_calls();
        t.seq = L.best().seq;
        t.points = L.probes().size();
        return t;
    }

    void test_graph_learner()
    {
        std::printf(
            "16. graph_learner on a model of a batch (30 trials, the learner's class times 15%% off)\n");
        struct cse
        {
            char const* name;
            batch_model m;
            bool want_seq;
        };
        std::vector<cse> cases;
        {
            batch_model m;
            m.tb = {1.0,
                1.0};    // a compute loop (LITTLE 0.36x) next to a stream loop (0.93x)
            m.tl = {2.78, 1.075};
            cases.push_back({"compute next to stream", m, false});
        }
        {
            batch_model
                m;    // mp-like: six loops of four kinds, all independent
            m.tb = {0.8, 1.6, 0.4, 0.9, 0.5, 0.3};
            m.tl = {0.9, 2.3, 0.45, 1.2, 0.55, 0.33};
            cases.push_back({"six loops, four kinds", m, false});
        }
        {
            batch_model
                m;    // two memory loops that slow each other down by 40%
            m.tb = {1.0, 1.0};
            m.tl = {1.07, 1.1};
            m.interfere = 1.4;
            cases.push_back({"two memory loops that fight", m, true});
        }
        for (auto const& c : cases)
        {
            std::vector<double> r[2];
            int calls[2] = {0, 0}, seqs[2] = {0, 0};
            for (int v = 0; v != 2; ++v)
                for (int t = 0; t != 30; ++t)
                {
                    graph_trial const x = learn_graph(
                        c.m, 0.15, v == 1, std::uint32_t(100 + 17 * t));
                    r[v].push_back(x.regret);
                    calls[v] += x.calls;
                    seqs[v] += x.seq;
                }
            for (auto& x : r)
                std::sort(x.begin(), x.end());
            char buf[300];
            std::snprintf(buf, sizeof buf,
                "%-28s coordinate moves: median %.3fx the best, worst %.3f, %d calls | model + balanced moves: "
                "median %.3f, worst %.3f, %d calls, seq in %d of 30",
                c.name, r[0][15], r[0].back(), calls[0] / 30, r[1][15],
                r[1].back(), calls[1] / 30, seqs[1]);
            expect(r[1][15] < 1.03 && r[1].back() < 1.08 &&
                    (c.want_seq ? seqs[1] >= 27 : seqs[1] <= 3),
                buf);
        }
        // a plan file's point: exploit at once
        chalpx::graph_learner L({0.3, 0.6}, {1, 1});
        chalpx::graph_point p;
        p.f = {0.0, 1.0};
        L.preload(p);
        expect(L.done() && L.next().f == p.f,
            "preload: starts in exploit with the plan file's point");
    }

    // ----------------------------------------------------------------- 17
    // Learner v6 on surfaces made for two of its stages:
    //  (a) spmv-like: LITTLE cores slow the big ones down (shared memory
    //      queues), the more of them the worse; with all 10 any LITTLE share
    //      loses, with 4 LITTLE cores at ~0.17 the loop is ~9% faster. The
    //      writers stage must also try the class that sat out.
    //  (b) store-like: grain points have the same mean time as the plain point
    //      but 4x the spread, so the fastest of three calls flatters them.
    //      The confirm therefore always measures the best plain point too.
    void test_edition6()
    {
        std::printf(
            "17. learner edition 6: the other class with few cores; the plain point in the confirm (30 trials)\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        surface5 sp;
        sp.ratio = 0.5;
        auto interf = [](int nl) { return 1 + 0.0055 * nl * nl; };
        sp.truth = [&](double f, int, std::uint32_t, int a0, int a1) {
            int const nb = a0 ? a0 : 10, nl = a1 ? a1 : 10;
            double const tb = f < 1 ? (1 - f) / (nb / 10.0) : 0;
            double const tl = f > 0 ? f / (0.5 * nl / 10.0) : 0;
            return std::max(tb, tl) * (f > 0 ? interf(nl) : 1.0);
        };
        sp.finish = [&](double f, int a0, int a1) {
            int const nb = a0 ? a0 : 10, nl = a1 ? a1 : 10;
            return std::make_pair((1 - f) / (nb / 10.0), f / (0.5 * nl / 10.0));
        };
        surface5 st;
        st.ratio = 1.0;
        st.truth = [](double f, int sch, std::uint32_t g, int, int) {
            double const base = 0.5 + 0.4 * (f - 0.7) * (f - 0.7);
            return base * (sch == 1 ? 1.0 : 1.02) * (g > 1 ? 1.03 : 1.0);
        };
        st.sigma = [](std::uint32_t g) { return g > 1 ? 0.12 : 0.03; };
        struct cse
        {
            char const* name;
            surface5* sf;
            chalpx::loop_kind kind;
        };
        for (cse c : {cse{"(a) LITTLE slows big: 4 LITTLE best", &sp,
                          chalpx::loop_kind::gather},
                 cse{"(b) grain points only look faster", &st,
                     chalpx::loop_kind::store}})
        {
            double const best = c.sf->best();
            std::vector<trial5> v5, v6;
            int found = 0;
            for (int t = 0; t != 30; ++t)
            {
                c.sf->rng.seed(std::uint32_t(41 * t + 9));
                v5.push_back(learn5(
                    m, *c.sf, chalpx::learner_v5_options(opts5(c.kind)), best));
                c.sf->rng.seed(std::uint32_t(41 * t + 9));
                trial5 const x = learn5(m, *c.sf, opts5(c.kind), best);
                v6.push_back(x);
                found += c.sf == &sp ? (x.a1 > 0 && x.f > 0.05) : x.g <= 1;
            }
            summary const s5 = summarize(v5), s6 = summarize(v6);
            char buf[300];
            std::snprintf(buf, sizeof buf,
                "%-36s learner v5 median %.3fx the best (%d calls), learner v6 %.3fx (%d calls); learner v6 %s in %d of 30",
                c.name, s5.med, s5.calls, s6.med, s6.calls,
                c.sf == &sp ? "uses a few LITTLE cores" :
                              "ends on a plain point",
                found);
            expect(s6.med < s5.med && s6.med < 1.03 && found >= 20, buf);
        }
    }

    // ----------------------------------------------------------------- 18
    // the plan file: what one run learned, read back by the next
    void test_plans()
    {
        std::printf(
            "18. plan file (plans.hpp): save, load, a wrong line is ignored\n");
        auto ms = spark_members();
        chalpx::split_runner R(ms);
        auto const& m = R.members();
        sim const s{1000, 360, 1.0, 0, {0, 0}, {1, 1, 1, 1}};
        chalpx::learn_options o = test_opts();
        o.kind = chalpx::loop_kind::compute;
        chalpx::loop_learner L(m, o);
        std::uint32_t const n = 20000;
        for (int c = 0; c != 400 &&
             L.current_phase() != chalpx::loop_learner::phase::exploit;
             ++c)
        {
            auto const p = L.next(n);
            L.observe(p, s.run(m, p, n), n);
        }
        chalpx::plan_book pb;
        pb.put("fma", n, L);
        chalpx::graph_point g;
        g.f = {0.0, 0.95, 0.5};
        g.reverse = false;
        pb.graphs["mp:0.1.2."] =
            chalpx::graph_plan_entry{g, true};    // saved while learning
        chalpx::graph_point q;
        q.seq = true;
        pb.graphs["cg:3.4."] = chalpx::graph_plan_entry{q, false};
        std::string const file = "selftest_plans.txt";
        bool const saved = pb.save(file);
        if (std::FILE* f = std::fopen(file.c_str(), "a"))
        {
            std::fputs("loop broken 12 x\n", f);
            std::fputs("graph cg:9. graph 1 99 0.5\n", f);
            std::fclose(f);
        }
        chalpx::plan_book back;
        bool const loaded = back.load(file);
        std::remove(file.c_str());
        auto const e = back.loops.find(chalpx::plan_book::loop_key("fma", n));
        bool ok = saved && loaded && back.loops.size() == 1 &&
            back.graphs.size() == 2 && e != back.loops.end();
        if (ok)
        {
            ok = std::fabs(e->second.pt.f - L.best_share()) < 1e-3 &&
                e->second.pt.sch == L.best_scheme();
            auto const& gg = back.graphs["mp:0.1.2."].p;
            ok = ok && !gg.seq && !gg.reverse && gg.f.size() == 3 &&
                std::fabs(gg.f[1] - 0.95) < 1e-6 &&
                back.graphs["cg:3.4."].p.seq &&
                back.graphs["mp:0.1.2."].tentative &&
                !back.graphs["cg:3.4."].tentative;
        }
        expect(ok,
            "one loop and two batches back as they were (one tentative); the two broken lines are skipped");
        if (e != back.loops.end())
        {
            chalpx::loop_learner L2(m, o);
            L2.preload(e->second.pt, e->second.rates);
            auto const p = L2.next(n);
            auto const st = s.run(m, p, n);
            char buf[160];
            std::snprintf(buf, sizeof buf,
                "a learner started from the file is in exploit at once, share %.3f (learned %.3f)",
                st.little_share(), L.best_share());
            expect(L2.current_phase() == chalpx::loop_learner::phase::exploit &&
                    L2.preloaded() &&
                    std::fabs(st.little_share() - L.best_share()) < 0.01,
                buf);
        }
    }

    // ----------------------------------------------------------------- 19
    // The three programs, small, end to end without HPX: the plugin's real
    // records (apps.cpp), graph_driver, and the graph runner on threads with
    // plans that change every batch. The result must be the serial one, bit
    // for bit. And cg must stay finite over many steps (its restart).
    void test_programs()
    {
        std::printf(
            "19. the three programs through driver + graph runner on threads (small sizes)\n");
        auto ms = spark_members();
        chalpx::graph_runner G(ms);
        int k = 0;
        int graph_batches = 0, dropped = 0;
        auto random_plans = [&](chalpx::graph_batch& b) {
            std::vector<chalpx::split_plan> plans(b.nodes.size());
            for (std::size_t j = 0; j != b.nodes.size(); ++j)
            {
                chalpx::split_plan& p = plans[j];
                int const v = (k + int(j)) % 5;
                double const f = v == 0 ? 0.0 : v == 1 ? 1.0 : 0.2 * v;
                p.set = f <= 0 ? chalpx::core_set::big :
                    f >= 1     ? chalpx::core_set::little :
                                 chalpx::core_set::both;
                if (f > 0 && f < 1)
                    p.set_class(chalpx::core_class::little, f / (1 - f));
                p.lay = (k + int(j)) % 3 == 0 ? chalpx::layout::shared :
                                                chalpx::layout::block;
                if (k % 4 == 3)
                    p.active[1] = 4;
            }
            ++k;
            return plans;
        };
        struct prog
        {
            char const* name;
            std::function<void()> init;
            std::function<void(chalpx::step_runner&)> step;
            std::function<double()> sum;
        };
        apps::cg_state cg;
        apps::mp_state mp;
        apps::pb_state pb;
        std::vector<prog> P = {
            {"cg", [&] { apps::cg_init(cg, 0.02); },
                [&](chalpx::step_runner& R) { apps::cg_step(R, cg); },
                [&] { return apps::cg_checksum(cg); }},
            {"mp", [&] { apps::mp_init(mp, 0.01); },
                [&](chalpx::step_runner& R) { apps::mp_step(R, mp); },
                [&] { return apps::mp_checksum(mp); }},
            {"pb", [&] { apps::pb_init(pb, 0.01); },
                [&](chalpx::step_runner& R) { apps::pb_step(R, pb); },
                [&] { return apps::pb_checksum(pb); }},
        };
        for (auto const& x : P)
        {
            int const steps = 5;
            x.init();
            {
                chalpx::graph_driver S(
                    [](chalpx::graph_batch& b) {
                        for (auto& n : b.nodes)
                            n.body(0, n.n);
                    },
                    false);
                for (int c = 0; c != steps; ++c)
                {
                    S.begin(x.name);
                    x.step(S);
                }
            }
            double const want = x.sum();
            x.init();
            chalpx::graph_driver D([&](chalpx::graph_batch& b) {
                if (!b.sequential && b.nodes.size() > 1)
                    ++graph_batches;
                auto const plans = random_plans(b);
                G.run(b, plans, std::vector<std::uint32_t>(b.nodes.size(), 1),
                    k % 2 == 0, thread_launch{});
            });
            for (int c = 0; c != steps; ++c)
            {
                D.begin(x.name);
                x.step(D);
            }
            dropped += D.alias_dropped();
            double const got = x.sum();
            bool const records = !chalpx::step_records(x.name).empty();
            char buf[200];
            std::snprintf(buf, sizeof buf,
                "%s: %d steps, graph runner %.17g, serial %.17g%s", x.name,
                steps, got, want,
                records ? "" : " (NO RECORDS: built without the plugin?)");
            expect(got == want && std::isfinite(got), buf);
        }
        std::printf("       (%d batches of 2 or more loops ran as graphs)\n",
            graph_batches);
        // cg over many steps: finite, and it restarted
        apps::cg_init(cg, 0.02);
        chalpx::graph_driver S(
            [](chalpx::graph_batch& b) {
                for (auto& n : b.nodes)
                    n.body(0, n.n);
            },
            false);
        int restarts = 0;
        for (int c = 0; c != 2000; ++c)
        {
            double const before = cg.rr;
            S.begin("cg");
            apps::cg_step(S, cg);
            restarts +=
                cg.rr0 > 0 && before < 1e-20 * cg.rr0 && cg.rr > 1e-10 * cg.rr0;
        }
        bool const finite = std::isfinite(apps::cg_checksum(cg));
        expect(finite,
            "cg, 2000 serial steps: still finite (" + std::to_string(restarts) +
                " restarts after rr fell by 1e-24)");
    }

    // ================================================================
    // ----------------------------------------------------------------- 20
    // Graph learner v7 (at most 16 points, the confirm also measures the
    // model point) against v6 (40 points, best vs seq).
    void test_graph_learner7()
    {
        std::printf(
            "20. graph_learner edition 7 vs 6 (30 trials each; model 15%% and 30%% off)\n");
        struct cse
        {
            char const* name;
            batch_model m;
            double err;
        };
        std::vector<cse> cases;
        {
            batch_model m;
            m.tb = {1.0, 1.0};
            m.tl = {2.78, 1.075};
            cases.push_back({"compute next to stream", m, 0.15});
        }
        {
            batch_model m;
            m.tb = {0.8, 1.6, 0.4, 0.9, 0.5, 0.3};
            m.tl = {0.9, 2.3, 0.45, 1.2, 0.55, 0.33};
            cases.push_back({"six loops, four kinds", m, 0.15});
            cases.push_back({"six loops, model 30% off", m, 0.30});
        }
        {
            batch_model m;
            m.tb = {1.0, 1.0};
            m.tl = {1.07, 1.1};
            m.interfere = 1.4;
            cases.push_back({"two memory loops that fight", m, 0.15});
        }
        for (auto const& c : cases)
        {
            std::vector<double> r[2];
            int calls[2] = {0, 0};
            for (int v = 0; v != 2; ++v)
                for (int t = 0; t != 30; ++t)
                {
                    graph_trial const x = learn_graph(
                        c.m, c.err, true, std::uint32_t(500 + 31 * t), v == 0);
                    r[v].push_back(x.regret);
                    calls[v] += x.calls;
                }
            for (auto& x : r)
                std::sort(x.begin(), x.end());
            char buf[300];
            std::snprintf(buf, sizeof buf,
                "%-28s edition 6: median %.3fx the best, worst %.3f, %d calls | edition 7: median %.3f, worst "
                "%.3f, %d calls",
                c.name, r[0][15], r[0].back(), calls[0] / 30, r[1][15],
                r[1].back(), calls[1] / 30);
            // edition 7 must be as good (median within 1%, worst within 2%)
            // and not dearer (the extra confirm point may cost 15% on a
            // two-loop batch; the search budget saves more on bigger ones)
            expect(r[1][15] <= r[0][15] + 0.01 &&
                    r[1].back() <= r[0].back() + 0.02 &&
                    calls[1] <= 1.15 * calls[0],
                buf);
        }
        // a tentative point from a plan file: only the confirm runs
        {
            batch_model m;
            m.tb = {0.8, 1.6, 0.4, 0.9, 0.5, 0.3};
            m.tl = {0.9, 2.3, 0.45, 1.2, 0.55, 0.33};
            m.noisy = false;
            std::vector<double> alone, tb = m.tb, tl = m.tl;
            for (std::size_t j = 0; j != 6; ++j)
                alone.push_back(m.alone(j));
            chalpx::graph_learn_options o;
            o.probe_min_s = 0;
            o.confirm_min_s = 0;
            chalpx::graph_learner L(alone, std::vector<char>(6, 1), o, tb, tl);
            chalpx::graph_point p;
            p.f = {0.2, 0.2, 0.2, 0.2, 0.2,
                0.2};    // a poor point a previous run had not confirmed
            L.preload_tentative(p);
            int c = 0;
            for (; c != 1000 && !L.done(); ++c)
            {
                double b = -1, l = -1;
                double const t = m.sample(L.next(), &b, &l);
                L.observe(t * 1e-3, b * 1e-3, l * 1e-3);
            }
            double const reg = m.truth(L.best()) / m.best();
            char buf[200];
            std::snprintf(buf, sizeof buf,
                "tentative plan point: %d calls (3 points confirmed: it, the model point, seq), chose %.3fx the best",
                c, reg);
            expect(L.done() && c <= 3 * 11 + 1 && reg < 1.02, buf);
        }
    }

    // ----------------------------------------------------------------- 21
    // The hot team with plain threads: every job reaches exactly the members
    // asked for, on the right thread, the caller does its own part, and a
    // caller on another "worker" is refused.
    void test_team()
    {
        std::printf("21. hot team (team.hpp) with plain threads\n");
        std::size_t const n = 8;
        chalpx::hot_team T;
        std::vector<std::thread> ts;
        std::vector<std::thread::id> tid(n);
        std::mutex mu;
        int const caller = 3;
        T.start(
            n, caller, 42,
            [&](std::size_t k, std::function<void()> fn) {
                std::lock_guard<std::mutex> g(mu);
                ts.emplace_back([&tid, k, fn] {
                    tid[k] = std::this_thread::get_id();
                    fn();
                });
            },
            [] { std::this_thread::yield(); }, 20e-6);
        tid[std::size_t(caller)] = std::this_thread::get_id();
        std::vector<std::atomic<int>> hits(n);
        std::atomic<int> wrong_thread{0};
        std::mt19937 rng(5);
        int jobs = 0, expected_total = 0;
        bool all_ok = true;
        for (int j = 0; j != 3000; ++j)
        {
            std::vector<std::size_t> ids;
            for (std::size_t k = 0; k != n; ++k)
                if (rng() % 3 != 0)
                    ids.push_back(k);
            for (auto& h : hits)
                h.store(0);
            bool const ran = T.run(
                ids,
                [&](std::size_t k) {
                    hits[k].fetch_add(1);
                    if (tid[k] != std::thread::id() &&
                        tid[k] != std::this_thread::get_id())
                        wrong_thread.fetch_add(1);
                },
                42);
            all_ok = all_ok && ran;
            for (std::size_t k = 0; k != n; ++k)
            {
                bool const in =
                    std::find(ids.begin(), ids.end(), k) != ids.end();
                all_ok = all_ok && hits[k].load() == (in ? 1 : 0);
            }
            expected_total += int(ids.size());
            ++jobs;
        }
        bool const refused =
            !T.run(std::vector<std::size_t>{0, 1}, [](std::size_t) {}, 7);
        T.stop();
        for (auto& x : ts)
            x.join();
        char buf[200];
        std::snprintf(buf, sizeof buf,
            "%d jobs, %d member calls: each member exactly once per job, on its own thread (%d wrong)",
            jobs, expected_total, wrong_thread.load());
        expect(all_ok && wrong_thread.load() == 0, buf);
        expect(refused,
            "a caller on another worker is refused (the launcher then restarts the team)");
        // speed: a team job against starting threads (plain threads: only the
        // order of magnitude means anything). At most as many members as
        // this machine has cores: spinning members on shared cores only
        // take turns.
        {
            std::size_t const n = std::max<std::size_t>(2,
                std::min<std::size_t>(8, std::thread::hardware_concurrency()));
            chalpx::hot_team T2;
            std::vector<std::thread> t2;
            T2.start(
                n, 0, 1,
                [&](std::size_t, std::function<void()> fn) {
                    t2.emplace_back(std::move(fn));
                },
                [] { std::this_thread::yield(); }, 1e-3);
            std::vector<std::size_t> all(n);
            for (std::size_t k = 0; k != n; ++k)
                all[k] = k;
            std::atomic<long> sum{0};
            double const a = chalpx::clock_s();
            for (int j = 0; j != 2000; ++j)
                T2.run(all, [&](std::size_t k) { sum.fetch_add(long(k)); }, 1);
            double const team_us = (chalpx::clock_s() - a) / 2000 * 1e6;
            T2.stop();
            for (auto& x : t2)
                x.join();
            double const b = chalpx::clock_s();
            for (int j = 0; j != 200; ++j)
                thread_launch{}(
                    all, [&](std::size_t k) { sum.fetch_add(long(k)); });
            double const launch_us = (chalpx::clock_s() - b) / 200 * 1e6;
            std::snprintf(buf, sizeof buf,
                "one empty job for %zu members: team %.1f us, starting threads %.1f us",
                n, team_us, launch_us);
            expect(team_us < launch_us, buf);
        }
    }

    // ----------------------------------------------------------------- 22
    // Stealing across classes (the CES-style baseline and the ablation of
    // the in-class stealing rule): every item exactly once, and when the big cores are
    // slow, LITTLE cores do run items the plan gave to big ones.
    void test_across()
    {
        std::printf(
            "22. split_runner with stealing across classes (ces, ...-across)\n");
        auto const ms = spark_members();
        chalpx::split_runner R(ms);
        std::uint32_t const n = 4000;
        std::vector<std::atomic<int>> seen(n);
        std::vector<std::atomic<int>> by(n);
        bool once = true;
        long other = 0;
        for (int t = 0; t != 6; ++t)
        {
            for (std::uint32_t i = 0; i != n; ++i)
            {
                seen[i].store(0);
                by[i].store(-1);
            }
            chalpx::split_plan p;
            p.across = true;
            p.set_class(chalpx::core_class::little,
                0.01);    // big gets ~99% of the items
            auto s = R.run(p, n, 2, thread_launch{},
                [&](std::uint32_t b, std::uint32_t e) {
                    for (std::uint32_t i = b; i != e; ++i)
                    {
                        seen[i].fetch_add(1);
                        for (int r = 0; r != 20; ++r)
                            spin(i);
                    }
                });
            std::uint32_t const nb = s.class_items[0];
            // which class ran the big part's items? (by the member's items)
            std::uint32_t big_done = 0;
            for (std::size_t k = 0; k != R.members().size(); ++k)
                if (chalpx::ci(R.members()[k].cls) == 0)
                    big_done += s.items[k];
            other +=
                long(nb) - long(big_done) > 0 ? long(nb) - long(big_done) : 0;
            for (std::uint32_t i = 0; i != n; ++i)
                once = once && seen[i].load() == 1;
        }
        expect(once, "every item exactly once, 6 calls");
        char buf[160];
        std::snprintf(buf, sizeof buf,
            "the big class's part was too large: LITTLE cores ran %ld of its items (in-class stealing never would)",
            other);
        expect(other > 0, buf);
    }

    // ----------------------------------------------------------------- 23
    // The shared counter of remaining items (steal half) is written once per
    // member and refill, not once per take (which would be ~1000 contended
    // writes per class for 2048 items).
    void test_shared_writes()
    {
        std::printf(
            "23. steal half: one shared write per refill, not per take\n");
        auto const ms = spark_members();
        chalpx::steal_policy r1;
        r1.count_per_take = true;
        chalpx::split_runner Rn(ms), Ro(ms, r1);
        std::uint32_t const n = 2048;
        std::vector<std::atomic<int>> seen(n);
        bool once = true;
        std::uint64_t w_new = 0, w_old = 0, takes_old = 0, refills_new = 0;
        for (int t = 0; t != 4; ++t)
            for (int which = 0; which != 2; ++which)
            {
                for (auto& x : seen)
                    x.store(0);
                chalpx::split_runner& R = which ? Ro : Rn;
                chalpx::split_plan p;
                p.set_class(chalpx::core_class::little, 0.5);
                auto s = R.run(p, n, 1, thread_launch{},
                    [&](std::uint32_t b, std::uint32_t e) {
                        for (std::uint32_t i = b; i != e; ++i)
                        {
                            seen[i].fetch_add(1);
                            for (int r = 0; r != int(i % 7) * 3;
                                 ++r)    // uneven: makes steals
                                spin(i);
                        }
                    });
                for (auto& x : seen)
                    once = once && x.load() == 1;
                for (int c = 0; c != 2; ++c)
                {
                    auto const& st = s.steals[c];
                    if (which)
                    {
                        w_old += st.shared_writes;
                        takes_old += st.own;
                    }
                    else
                    {
                        w_new += st.shared_writes;
                        refills_new += st.stolen_local + st.stolen_remote;
                    }
                }
            }
        expect(once, "every item exactly once, 8 calls (both ways)");
        char buf[200];
        std::uint64_t const members = 4 * ms.size();
        std::snprintf(buf, sizeof buf,
            "now %llu shared writes for %llu member starts + %llu steals (at most one each)",
            (unsigned long long) w_new, (unsigned long long) members,
            (unsigned long long) refills_new);
        expect(w_new <= members + refills_new, buf);
        std::snprintf(buf, sizeof buf,
            "run 1's way: %llu shared writes for %llu own takes (one per take)",
            (unsigned long long) w_old, (unsigned long long) takes_old);
        expect(w_old == takes_old && w_old > 4 * w_new, buf);
    }

}    // namespace

int main()
{
    std::printf("CHALPX self-test (no HPX)\n");
    test_stripes();
    test_runner();
    test_learner();
    test_drift();
    test_noisy_curves();
    test_uneven();
    test_ratio_drift();
    test_runner5();
    test_grain_writers();
    test_l4_curves();
    test_seed();
    test_graph_runner();
    test_graph_driver();
    test_graph_learner();
    test_edition6();
    test_plans();
    test_programs();
    test_graph_learner7();
    test_team();
    test_across();
    test_shared_writes();
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASS", failures);
    return failures ? 1 : 0;
}
