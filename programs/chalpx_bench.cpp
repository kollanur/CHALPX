//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// chalpx_bench: the CHALPX benchmark driver (HPX). It runs single loops,
// steps, whole programs and the benchmark suites (NAS, PolyBench, LULESH)
// under CHALPX and under the HPX, TBB-style and CES-style baselines, and
// prints one table per case. The scripts in scripts/ call it; see README.md.
//
// How CHALPX runs a loop: the CHALPX Clang plugin records each loop's kind
// (ELF section chalpx_sites) and, for every loop call in a function marked
// CHALPX_STEP, which earlier loop calls it must wait for (chalpx_graph). The
// runtime splits each loop between the big and the LITTLE cores (split.hpp),
// learns the split per loop and per group of steps (stick to a partition or
// steal inside a core class: work never crosses classes), lets preempted
// cores sit out, moves the caller when its core is busy, and runs loop calls
// as a graph on both classes (graph.hpp). A hot team (team.hpp) keeps the
// cores waiting for the next loop. Plans are kept across runs (plans.hpp).
//
// Loops [kind the plugin gives; the hand kind if different]:
//   fma      16 independent FMA chains per item                 [compute]
//   chain    one dependent FMA chain per item                    [latency]
//   l2       32 sweeps over a 128 KiB tile per item              [cache]
//   triad    a = b + s*c over 3 x 32 MiB                         [stream]
//   store    a = f(i) over 64 MiB, no reads                      [store]
//   gather   8 random reads from a 64 MiB table per row          [gather]
//   jacobi   5-point smoother over 2 x 8 MiB, ~46 us per call    [stream; hand: cache]
//   spmv     sparse matrix x vector, CSR, 512 Ki rows, uneven    [gather, uneven]
//   stencil  2-D 5-point Jacobi, 2048 x 2048, 2 x 32 MiB         [stream]
//   gemm     C = A B, 768 x 768, 4 rows of C per item            [compute]
//   nbody    all-pairs forces, 4096 bodies, 16 per item          [compute]
//   mandel   Mandelbrot 1024 x 1024, 4 rows per item, uneven     [latency, uneven]
// Strategies for single loops (--modes). CHALPX modes never run an item on the other class.
//   even, even-steal, capacity, table, big, little
//   learn            the learner without a compiler record
//   learn-kind       learn + the plugin's record (kind, uneven): CHALPX
//   learn-kind5      learner v5 + the record
//   ablations of learn-kind: -nograin, -nowriters, -shortconfirm, -cliff
//     (cliff check ON), -noplain, -noother, -1ms, -seed, -seedfast
//   table-hpx        table split, each class's share by HPX for_loop in its own pool
//   hpx-dyn20[:k]    ONE pool of all 20 cores, for_loop, dynamic chunks of k
//   hpx-for20        the same with HPX's default chunking (--pools=1)
//   hpx-bf20         the same with breadth-first placement (--pools=1)
//   ./chalpx_bench --hpx:threads=all --pools=1 --programs              # the three programs
//   ./chalpx_bench --hpx:threads=all --pools=1 --steps                 # the two-loop steps as graphs
//   ./chalpx_bench --hpx:threads=all --sites                           # the plugin's records
//   ./chalpx_bench --hpx:threads=all --pools=1 --modes=learn-kind5,learn-kind,hpx-dyn20,hpx-bf20

#include <array>
#include <hpx/algorithm.hpp>
#include <hpx/execution.hpp>
#include <hpx/executors/fork_join_executor.hpp>
#include <hpx/future.hpp>
#include <hpx/init.hpp>
#include <hpx/numeric.hpp>
#include <hpx/program_options.hpp>

#include <chalpx/executor.hpp>
#include <chalpx/graph.hpp>
#include <chalpx/model.hpp>
#include <chalpx/plans.hpp>
#include <chalpx/pmu.hpp>
#include <chalpx/pools.hpp>
#include "quiet.hpp"    // benchmark-only quiet-node check
#include <chalpx/sites.hpp>
#include <chalpx/split.hpp>
#include <chalpx/steal.hpp>
#include <chalpx/steps.hpp>
#include <chalpx/sticky.hpp>
#include <chalpx/team.hpp>

#include "common.hpp"
#include "apps.hpp"
#include "kernels.hpp"
#include "workloads.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <chalpx/spinner.hpp>

#include <condition_variable>
#include <mutex>
#include <thread>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#ifdef CHALPX_WITH_LLAMA
#include "llm/llm_drive.hpp"
#endif

namespace {

    std::vector<std::string> split_list(std::string const& s, char sep = ',')
    {
        std::vector<std::string> v;
        std::stringstream in(s);
        std::string x;
        while (std::getline(in, x, sep))
            if (!x.empty())
                v.push_back(x);
        return v;
    }

    // ================================================================ loops
    // the loops, steps and programs are in workloads.hpp (shared with omp_bench)
    using namespace work;

    // The drift loop: compute (fma, ~0.5 ms) and store (64 MiB) take turns,
    // switching every `period` seconds of wall time.
    struct phased_data
    {
        fma_data f;
        stream_data s;
        double t0 = 0, period = 1;
        int phase = 0;
    };
    loop_def make_phased(double period)
    {
        auto d = std::make_shared<phased_data>();
        d->period = period;
        d->f.iters = 3200;
        d->s.per = 4096;
        loop_def l{"phased", chalpx::loop_kind::unknown, 2048, 1,
            "fma and store take turns every period"};
        l.init = [d, n = l.n] {
            d->f.x.assign(n, 1.0);
            d->s.a.assign(std::size_t(n) * d->s.per, 1.0);
            d->t0 = chalpx::clock_s();
            d->phase = 0;
        };
        l.new_call = [d] {
            d->phase = int((chalpx::clock_s() - d->t0) / d->period) % 2;
            d->s.value = d->s.value >= 1000 ? 1 : d->s.value + 1;
        };
        l.body = [d](std::uint32_t b, std::uint32_t e) {
            if (d->phase == 0)
                fma_items(d->f, b, e);
            else
                store_items(d->s, b, e);
        };
        l.checksum = [] { return 0.0; };
        return l;
    }

    // ============================================================ strategies
    // Starts f(k) on worker ms[k].worker for every k in ids, waits. Each
    // task is "bound" to its worker (pools.hpp: executor_on).
    // ---------------------------------------------- the hot team
    // While a team runs (team_scope below), launcher hands every call to it
    // instead of starting tasks. A team belongs to one members list.
    struct team_state
    {
        chalpx::hot_team team;
        std::vector<chalpx::member> ms;    // the members, in the runner's order
        std::vector<hpx::future<void>> tasks;
        long restarts = 0;
    };
    team_state* g_team = nullptr;
    // caller moves over one mode (all its runs: cold, warm, steady);
    // reset when a mode starts
    long g_hops = 0, g_hop_stuck = 0, g_rq_hops = 0;
    bool g_runq = true;           // run-queue wait windows (--runq=0: off)
    double g_rq_window = 0.05;    // seconds per window
    // the hand-set thresholds, for the sensitivity sweep
    double g_pre_level =
        0.15;    // a member's smoothed lost share above this: it sits out
    int g_pre_retry = 256;    // calls before a sat-out member is tried again
    double g_hop_level =
        0.3;    // the caller's smoothed time outside all members above this: it moves
    team_state g_team_obj;                 // the one team of prog_exec (below)
    void const* g_team_owner = nullptr;    // the prog_exec it belongs to

    long worker_now()
    {
        return long(hpx::get_worker_thread_num());
    }

    // ---- co-run with an LLM in the same process (--colo)
    // g_lease: the cpus (bit = cpu) the runtime lends the LLM while it serves
    // a request. CHALPX gives no items to its members on those cpus (they sit
    // out, so their hot-team tasks idle and yield, and the LLM's tasks run
    // there), and the caller never moves onto them. 0 = nothing lent.
    std::atomic<std::uint64_t> g_lease{0};
    // plan memory: one learner per (loop group, lent core set), so the plan for all
    // cores is kept while cores are lent, and back at once when they return
    // (--lease-memory=0: one learner, told "disturbed" when the set changes)
    bool g_lease_memory = true;
    std::atomic<int> g_sim_caller_cpu{
        -1};    // where the simulation's caller ran its last call
    std::atomic<long> g_sim_steps{
        0};    // steps the simulation finished (co-run)
    inline bool leased(int cpu)
    {
        std::uint64_t const m = g_lease.load(std::memory_order_relaxed);
        return m && cpu >= 0 && cpu < 64 && ((m >> cpu) & 1u);
    }

    void team_begin(team_state& T, std::vector<chalpx::member> const& ms)
    {
        T.ms = ms;
        T.tasks.clear();
        long const w = worker_now();
        int caller = -1;
        for (std::size_t k = 0; k != ms.size(); ++k)
            if (long(ms[k].worker) == w)
                caller = int(k);
        T.team.start(
            ms.size(), caller, w,
            [&T](std::size_t k, std::function<void()> fn) {
                T.tasks.push_back(hpx::async(
                    chalpx::executor_on(T.ms[k].worker), std::move(fn)));
            },
            [] { hpx::this_thread::yield(); });
    }

    void team_end(team_state& T)
    {
        T.team.stop();
        hpx::wait_all(T.tasks);
        T.tasks.clear();
    }

    // a hot team for the members ms while this object lives (on = false: none)
    struct team_scope
    {
        team_state T;
        bool on = false;
        team_scope(std::vector<chalpx::member> const& ms, bool want)
          : on(want)
        {
            if (!on)
                return;
            team_begin(T, ms);
            g_team = &T;
        }
        ~team_scope()
        {
            if (!on)
                return;
            g_team = nullptr;
            team_end(T);
        }
        team_scope(team_scope const&) = delete;
        team_scope& operator=(team_scope const&) = delete;
    };

    bool same_members(std::vector<chalpx::member> const& a,
        std::vector<chalpx::member> const& b)
    {
        if (a.size() != b.size())
            return false;
        for (std::size_t k = 0; k != a.size(); ++k)
            if (a[k].worker != b[k].worker)
                return false;
        return true;
    }

    struct launcher
    {
        std::vector<chalpx::member> const* ms;
        template <typename F>
        void operator()(std::vector<std::size_t> const& ids, F&& f) const
        {
            // through the hot team, if one runs for these members
            if (g_team && same_members(g_team->ms, *ms))
            {
                if (g_team->team.run(ids, f, worker_now()))
                    return;
                // the caller moved to another worker: start the team again
                // from where the caller is now, and run this call through it
                ++g_team->restarts;
                team_end(*g_team);
                team_begin(*g_team, *ms);
                if (g_team->team.run(ids, f, worker_now()))
                    return;
            }
            std::vector<hpx::future<void>> fs;
            fs.reserve(ids.size());
            for (std::size_t k : ids)
                fs.push_back(hpx::async(
                    chalpx::executor_on((*ms)[k].worker), [&f, k] { f(k); }));
            hpx::wait_all(fs);
            for (auto& x : fs)
                x.get();
        }
    };

    struct env
    {
        std::vector<chalpx::member> members;
        std::string pool_of[2];    // the one pool of each class, or ""
        std::string pool_all;      // the one pool holding every worker, or ""
        double steal_min_us = 100;
    };

    // HPX's for_loop over [b, e) with dynamic chunks of `chunk`, started
    // from a task INSIDE the pool (16.6: started from hpx_main it
    // would borrow the calling big core).
    // bf = breadth-first placement. HPX's parallel executor puts the
    // chunks of a for_loop into one queue per worker; by default worker w
    // gets one CONTIGUOUS run of chunks (depth first), so the chunk size
    // hardly matters. Breadth first gives
    // worker w the chunks w, w+T, w+2T, ...: one front that all workers
    // move through memory together, like our dealt layouts.
    template <typename Ex>
    void hpx_for_inside(Ex ex, std::uint32_t n, std::uint32_t chunk,
        body_fn const& body, bool dynamic, bool bf)
    {
        auto per_item = [&body](std::uint32_t i) { body(i, i + 1); };
        auto pol = hpx::execution::par.on(ex);
        if (bf)
            hpx::experimental::for_loop(
                hpx::execution::experimental::adapt_placement_mode(
                    pol, hpx::threads::thread_placement_hint::breadth_first),
                std::uint32_t(0), n, per_item);
        else if (dynamic)
            hpx::experimental::for_loop(
                pol.with(
                    hpx::execution::experimental::dynamic_chunk_size(chunk)),
                std::uint32_t(0), n, per_item);
        else
            hpx::experimental::for_loop(pol, std::uint32_t(0), n, per_item);
    }

    hpx::future<void> hpx_loop(std::string const& pool, std::uint32_t b,
        std::uint32_t e, std::uint32_t chunk, body_fn const& body,
        bool dynamic = true, bool bf = false)
    {
        auto ex = chalpx::executor_of_pool(pool);
        return hpx::async(ex, [ex, b, e, chunk, dynamic, bf, &body] {
            if (b == 0)
                hpx_for_inside(ex, e, chunk, body, dynamic, bf);
            else
            {
                body_fn shifted = [&body, b](std::uint32_t x, std::uint32_t y) {
                    body(b + x, b + y);
                };
                hpx_for_inside(ex, e - b, chunk, shifted, dynamic, bf);
            }
        });
    }

    std::string scheme_of(chalpx::split_plan const& p)
    {
        std::string s;
        if (p.lay != chalpx::layout::block)
            s = chalpx::name(p.lay);
        else
        {
            bool const st = (p.set != chalpx::core_set::little && p.steal[0]) ||
                (p.set != chalpx::core_set::big && p.steal[1]);
            s = st ? "block" : "block-nosteal";
        }
        // grain and writers, when not the default
        std::uint32_t const g = std::max(p.grain[0], p.grain[1]);
        if (g > 1)
            s += "/g" + std::to_string(g);
        if (p.active[0] || p.active[1])
            s += "/w" +
                (p.active[0] ? std::to_string(p.active[0]) :
                               std::string("all")) +
                "+" +
                (p.active[1] ? std::to_string(p.active[1]) :
                               std::string("all"));
        return s;
    }

    struct call_out
    {
        chalpx::call_stats s;
        bool chalpx = false;
    };

    // One strategy, bound to one loop. call() runs the loop once.
    inline bool ends_with(std::string const& m, char const* t)
    {
        std::size_t const n = std::strlen(t);
        return m.size() >= n && m.compare(m.size() - n, n, t) == 0;
    }

    // Further modes:
    //   ces              CES-style baseline (a re-implementation, not CES's
    //                    code): static split from Linux's cpu_capacity, block
    //                    layout, and a core that runs out steals from ANY
    //                    core, also of the other class (CES's worklist
    //                    stealing, without its locks)
    //   ...-across       any learner, but stealing across classes: the
    //                    ablation of the in-class stealing rule (learn-kind-across)
    //   learn6 / learn-kind6   learner v6 (2 ms probes)
    //   learn2 ... learn5      learners v2 to v5, for comparison
    //   ...-step         in_step_options (what a loop inside a program uses)
    class strategy
    {
    public:
        strategy(env const& E, loop_def& L, std::string mode)
          : E_(E)
          , L_(L)
          , mode_(std::move(mode))
          , runner_(E.members)
        {
            std::vector<chalpx::member> const& ms = runner_.members();
            if (mode_.rfind("learn", 0) == 0)
            {
                chalpx::learn_options o;
                o.steal_min_s = E.steal_min_us * 1e-6;
                auto ends = [&](char const* x) {
                    std::string const t(x);
                    return mode_.size() >= t.size() &&
                        mode_.compare(mode_.size() - t.size(), t.size(), t) ==
                        0;
                };
                if (mode_ == "learn5" ||
                    mode_ == "learn-kind5")    // learner v5
                    o = chalpx::learner_v5_options(o);
                if (mode_ == "learn6" ||
                    mode_ == "learn-kind6")    // learner v6
                    o = chalpx::learner_v6_options(o);
                if (ends("-step") ||
                    ends("-step-across"))    // a loop inside a program step
                    o = chalpx::in_step_options(o);
                if (mode_ == "learn4")    // learner v4
                    o = chalpx::learner_v4_options(o);
                if (mode_ == "learn3")    // learner v3
                    o = chalpx::learner_v3_options(o);
                if (mode_ == "learn2")    // learner v3 without schemes or time drift
                {
                    o = chalpx::learner_v3_options(o);
                    o.schemes = false;
                    o.drift_by_time = false;
                }
                if (mode_.rfind("learn-kind", 0) ==
                    0)    // the plugin's record: CHALPX
                {
                    o.kind = L.plugin_kind();
                    o.uneven = L.uneven();
                    o.one_pass =
                        L.seed
                            .one_pass;    // the seed itself only with -seed / -seedfast
                }
                if (mode_ == "learn-hand")    // the hand-written kind
                    o.kind = L.kind;
                // ablations (learn-kind-...)
                if (ends("-nograin"))
                    o.grains = false;
                if (ends("-nowriters"))
                    o.writers = false;
                if (ends("-nocliff"))
                    o.cliff = false;
                if (ends("-cliff"))    // the cliff check is off by default
                    o.cliff = true;
                if (ends("-noplain"))
                    o.confirm_plain = false;
                if (ends("-noother"))
                    o.writers_other = false;
                if (ends("-1ms"))
                    o.probe_min_s = 1e-3;
                if (ends(
                        "-2ms"))    // longer probes for compute/latency
                    o.probe_min_s = 2e-3;
                if (ends("-shortconfirm"))
                    o.robust_confirm = false;
                if (ends(
                        "-seed"))    // the record's seed as an extra coarse point
                    o.seed_share = L.seed.share;
                if (ends(
                        "-seedfast"))    // one-pass loops climb from the seed, no grid
                {
                    o.seed_share = L.seed.share;
                    o.seed_fast = true;
                }
                if (mode_ == "learn-noschemes")
                    o.schemes = false;
                if (mode_ == "learn-nodrift")
                    o.relearn_drift = 0;
                if (mode_ == "learn-noratio")
                    o.watch_ratio = false;
                if (mode_ == "learn-nocoarse")
                    o.coarse = false;
                if (mode_ == "learn-noconfirm")
                    o.confirm = false;
                if (mode_ == "learn-norefine")
                    o.refine_all = false;
                if (mode_ == "learn-1ms")
                    o.probe_min_mem_s = o.probe_min_s;
                learner_ = std::make_unique<chalpx::loop_learner>(ms, o);
            }
            across_ = ends_with(mode_, "-across") || mode_ == "ces";
            if (mode_ == "even" || mode_ == "even-steal")
                plan_.steal[0] = plan_.steal[1] = mode_ == "even-steal";
            else if (mode_ == "capacity" || mode_ == "ces")
            {
                for (int c = 0; c != 2; ++c)
                    for (int k = 0; k != chalpx::max_clusters; ++k)
                    {
                        double sum = 0;
                        int cnt = 0;
                        for (auto const& m : ms)
                            if (chalpx::ci(m.cls) == c && m.cluster == k &&
                                m.cpu >= 0)
                            {
                                sum += double(chalpx::machine()
                                                  .facts[std::size_t(m.cpu)]
                                                  .capacity);
                                ++cnt;
                            }
                        plan_.w[c][k] = cnt && sum > 0 ? sum / cnt : 1.0;
                    }
            }
            else if (mode_ == "table" || mode_ == "table-hpx")
                plan_ = table_plan(L.kind);
            else if (mode_ == "big")
                plan_.set = chalpx::core_set::big;
            else if (mode_ == "little")
                plan_.set = chalpx::core_set::little;
            plan_.across = across_;
        }

        static chalpx::split_plan table_plan(chalpx::loop_kind k)
        {
            chalpx::split_plan p;
            chalpx::kind_profile const f = chalpx::kind_base_profile(k);
            double const r = f.little_per_big > 0 ? f.little_per_big : 1.0;
            for (int cl = 0; cl != chalpx::max_clusters; ++cl)
            {
                double const cw = cl == 1 ? f.c1_per_c0 : 1.0;
                p.w[0][cl] = cw;
                p.w[1][cl] = r * cw;
            }
            if (f.little_only)
                p.set = chalpx::core_set::little;
            return p;
        }

        bool chalpx() const
        {
            return mode_.rfind("hpx", 0) != 0 && mode_ != "table-hpx";
        }

        // hpx-dyn20:k -> k (default 1)
        std::uint32_t hpx_chunk() const
        {
            std::size_t const c = mode_.find(':');
            return c == std::string::npos ?
                L_.chunk :
                std::uint32_t(std::max(1, std::atoi(mode_.c_str() + c + 1)));
        }

        std::string unavailable() const
        {
            if ((mode_.rfind("hpx-dyn20", 0) == 0 || mode_ == "hpx-for20" ||
                    mode_ == "hpx-bf20") &&
                E_.pool_all.empty())
                return "needs one pool of all cores: run with --pools=1";
            if (mode_ == "table-hpx" &&
                (E_.pool_of[0].empty() || E_.pool_of[1].empty()))
                return "needs one pool per class: run with --pools=2";
            if (mode_.rfind("learn-kind", 0) == 0 && !L_.site)
                return "no plugin record for this loop (built without the CHALPX plugin?)";
            if (mode_ == "big" && !runner_.count(chalpx::core_class::big))
                return "no big cores";
            if (mode_ == "little" && !runner_.count(chalpx::core_class::little))
                return "no LITTLE cores";
            return "";
        }

        chalpx::loop_learner const* learner() const
        {
            return learner_.get();
        }
        chalpx::loop_learner* learner_mut()
        {
            return learner_.get();
        }
        bool learning() const
        {
            return learner_ &&
                learner_->current_phase() !=
                chalpx::loop_learner::phase::exploit;
        }
        chalpx::split_runner const& runner() const
        {
            return runner_;
        }
        chalpx::split_plan const& last_plan() const
        {
            return last_;
        }
        void set_plan(chalpx::split_plan const& p)
        {
            plan_ = p;
        }
        std::string const& mode() const
        {
            return mode_;
        }

        // Runs the loop once. `body` may wrap L_.body (the check does).
        // in_step: the step function manages the data (no new_call)
        call_out call(body_fn const& body, bool in_step = false)
        {
            call_out o;
            if (!in_step)
                L_.new_call();
            std::uint32_t const n = L_.n, chunk = L_.chunk;
            if (chalpx())
            {
                o.chalpx = true;
                last_ = learner_ ? learner_->next(n) : plan_;
                if (across_)
                    last_.across = true;
                o.s = runner_.run(
                    last_, n, chunk, launcher{&runner_.members()}, body);
                if (learner_)
                    learner_->observe(last_, o.s, n);
                return o;
            }
            double const t0 = chalpx::clock_s();
            if (mode_.rfind("hpx-dyn20", 0) == 0 || mode_ == "hpx-for20" ||
                mode_ == "hpx-bf20")
                hpx_loop(E_.pool_all, 0, n, hpx_chunk(), body,
                    mode_ != "hpx-for20", mode_ == "hpx-bf20")
                    .get();
            else    // table-hpx: each class's share by for_loop in its own pool
            {
                last_ = plan_;
                std::vector<std::uint32_t> const first =
                    chalpx::make_first(runner_.members(), plan_, n);
                std::uint32_t const nb =
                    first[runner_.count(chalpx::core_class::big)];
                hpx::future<void> f[2];
                if (nb > 0)
                    f[0] = hpx_loop(E_.pool_of[0], 0, nb, chunk, body);
                if (nb < n)
                    f[1] = hpx_loop(E_.pool_of[1], nb, n, chunk, body);
                for (auto& x : f)
                    if (x.valid())
                        x.get();
                o.s.class_items[0] = nb;
                o.s.class_items[1] = n - nb;
            }
            o.s.wall_s = chalpx::clock_s() - t0;
            return o;
        }

    private:
        env const& E_;
        loop_def& L_;
        std::string mode_;
        chalpx::split_runner runner_;
        std::unique_ptr<chalpx::loop_learner> learner_;
        chalpx::split_plan plan_, last_;
        bool across_ = false;
    };

    // ============================================================== results
    struct rep_out
    {
        double ms_per_call = 0;
        double share = 0, big_done = 0, little_done = 0, use = 0;
        double local = 0, remote = 0;
        int calls = 0;
    };

    rep_out run_rep(strategy& S, loop_def& L, double rep_s, int min_calls)
    {
        rep_out r;
        double const t0 = chalpx::clock_s();
        double share = 0, bd = 0, ld = 0, use = 0, loc = 0, rem = 0;
        int n = 0;
        while (n < min_calls || chalpx::clock_s() - t0 < rep_s)
        {
            auto const o = S.call(L.body);
            share += o.s.little_share();
            bd += o.s.done_s[0];
            ld += o.s.done_s[1];
            use += o.s.use();
            for (int c = 0; c != 2; ++c)
            {
                loc += double(o.s.steals[c].stolen_local);
                rem += double(o.s.steals[c].stolen_remote);
            }
            ++n;
        }
        double const t = chalpx::clock_s() - t0;
        r.calls = n;
        r.ms_per_call = t * 1e3 / n;
        r.share = share / n;
        r.big_done = bd * 1e3 / n;
        r.little_done = ld * 1e3 / n;
        r.use = use / n;
        r.local = loc / n;
        r.remote = rem / n;
        return r;
    }

    // ================================================================ check
    // Every mode must run every item exactly once per call and give the
    // same numbers as a plain serial loop.
    int check_loop(
        env const& E, loop_def& L, std::vector<std::string> const& modes)
    {
        int const calls = 3;
        L.init();
        for (int c = 0; c != calls; ++c)
        {
            L.new_call();
            L.body(0, L.n);
        }
        double const want = L.checksum();
        int bad = 0;
        std::string line;
        // the learners' first calls only use block; force the dealt layouts too
        std::vector<std::string> all = modes;
        all.push_back("@shared");
        all.push_back("@striped");
        for (auto const& m : all)
        {
            bool const forced = m[0] == '@';
            strategy S(E, L, forced ? "even" : m);
            if (!S.unavailable().empty())
                continue;
            if (forced)
            {
                chalpx::split_plan p;
                p.set_class(chalpx::core_class::little, 0.6);
                p.lay = m == "@shared" ? chalpx::layout::shared :
                                         chalpx::layout::striped;
                S.set_plan(p);
            }
            L.init();
            std::vector<std::atomic<std::uint32_t>> seen(L.n);
            for (auto& x : seen)
                x.store(0, std::memory_order_relaxed);
            for (int c = 0; c != calls; ++c)
                S.call([&](std::uint32_t b, std::uint32_t e) {
                    for (std::uint32_t i = b; i != e; ++i)
                        seen[i].fetch_add(1, std::memory_order_relaxed);
                    L.body(b, e);
                });
            std::uint32_t wrong = 0;
            for (auto& x : seen)
                wrong += x.load() != std::uint32_t(calls);
            double const got = L.checksum();
            bool const ok = wrong == 0 && got == want;
            if (!ok)
            {
                ++bad;
                std::printf(
                    "  CHECK FAILED: loop %s, mode %s: %u items not run exactly once, "
                    "checksum %.17g vs serial %.17g\n",
                    L.name.c_str(), m.c_str(), wrong, got, want);
            }
            else
                line += " " + (forced ? m.substr(1) : m);
        }
        std::printf("  check %-7s ok:%s\n", L.name.c_str(), line.c_str());
        return bad;
    }

    // ============================================================ records
    // The plugin's records, next to the hand-written kinds.
    int print_sites(std::vector<loop_def> const& loops)
    {
        auto const all = chalpx::compiler_sites();
        std::printf(
            "\n== the CHALPX plugin's loop records in this binary (ELF section chalpx_sites): %zu\n",
            all.size());
        if (all.size() == 0)
        {
            std::printf(
                "  none: built without the plugin (learn-kind is skipped; learn-hand still runs)\n");
            return 0;
        }
        std::printf("  %-8s %-8s %-8s %-7s %8s %8s %8s %8s %6s %8s  %s\n",
            "loop", "hand", "plugin", "uneven", "flops", "load B", "store B",
            "indir. B", "chain", "flops/B", "agree");
        int agree = 0, n = 0;
        for (auto const& L : loops)
        {
            if (!L.site)
            {
                std::printf("  %-8s %-8s (no record)\n", L.name.c_str(),
                    chalpx::name(L.kind));
                continue;
            }
            auto const& r = *L.site;
            bool const same = r.kind_of() == L.kind;
            agree += same;
            ++n;
            std::printf(
                "  %-8s %-8s %-8s %-7s %8.0f %8.0f %8.0f %8.0f %5.0f%% %8.3f  %s%s\n",
                L.name.c_str(), chalpx::name(L.kind), chalpx::name(r.kind_of()),
                (r.flags & chalpx::uneven_data)     ? "data" :
                    (r.flags & chalpx::uneven_item) ? "item" :
                                                      "-",
                r.flops, r.load_bytes, r.store_bytes, r.indirect_bytes,
                100 * r.chain_fraction, r.intensity, same ? "yes" : "NO",
                (r.flags & chalpx::trip_guessed) ? "  (some trips guessed)" :
                                                   "");
        }
        std::printf(
            "  plugin agrees with the hand-written kind on %d of %d loops\n",
            agree, n);
        std::printf(
            "  (numbers are per iteration of the item loop, from the source; see the PDF, chapter 3)\n");
        return n;
    }

    // ============================================================= trials
    // Learn the same loop again and again from scratch: where does each
    // learner land, and how much does that cost? (16.6: the search
    // landed up to 24% off on noisy memory loops.)
    void run_trials(env const& E, std::vector<loop_def>& loops,
        std::function<bool(loop_def const&)> const& selected,
        std::vector<std::string> const& tmodes, int trials, double rep_s,
        chalpx::quiet_check& quiet, int tries, std::FILE* csv)
    {
        if (csv)
            std::fprintf(csv,
                "loop,mode,trial,learn_calls,learn_ms,little_share,scheme,ms_per_call,quiet,confirm_changed,"
                "grain,writers_big,writers_little,cliff_moved,points\n");
        std::printf(
            "\n== trials: every loop learned %d times from scratch per mode; then >= %.2f s timed\n",
            trials, rep_s);
        std::printf("  %-8s %-11s %9s %9s %9s %7s %8s %9s  %s\n", "loop",
            "mode", "median ms", "best ms", "worst ms", "spread", "calls",
            "learn ms", "LITTLE shares chosen");
        for (auto& L : loops)
        {
            if (!selected(L))
                continue;
            L.init();
            for (auto const& m : tmodes)
            {
                std::vector<double> ms, shares;
                double calls = 0, lms = 0;
                std::string why;
                for (int t = 0; t != trials; ++t)
                {
                    strategy S(E, L, m);
                    if (!(why = S.unavailable()).empty() || !S.learner())
                        break;
                    double learn_ms = 0;
                    for (int w = 0; S.learning() && w < 4000; ++w)
                        learn_ms += S.call(L.body).s.wall_s * 1e3;
                    for (int w = 0; w != 3; ++w)
                        S.call(L.body);
                    rep_out r;
                    auto const v = chalpx::run_quietly(quiet, tries,
                        [&](int) { r = run_rep(S, L, rep_s, 10); });
                    ms.push_back(r.ms_per_call);
                    shares.push_back(S.learner()->best_share());
                    calls += S.learner()->learning_calls();
                    lms += learn_ms;
                    if (csv)
                        std::fprintf(csv,
                            "%s,%s,%d,%d,%.3f,%.4f,%s,%.5f,%d,%d,%u,%d,%d,%d,%zu\n",
                            L.name.c_str(), m.c_str(), t,
                            S.learner()->learning_calls(), learn_ms,
                            S.learner()->best_share(),
                            chalpx::name(S.learner()->best_scheme()),
                            r.ms_per_call, int(v.quiet),
                            S.learner()->confirm_changed(),
                            std::max(1u, S.learner()->best_grain()),
                            S.learner()->best_active(0),
                            S.learner()->best_active(1),
                            S.learner()->cliff_moved(),
                            S.learner()->probes().size());
                }
                if (ms.empty())
                {
                    std::printf("  %-8s %-11s (skipped: %s)\n", L.name.c_str(),
                        m.c_str(), why.empty() ? "not a learner" : why.c_str());
                    continue;
                }
                std::vector<double> sorted = ms;
                std::sort(sorted.begin(), sorted.end());
                std::string sh;
                for (double f : shares)
                {
                    char b[16];
                    std::snprintf(b, sizeof b, " %.2f", f);
                    sh += b;
                }
                std::printf(
                    "  %-8s %-11s %9.4f %9.4f %9.4f %6.2fx %8.0f %9.1f %s\n",
                    L.name.c_str(), m.c_str(), median(ms), sorted.front(),
                    sorted.back(), sorted.back() / sorted.front(),
                    calls / double(ms.size()), lms / double(ms.size()),
                    sh.c_str());
                std::fflush(stdout);
            }
        }
        std::printf(
            "\nspread = worst / best trial: how much the learned point depends on luck.\n");
    }

    // ============================================================ writers
    // The store loop on k = 1..10 cores of ONE class, own contiguous ranges
    // (no stealing) and dealt chunks, with the cores' write counters; then
    // HPX's for_loop on that class's pool, with how many of its cores were
    // really busy at once.
    struct worker_pmu
    {
        std::vector<std::unique_ptr<chalpx::counters>>
            c;    // by HPX worker number
        std::vector<std::string> names = {"cpu_cycles", "bus_access_wr",
            "bus_access_rd", "l2d_cache_wb", "l2d_cache_refill"};

        void open(std::vector<chalpx::member> const& ms)
        {
            std::size_t mx = 0;
            for (auto const& m : ms)
                mx = std::max(mx, m.worker + 1);
            c.resize(mx);
            for (auto const& m : ms)
            {
                c[m.worker] = std::make_unique<chalpx::counters>();
                hpx::async(chalpx::executor_on(m.worker), [&] {
                    c[m.worker]->open(names, m.cpu);
                }).get();
            }
        }
        // per event: the sum over members ms of the counts so far
        std::vector<double> read(std::vector<chalpx::member> const& ms)
        {
            std::vector<double> sum(names.size(), 0.0);
            for (auto const& m : ms)
            {
                if (m.worker >= c.size() || !c[m.worker] || !c[m.worker]->ok())
                    continue;
                chalpx::counters::sample s;
                hpx::async(chalpx::executor_on(m.worker), [&] {
                    s = c[m.worker]->read();
                }).get();
                for (std::size_t i = 0; i != names.size(); ++i)
                {
                    int const k = c[m.worker]->index(names[i]);
                    if (k >= 0 && std::size_t(k) < s.v.size())
                        sum[i] += double(s.v[std::size_t(k)]);
                }
            }
            return sum;
        }
        bool any() const
        {
            for (auto const& x : c)
                if (x && x->ok())
                    return true;
            return false;
        }
        std::string why() const
        {
            for (auto const& x : c)
                if (x)
                    return x->error();
            return "no workers";
        }
    };

    void run_writers(env const& E, std::vector<loop_def>& loops,
        std::vector<std::string> const& wloops, int reps, double rep_s,
        chalpx::quiet_check& quiet, int tries, std::FILE* csv)
    {
        if (csv)
            std::fprintf(csv,
                "loop,class,cores,how,rep,ms_per_call,gb_s,busy_cores,workers_used,wr_per_kib,"
                "rd_per_kib,wb_per_kib,refill_per_kib,cycles_per_kib,quiet\n");
        worker_pmu P;
        P.open(E.members);
        std::printf(
            "\n== writers: one loop on k cores of one class; counters per KiB the loop writes%s\n",
            P.any() ? "" : (" (no PMU: " + P.why() + ")").c_str());
        for (auto const& ln : wloops)
        {
            loop_def* L = find_loop(loops, ln);
            if (!L || L->bytes_written <= 0)
            {
                std::printf(
                    "  (skipping '%s': not a loop with a known write size: store, triad)\n",
                    ln.c_str());
                continue;
            }
            L->init();
            double const kib = L->bytes_written * L->n / 1024.0;
            for (chalpx::core_class cls :
                {chalpx::core_class::little, chalpx::core_class::big})
            {
                // the class's members, alternating clusters: c0, c1, c0, c1, ...
                std::vector<chalpx::member> mine[2], order;
                for (auto const& m : E.members)
                    if (m.cls == cls)
                        mine[std::clamp(m.cluster, 0, 1)].push_back(m);
                for (std::size_t i = 0;
                     i != std::max(mine[0].size(), mine[1].size()); ++i)
                    for (int c = 0; c != 2; ++c)
                        if (i < mine[c].size())
                            order.push_back(mine[c][i]);
                if (order.empty())
                    continue;
                std::printf("\n  %s on %s cores (%.0f MiB written per call)\n",
                    L->name.c_str(),
                    cls == chalpx::core_class::big ? "big" : "LITTLE",
                    kib / 1024);
                std::printf("  %5s %-7s %9s %8s %10s %10s %10s %10s\n", "cores",
                    "how", "best ms", "GB/s", "wr bus/KiB", "rd bus/KiB",
                    "wb L2/KiB", "cyc/KiB");
                auto measure = [&](std::string const& how, std::size_t k,
                                   auto&& one_call, double* busy_out,
                                   int* used_out,
                                   std::vector<chalpx::member> const& counted) {
                    for (int w = 0; w != 3; ++w)
                        one_call();
                    std::vector<double> best_ev;
                    double best = 1e30;
                    for (int rep = 0; rep != reps; ++rep)
                    {
                        double ms = 0;
                        std::vector<double> ev;
                        auto const v =
                            chalpx::run_quietly(quiet, tries, [&](int) {
                                auto const a = P.read(counted);
                                double const t0 = chalpx::clock_s();
                                int calls = 0;
                                while (calls < 10 ||
                                    chalpx::clock_s() - t0 < rep_s)
                                {
                                    one_call();
                                    ++calls;
                                }
                                ms = (chalpx::clock_s() - t0) * 1e3 / calls;
                                auto const b = P.read(counted);
                                ev.assign(a.size(), 0.0);
                                for (std::size_t i = 0; i != a.size(); ++i)
                                    ev[i] = (b[i] - a[i]) / (kib * calls);
                            });
                        double const gbs =
                            L->bytes_written * L->n / (ms * 1e-3) / 1e9;
                        if (csv)
                            std::fprintf(csv,
                                "%s,%s,%zu,%s,%d,%.5f,%.2f,%.2f,%d,%.2f,%.2f,%.2f,%.2f,%.1f,%d\n",
                                L->name.c_str(),
                                cls == chalpx::core_class::big ? "big" :
                                                                 "LITTLE",
                                k, how.c_str(), rep, ms, gbs,
                                busy_out ? *busy_out : double(k),
                                used_out ? *used_out : int(k), ev[1], ev[2],
                                ev[3], ev[4], ev[0], int(v.quiet));
                        if (ms < best)
                        {
                            best = ms;
                            best_ev = ev;
                        }
                    }
                    std::printf(
                        "  %5zu %-7s %9.4f %8.1f %10.2f %10.2f %10.2f %10.0f",
                        k, how.c_str(), best,
                        L->bytes_written * L->n / (best * 1e-3) / 1e9,
                        best_ev[1], best_ev[2], best_ev[3], best_ev[0]);
                    if (busy_out)
                        std::printf("   busy cores %.1f, workers used %d",
                            *busy_out, *used_out);
                    std::printf("\n");
                    std::fflush(stdout);
                };
                for (std::size_t k = 1; k <= order.size(); ++k)
                {
                    std::vector<chalpx::member> sub(
                        order.begin(), order.begin() + std::ptrdiff_t(k));
                    chalpx::split_runner R(sub);
                    chalpx::split_plan p;
                    p.set = cls == chalpx::core_class::big ?
                        chalpx::core_set::big :
                        chalpx::core_set::little;
                    p.steal[0] = p.steal[1] = false;
                    for (auto lay :
                        {chalpx::layout::block, chalpx::layout::shared})
                    {
                        p.lay = lay;
                        auto one = [&] {
                            L->new_call();
                            R.run(p, L->n, L->chunk, launcher{&R.members()},
                                L->body);
                        };
                        measure(lay == chalpx::layout::block ? "own" : "dealt",
                            k, one, nullptr, nullptr, sub);
                    }
                }
                // HPX's for_loop on the whole class pool, dynamic chunks of 1
                std::string const pool = E.pool_of[chalpx::ci(cls)];
                if (pool.empty())
                {
                    std::printf(
                        "  HPX for_loop: needs one pool per class (--pools=2)\n");
                    continue;
                }
                std::size_t const nw = hpx::get_num_worker_threads();
                struct alignas(64) slot
                {
                    double busy = 0;
                    std::uint32_t items = 0;
                };
                std::vector<slot> sl(nw);
                double busy_avg = 0;
                int used = 0;
                body_fn wrapped = [&](std::uint32_t b, std::uint32_t e) {
                    std::size_t const w = hpx::get_worker_thread_num();
                    double const t = chalpx::clock_s();
                    L->body(b, e);
                    if (w < sl.size())
                    {
                        sl[w].busy += chalpx::clock_s() - t;
                        sl[w].items += e - b;
                    }
                };
                for (bool dyn : {true, false})
                {
                    double busy_sum = 0, wall_sum = 0;
                    std::vector<int> seen(nw, 0);
                    auto one = [&] {
                        L->new_call();
                        for (auto& s : sl)
                            s = slot{};
                        double const t0 = chalpx::clock_s();
                        hpx_loop(pool, 0, L->n, L->chunk, wrapped, dyn).get();
                        wall_sum += chalpx::clock_s() - t0;
                        for (std::size_t w = 0; w != nw; ++w)
                        {
                            busy_sum += sl[w].busy;
                            seen[w] |= sl[w].items > 0;
                        }
                    };
                    // the counters: every member of the class
                    std::vector<chalpx::member> cls_ms;
                    for (auto const& m : E.members)
                        if (m.cls == cls)
                            cls_ms.push_back(m);
                    for (int w = 0; w != 10;
                         ++w)    // warm-up; also how busy the cores were
                        one();
                    busy_avg = wall_sum > 0 ? busy_sum / wall_sum : 0;
                    used = int(std::count(seen.begin(), seen.end(), 1));
                    measure(dyn ? "hpx-dyn" : "hpx-for", cls_ms.size(), one,
                        &busy_avg, &used, cls_ms);
                }
            }
        }
        std::printf(
            "\nbusy cores = time inside the loop body of all cores / wall time: how many cores\n"
            "were writing at once on average. wr bus/KiB: write bus transactions per KiB the\n"
            "loop writes (32 if every transaction is 32 bytes).\n");
    }

    // ============================================================ overhead
    // what ONE loop call costs, apart from the work. A synthetic
    // loop of 2048 items, each a dependent FMA chain of `iters` steps (0 =
    // an empty body), run as
    //   hpx-for20      HPX's for_loop on all 20 cores (one pool)
    //   chalpx-launch   CHALPX's split runner, capacity split, block, in-class
    //                  stealing, one task started per core and call
    //   chalpx-team     the same through a hot team
    //   graph-launch / graph-team   six such loops, independent, as one graph
    //                  batch (graph runner), per loop
    // Breakdown of where the time of a team call goes:
    //   team-empty     the team runs an empty function on all 20 members:
    //                  start and join only, no loop
    //   team-r1        chalpx-team with the shared counter of
    //                  remaining items written after every take
    //   team-onesteal  steal one chunk instead of half (no shared counter)
    //   team-g16       16 items per take instead of 1
    //   team-5+5       only 5 cores of each class take part
    //   graph-team-r1  graph-team with per-take counting
    // and, for the decisions: how long loop_learner::next + observe and
    // graph_learner::next + observe take in exploit (no loop runs).
    struct ovh_data
    {
        std::vector<double> out;
        int iters = 0;
    };
    __attribute__((noinline)) void ovh_items(
        ovh_data& d, std::uint32_t b, std::uint32_t e)
    {
        for (std::uint32_t i = b; i != e; ++i)
        {
            double x = 1.0 + i * 1e-9;
            for (int j = 0; j != d.iters; ++j)
                x = x * 0.9999999 + 1e-9;
            d.out[i] = x;
        }
    }

    void run_overhead(env const& E, int reps, std::FILE* csv)
    {
        std::uint32_t const n = 2048;
        static constexpr int iters_list[] = {0, 16, 64, 256, 1024, 4096};
        ovh_data d;
        d.out.assign(n, 0);
        body_fn body = [&d](std::uint32_t b, std::uint32_t e) {
            ovh_items(d, b, e);
        };
        chalpx::split_runner R(E.members);
        chalpx::graph_runner G(E.members);
        chalpx::steal_policy sp_r1, sp_one;
        sp_r1.count_per_take = true;
        sp_one.half = false;
        chalpx::split_runner R1(E.members, sp_r1), R0(E.members, sp_one);
        chalpx::graph_runner G1(E.members, sp_r1);
        chalpx::split_plan cap;
        for (int c = 0; c != 2; ++c)
            for (int k = 0; k != chalpx::max_clusters; ++k)
            {
                double sum = 0;
                int cnt = 0;
                for (auto const& m : R.members())
                    if (chalpx::ci(m.cls) == c && m.cluster == k && m.cpu >= 0)
                    {
                        sum += double(chalpx::machine()
                                          .facts[std::size_t(m.cpu)]
                                          .capacity);
                        ++cnt;
                    }
                cap.w[c][k] = cnt && sum > 0 ? sum / cnt : 1.0;
            }
        // six independent copies of the loop as one batch
        chalpx::graph_batch B;
        std::vector<ovh_data> six(6);
        for (int j = 0; j != 6; ++j)
        {
            six[std::size_t(j)].out.assign(n, 0);
            chalpx::graph_node x;
            x.name = "ovh" + std::to_string(j);
            x.n = n;
            x.index = j;
            ovh_data* dp = &six[std::size_t(j)];
            x.body = [dp](std::uint32_t b, std::uint32_t e) {
                ovh_items(*dp, b, e);
            };
            B.nodes.push_back(std::move(x));
        }
        chalpx::split_plan cap16 = cap, cap55 = cap;
        cap16.grain[0] = cap16.grain[1] = 16;
        cap55.active[0] = cap55.active[1] = 5;
        std::vector<chalpx::split_plan> plans(6, cap);
        std::vector<std::uint32_t> chunks(6, 1);
        std::printf(
            "\n== overhead: one loop call of %u items, each a chain of `iters` FMAs\n"
            "   (median of %d calls; graph-*: six independent loops in one batch, per loop)\n",
            n, reps);
        std::printf("  %6s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s %9s\n",
            "iters", "serial us", "hpx-for20", "launch", "team", "graph-l",
            "graph-t", "t-empty", "team-r1", "t-1steal", "t-g16", "t-5+5",
            "g-t-r1");
        if (csv)
            std::fprintf(
                csv, "iters,serial_us,mode,us_per_loop,p10_us,p90_us\n");
        for (int iters : iters_list)
        {
            d.iters = iters;
            for (auto& x : six)
                x.iters = iters;
            double const t0 = chalpx::clock_s();
            for (int r = 0; r != 20; ++r)
                body(0, n);
            double const serial_us = (chalpx::clock_s() - t0) / 20 * 1e6;
            std::printf("  %6d %9.1f", iters, serial_us);
            auto measure = [&](char const* mode, auto&& one, double per) {
                std::vector<double> t;
                for (int w = 0; w != std::max(10, reps / 20); ++w)
                    one();
                for (int r = 0; r != reps; ++r)
                {
                    double const a = chalpx::clock_s();
                    one();
                    t.push_back((chalpx::clock_s() - a) * 1e6 / per);
                }
                std::sort(t.begin(), t.end());
                double const med = t[t.size() / 2], p10 = t[t.size() / 10],
                             p90 = t[t.size() * 9 / 10];
                std::printf(" %9.2f", med);
                if (csv)
                    std::fprintf(csv, "%d,%.3f,%s,%.4f,%.4f,%.4f\n", iters,
                        serial_us, mode, med, p10, p90);
                std::fflush(stdout);
            };
            if (!E.pool_all.empty())
                measure(
                    "hpx-for20",
                    [&] {
                        hpx_loop(E.pool_all, 0, n, 1, body, false, false).get();
                    },
                    1);
            else
                std::printf(" %9s", "-");
            measure(
                "chalpx-launch",
                [&] { R.run(cap, n, 1, launcher{&R.members()}, body); }, 1);
            {
                team_scope ts(R.members(), true);
                measure(
                    "chalpx-team",
                    [&] { R.run(cap, n, 1, launcher{&R.members()}, body); }, 1);
            }
            measure(
                "graph-launch",
                [&] { G.run(B, plans, chunks, true, launcher{&G.members()}); },
                6);
            {
                team_scope ts(G.members(), true);
                measure(
                    "graph-team",
                    [&] {
                        G.run(B, plans, chunks, true, launcher{&G.members()});
                    },
                    6);
                // the breakdown (all runners have the same
                // members in the same order, so they share this team)
                std::vector<std::size_t> all(R.members().size());
                for (std::size_t k = 0; k != all.size(); ++k)
                    all[k] = k;
                launcher const L{&R.members()};
                measure("team-empty", [&] { L(all, [](std::size_t) {}); }, 1);
                measure("team-r1", [&] { R1.run(cap, n, 1, L, body); }, 1);
                measure(
                    "team-onesteal", [&] { R0.run(cap, n, 1, L, body); }, 1);
                measure("team-g16", [&] { R.run(cap16, n, 1, L, body); }, 1);
                measure("team-5+5", [&] { R.run(cap55, n, 1, L, body); }, 1);
                measure(
                    "graph-team-r1",
                    [&] {
                        G1.run(B, plans, chunks, true, launcher{&G1.members()});
                    },
                    6);
            }
            std::printf("\n");
        }
        // ---- the decisions
        {
            chalpx::learn_options o;
            chalpx::loop_learner L(R.members(), o);
            chalpx::split_plan p0 = L.next(n);
            chalpx::call_stats cs =
                R.run(p0, n, 1, launcher{&R.members()}, body);
            chalpx::loop_learner::point pt;
            pt.f = 0.3;
            double rates[2][chalpx::max_clusters] = {
                {1e6, 1e6, 1e6, 1e6}, {5e5, 5e5, 5e5, 5e5}};
            L.preload(pt, rates);
            int const K = 20000;
            double const a = chalpx::clock_s();
            for (int k = 0; k != K; ++k)
            {
                chalpx::split_plan const p = L.next(n);
                L.observe(p, cs, n);
            }
            double const loop_us = (chalpx::clock_s() - a) / K * 1e6;
            chalpx::graph_learner GL(
                std::vector<double>(6, 0.3), std::vector<char>(6, 1));
            chalpx::graph_point gp;
            gp.f.assign(6, 0.3);
            GL.preload(gp);
            double const b = chalpx::clock_s();
            for (int k = 0; k != K; ++k)
            {
                chalpx::graph_point const q = GL.next();
                GL.observe(1e-3 + (q.seq ? 0 : 1e-9), 9e-4, 9e-4);
            }
            double const graph_us = (chalpx::clock_s() - b) / K * 1e6;
            std::printf(
                "\n  decisions in exploit: loop_learner next+observe %.3f us, graph_learner next+observe %.3f us\n",
                loop_us, graph_us);
            if (csv)
            {
                std::fprintf(csv, "-1,0,decide-loop,%.4f,0,0\n", loop_us);
                std::fprintf(csv, "-1,0,decide-graph,%.4f,0,0\n", graph_us);
            }
        }
        std::printf(
            "\nus per loop call (median). The difference to serial us / 20 cores is what a call costs.\n");
    }

    // ======================================================= steps and programs
    // A step is a function marked CHALPX_STEP that runs loops through a
    // step_runner (steps.hpp), with statements in between. The plugin wrote a
    // graph record per loop call. prog_exec is the program's step_runner for
    // one mode:
    //   serial           every loop on this thread, at once (the reference)
    //   seq              CHALPX: every loop alone, at once, each with its own
    //                    learner
    //   graph            CHALPX: loops held back and run as graphs on both
    //                    classes (graph.hpp); per batch a graph_learner
    //   graph-alone      the same, but every loop with the share it learned
    //                    alone (no graph search)
    //   graph-noshare    one learner per loop CALL, not per (loop, size)
    //   graph-noalias    "may alias" edges are kept (no address check)
    //   graph-nomodel    the graph search without the model point and the
    //                    balanced moves (coordinate moves only)
    //   graph-minflush   a statement flushes only the loops it needs
    //                    (default: every held loop, so more of them overlap)
    //   hpx-seq20        every loop by HPX for_loop on all 20 cores, one
    //                    after the other (the program as an HPX user writes it)
    //   hpx-graph20      the same graph (from our records) run by HPX: one
    //                    task per loop that waits for its preds' futures, each
    //                    a for_loop on all 20 cores
    //   ...:bf           HPX with breadth-first placement
    //   every CHALPX mode runs its loop calls through a hot team (team.hpp);
    //   ...-noteam starts one task per core and call instead
    //   the loops learn with in_step_options (shorter probes) and the graph
    //   learner tries at most 16 points and confirms the model point too;
    //   graph-l6 = graph learner v6 and longer loop probes, for comparison
    //   omp-*            OpenMP: in omp_bench, not here
    // Sticky partitions (sticky.hpp):
    //   sticky           all loops of a step with the same item count share
    //                    ONE plan (same rows on the same core in every loop
    //                    and every step), no stealing, quick learner
    //   sticky-loop      the same, but one plan per loop (not per group)
    //   sticky-nocheck   sticky with the balance point only (no check)
    //   sticky-even      sticky, and no stealing even in loops the plugin
    //                    marked uneven (sticky steals inside the class there)
    //   quick            the quick learner per loop, stealing inside the
    //                    class (the learner without the stickiness)
    //   sticky-graph     sticky, and batches of independent loops run as a
    //                    graph (graph.hpp) with sticky plans: the graph
    //                    learner may put a memory loop on LITTLE alone while
    //                    big runs another loop (class specialisation)
    //   sticky-kind      sticky, and a new group starts from the weights that
    //                    finished groups of the same loop kind learned in this
    //                    process (warm start keyed by the plugin's kind)
    struct exec_stats
    {
        long batches = 0, graph_batches = 0, seq_batches = 0, learn_batches = 0;
        long alias_checked = 0, alias_dropped = 0;
        double wait_s[2] = {0, 0}, busy_s[2] = {0, 0}, graph_s = 0;
        long overlapped = 0;
    };

    // sticky-kind: per loop kind, the per-core weights finished
    // groups learned (normalised to the largest), shared by every program
    // run in this process
    std::map<int, std::array<double, 2 * chalpx::max_clusters>> g_kind_prior;
    std::map<int, int> g_kind_count;

    class prog_exec
    {
    public:
        prog_exec(env const& E, std::string mode,
            chalpx::plan_book const* load = nullptr)
          : E_(E)
          , mode_(std::move(mode))
          , G_(E.members)
          , R1_(E.members)
          , R2_(E.members,
                chalpx::steal_policy{
                    chalpx::victim_mode::cluster_first, false, false})
          , D_([this](chalpx::graph_batch& b) { exec(b); }, uses_graph(mode_),
                mode_ != "graph-noalias", mode_ != "graph-minflush")
          , load_(load)
        {
            bf_ = mode_.size() > 3 &&
                mode_.compare(mode_.size() - 3, 3, ":bf") == 0;
            hpx_ = mode_.rfind("hpx", 0) == 0;
            share_ = mode_ != "graph-noshare";
            l6_ = mode_ == "graph-l6";
            chalpx::graph_learn_options go;
            if (l6_)
                go = chalpx::graph_v6_options(go);
            go.search = mode_ != "graph-alone";
            go.model = mode_ != "graph-nomodel";
            gopt_ = go;
            // the final system: see the l10b block below
            chalpx_ = mode_.rfind("chalpx", 0) == 0;
            l10_ = mode_.rfind("l10", 0) == 0 || chalpx_;
            bool const forced = mode_.rfind("set-", 0) == 0;
            quick_ = mode_ == "sticky" || mode_ == "sticky-loop" ||
                mode_ == "sticky-nocheck" || mode_ == "sticky-even" ||
                mode_ == "quick" || mode_ == "sticky-graph" ||
                mode_ == "sticky-kind" || l10_ || forced;
            by_step_ = mode_ == "sticky" || mode_ == "sticky-nocheck" ||
                mode_ == "sticky-even" || mode_ == "sticky-graph" ||
                mode_ == "sticky-kind" || l10_ || forced;
            qopt_.steal = mode_ == "quick" || l10_;
            qopt_.check = mode_ != "sticky-nocheck";
            //   l10        sticky groups + late tail stealing in class + per-core rates + CUSUM
            //   l10-tail   ... tail stealing without the "late" threshold
            //   l10-class  ... rates per class x cluster only
            //   l10-fixed  ... the 30%-for-3-rounds relearn rule instead of CUSUM
            //   set-big / set-little / set-both: sticky, balance for that core set only, no check
            //              (the measured times the roofline model is checked against)
            if (l10_)
            {
                qopt_.per_core = mode_ != "l10-class";
                qopt_.cusum = mode_ != "l10-fixed";
                late_ = mode_ != "l10-tail";
            }
            // learner variants and their ablations
            //   l10b        sticky groups; the check tries the core sets and
            //               then stick vs steal (late tail stealing in the
            //               class); no share trial; rates per class x cluster;
            //               CUSUM; preemption-aware (a core losing its time
            //               slices to another process sits out)
            //   l10b-nopre  ... not preemption-aware
            //   l10b-trial  ... with the share trial (+-0.08) in the check
            //   l10b-cv     ... with a code version per core class (stencils)
            //   l10b-loop   ... one group per loop (not per step and size)
            //   l10c        l10b + a core sitting out or coming
            //               back resets CUSUM's reference (no relearn), and
            //               a core sits out only after 2 bad calls in a row
            //   l10c-cv     l10c + code versions picked ONLINE per class
            //   l10c-nopre  l10c without preemption awareness
            //   l10d        l10b + CUSUM reset on sit-outs (no
            //               "2 bad calls" rule) + the CALLER moves off a core
            //               that loses its time slices + stick or steal per
            //               loop inside a group
            //   l10d-cv     l10d + online code versions, big's first, then
            //               LITTLE's with big's fixed
            //   l10d-nopre  l10d without preemption awareness (members and caller)
            //   l10e        l10d, but a loop leaves its group's
            //               stick-or-steal choice only when 3% faster, and
            //               each code version is timed over 6 rounds
            //   l10e-cv / l10e-nopre  as for l10d
            l10e_ = mode_.rfind("l10e", 0) == 0;
            l10d_ = mode_.rfind("l10d", 0) == 0 || l10e_ || chalpx_;
            fix_ = mode_.rfind("l10c", 0) == 0 || l10d_;
            two_bad_ = mode_.rfind("l10c", 0) == 0;
            l10b_ = mode_.rfind("l10b", 0) == 0 || fix_;
            if (l10b_)
            {
                qopt_.steal = false;
                qopt_.try_steal = true;
                qopt_.share_trial = mode_ == "l10b-trial";
                qopt_.per_core = false;
                qopt_.cusum = true;
                late_ = true;
                pre_ = mode_.size() < 6 ||
                    mode_.compare(mode_.size() - 6, 6, "-nopre") != 0;
                cv_ = mode_ == "l10b-cv";
                online_cv_ = mode_ == "l10c-cv" || mode_ == "l10d-cv" ||
                    mode_ == "l10e-cv";
                if (l10e_)
                {
                    qopt_.loop_margin = 0.03;
                    qopt_.version_rounds = 6;
                }
                hop_ = l10d_ && pre_;
                qopt_.per_loop_steal = l10d_;
                qopt_.versions_two_phase = l10d_;
                by_step_ = mode_ != "l10b-loop";
                // The default system:
                //   chalpx          stick or steal learned per group (no per-loop
                //                  choice, no code versions), preemption-aware sit-outs with
                //                  CUSUM reset, the caller moves off a busy core
                //   chalpx-nohop    ... the caller stays where it is
                //   chalpx-nopre    ... no sit-outs and no caller move
                //   chalpx-nosteal  ... never steals (stick only)
                //   chalpx-norq     ... preemption seen only inside loop calls
                //                  (no run-queue wait windows)
                if (chalpx_)
                {
                    qopt_.per_loop_steal = false;
                    qopt_.versions_two_phase = false;
                    qopt_.try_steal = mode_ != "chalpx-nosteal";
                    hop_ = pre_ && mode_ != "chalpx-nohop";
                    // run-queue wait windows (chalpx-norq: off)
                    rq_ = pre_ && g_runq && mode_ != "chalpx-norq";
                }
            }
            if (forced)
            {
                qopt_.force = true;
                qopt_.only = mode_ == "set-big" ? chalpx::core_set::big :
                    mode_ == "set-little"       ? chalpx::core_set::little :
                                                  chalpx::core_set::both;
            }
        }

        // CHALPX modes run through a hot team, unless ...-noteam
        static bool wants_team(std::string const& m)
        {
            return m != "serial" && m.rfind("hpx", 0) != 0 &&
                !ends_with(m, "-noteam");
        }
        long team_jobs() const
        {
            return team_jobs_;
        }
        long team_restarts() const
        {
            return team_restarts_;
        }

        ~prog_exec()
        {
            if (g_team_owner == this)
            {
                team_end(g_team_obj);
                g_team = nullptr;
                g_team_owner = nullptr;
            }
        }
        prog_exec(prog_exec const&) = delete;
        prog_exec& operator=(prog_exec const&) = delete;

        static bool uses_graph(std::string const& m)
        {
            return m.rfind("graph", 0) == 0 || m.rfind("hpx-graph", 0) == 0 ||
                m == "sticky-graph";
        }

        std::string unavailable() const
        {
            if (hpx_ && E_.pool_all.empty())
                return "needs one pool of all cores: run with --pools=1";
            return "";
        }

        // run one step: S(driver)
        template <typename StepFn>
        double step(char const* name, StepFn&& S)
        {
            double const t0 = chalpx::clock_s();
            D_.begin(name);
            S(static_cast<chalpx::step_runner&>(D_));
            // the step is one round for every group it used
            for (auto* q : touched_)
            {
                bool const was = q->learning();
                q->end_round();
                if (was && !q->learning() && mode_ == "sticky-kind")
                    remember_kind(*q);
            }
            touched_.clear();
            return chalpx::clock_s() - t0;
        }

        bool learning() const
        {
            if (mode_ == "serial" || mode_ == "graph-check" || hpx_)
                return false;
            for (auto const& s : singles_)
                if (s.second->learning())
                    return true;
            for (auto const& g : graphs_)
                if (!g.second->done())
                    return true;
            for (auto const& q : quick_l_)
                if (q.second->learning())
                    return true;
            return false;
        }

        exec_stats const& stats() const
        {
            return st_;
        }
        void reset_stats()
        {
            callstat_.clear();
            st_ = exec_stats{};
        }

        // what the last batches did, for the table
        std::string plan() const
        {
            std::string s;
            for (auto const& x : last_)
                s += (s.empty() ? "" : "; ") + x;
            return s;
        }

        // learners: calls and seconds spent learning (singles + graphs)
        void learning_cost(int& calls, double& seconds) const
        {
            calls = 0;
            seconds = 0;
            for (auto const& s : singles_)
                if (auto const* L = s.second->learner())
                {
                    calls += L->learning_calls();
                    seconds += L->learning_s();
                }
            for (auto const& g : graphs_)
            {
                calls += g.second->learning_calls();
                seconds += g.second->learning_s();
            }
            for (auto const& q : quick_l_)
            {
                calls += q.second->learning_rounds();
                seconds += q.second->learning_s();
            }
        }

        // the best point so far, also of learners still learning
        // (a batch not done yet is saved as "tentative", plans.hpp)
        void save(chalpx::plan_book& pb) const
        {
            for (auto const& s : singles_)
                if (auto const* L = s.second->learner())
                    if (L->current_phase() !=
                        chalpx::loop_learner::phase::learn)
                        pb.put(
                            defs_.at(s.first)->name, defs_.at(s.first)->n, *L);
            for (auto const& g : graphs_)
                pb.put_graph(g.first, *g.second);
            for (auto const& q : quick_l_)
                pb.put_sticky(mode_ + "|" + q.first, *q.second);
        }

        std::string describe_learners() const
        {
            std::string s;
            if (wants_team(mode_))
                s += "    hot team: " + std::to_string(team_jobs()) +
                    " loop calls through it, " +
                    std::to_string(team_restarts()) +
                    " restarts (the caller moved to another worker)\n";
            for (auto const& x : singles_)
                if (auto const* L = x.second->learner())
                {
                    char b[160];
                    std::snprintf(b, sizeof b,
                        "    %-14s share %.3f %s%s, %d learn calls %.0f ms%s\n",
                        x.first.c_str(), L->best_share(),
                        chalpx::name(L->best_scheme()),
                        (L->best_grain() > 1 || L->best_active(0) ||
                            L->best_active(1)) ?
                            " (grain/writers)" :
                            "",
                        L->learning_calls(), L->learning_s() * 1e3,
                        L->preloaded() ? " [from plan file]" : "");
                    s += b;
                }
            for (auto const& g : graphs_)
            {
                s += "    batch " + g.first + ": " +
                    chalpx::describe(g.second->best()) + ", " +
                    std::to_string(g.second->probes().size()) + " points, " +
                    std::to_string(g.second->learning_calls()) + " calls";
                if (!g.second->model().empty())
                {
                    chalpx::graph_point m;
                    m.f = g.second->model();
                    s += " (model point:" +
                        chalpx::describe(m).substr(
                            chalpx::describe(m).find(':') + 1) +
                        ")";
                }
                s += "\n";
            }
            for (auto const& q : quick_l_)
                s +=
                    "    group " + q.first + ": " + q.second->describe() + "\n";
            if (pre_)
            {
                std::string o;
                for (std::size_t k = 0; k != out_.size(); ++k)
                    if (out_[k])
                        o += " cpu" + std::to_string(R1_.members()[k].cpu);
                s += "    preempt: " + std::to_string(excl_) + " sit-outs, " +
                    std::to_string(readmit_) + " tried again, out now:" +
                    (o.empty() ? std::string(" none") : o);
                if (hop_)
                    s += "; caller moved (this mode, all runs) " +
                        std::to_string(g_hops) + " times (" +
                        std::to_string(g_hop_stuck) +
                        " did not move), now on worker " +
                        std::to_string(worker_now());
                if (rq_)
                    s += "; runq windows " + std::to_string(rq_windows_) +
                        ", sit-outs from runq " + std::to_string(rq_outs_) +
                        ", caller moves from runq (all runs) " +
                        std::to_string(g_rq_hops);
                s += "\n";
            }
            for (auto const& [name, c] : callstat_)
            {
                char b[200];
                std::snprintf(b, sizeof b,
                    "    callstat %s calls %ld wall_us %.2f maxbusy_us %.2f meanbusy_us %.2f steals %.1f lost_us %.2f\n",
                    name.c_str(), c.calls,
                    c.calls ? c.wall / c.calls * 1e6 : 0.0,
                    c.calls ? c.maxb / c.calls * 1e6 : 0.0,
                    c.calls ? c.meanb / c.calls * 1e6 : 0.0,
                    c.calls ? c.steals / c.calls : 0.0,
                    c.calls ? c.lost / c.calls * 1e6 : 0.0);
                s += b;
            }
            return s;
        }

    private:
        std::string key_of(chalpx::graph_node const& x) const
        {
            return share_ ? x.name + ":" + std::to_string(x.n) :
                            x.name + ":" + std::to_string(x.n) + "#" +
                    std::to_string(x.index);
        }

        strategy& single(chalpx::graph_node const& x)
        {
            std::string const k = key_of(x);
            auto it = singles_.find(k);
            if (it != singles_.end())
                return *it->second;
            auto L = std::make_unique<loop_def>();
            L->name = x.name;
            L->n = x.n;
            L->chunk = 1;
            L->site = chalpx::find_site(x.name.c_str());
            if (L->site)
                L->kind = L->site->kind_of();
            loop_def& ref = *L;
            defs_[k] = std::move(L);
            // learn with in-step options (graph-l6: learner v6 options)
            std::string const lm =
                std::string(ref.site ? "learn-kind" : "learn") +
                (l6_ ? "6" : "-step");
            auto S = std::make_unique<strategy>(E_, ref, lm);
            if (load_)
            {
                auto e =
                    load_->loops.find(chalpx::plan_book::loop_key(x.name, x.n));
                if (e != load_->loops.end() && S->learner_mut())
                    S->learner_mut()->preload(e->second.pt, e->second.rates);
            }
            return *singles_.emplace(k, std::move(S)).first->second;
        }

        void exec(chalpx::graph_batch& b)
        {
            ensure_team();
            ++st_.batches;
            st_.alias_checked = D_.alias_checked();
            st_.alias_dropped = D_.alias_dropped();
            if (b.nodes.empty())
                return;
            if (b.nodes.front().index == 0)
                last_.clear();
            if (mode_ == "serial")
            {
                for (auto& x : b.nodes)
                    x.body(0, x.n);
                return;
            }
            if (hpx_)
            {
                run_hpx(b);
                return;
            }
            if (mode_ == "graph-check")
            {
                run_check(b);
                return;
            }
            if (quick_)
            {
                if (mode_ == "sticky-graph" && run_sticky_graph(b))
                    return;
                run_quick(b);
                return;
            }
            // CHALPX: every loop learns alone first
            bool any_learning = false;
            for (auto const& x : b.nodes)
                any_learning = single(x).learning() || any_learning;
            if (!uses_graph(mode_) || b.sequential || b.nodes.size() == 1 ||
                any_learning)
            {
                if (any_learning)
                    ++st_.learn_batches;
                else
                    ++st_.seq_batches;
                run_alone(b, any_learning ? " (learning)" : "");
                return;
            }
            std::string const k = b.key();
            auto it = graphs_.find(k);
            if (it == graphs_.end())
            {
                // per node: its alone share, and the seconds it would take on
                // each class alone, from its learner's per-core speeds (the
                // graph learner's model point)
                std::vector<double> alone, tb, tl;
                for (auto const& x : b.nodes)
                {
                    chalpx::loop_learner const& LL = *single(x).learner();
                    alone.push_back(LL.best_share());
                    double sp[2] = {0, 0};
                    for (auto const& m : G_.members())
                    {
                        int const c = chalpx::ci(m.cls);
                        sp[c] += LL.rate(c,
                            std::clamp(m.cluster, 0, chalpx::max_clusters - 1));
                    }
                    tb.push_back(sp[0] > 0 ? x.n / sp[0] : 0);
                    tl.push_back(sp[1] > 0 ? x.n / sp[1] : 0);
                }
                auto L = std::make_unique<chalpx::graph_learner>(
                    alone, chalpx::free_nodes(b), gopt_, tb, tl);
                if (load_)
                {
                    auto e = load_->graphs.find(k);
                    if (e != load_->graphs.end() &&
                        (e->second.p.seq ||
                            e->second.p.f.size() == b.nodes.size()))
                    {
                        if (e->second.tentative)
                            L->preload_tentative(e->second.p);
                        else
                            L->preload(e->second.p);
                    }
                }
                it = graphs_.emplace(k, std::move(L)).first;
            }
            chalpx::graph_learner& GL = *it->second;
            chalpx::graph_point const p = GL.next();
            double const t0 = chalpx::clock_s();
            double cd[2] = {-1, -1};    // when each class finished (graph runs)
            if (p.seq)
            {
                ++st_.seq_batches;
                run_alone(b, "");
            }
            else
            {
                ++st_.graph_batches;
                std::vector<chalpx::split_plan> plans;
                std::vector<std::uint32_t> chunks;
                for (std::size_t j = 0; j != b.nodes.size(); ++j)
                {
                    strategy& S = single(b.nodes[j]);
                    chalpx::loop_learner::point pt = S.learner()->best_point();
                    pt.f = p.f[j];
                    plans.push_back(S.learner()->plan_at(pt, b.nodes[j].n));
                    chunks.push_back(1);
                }
                auto const gs = G_.run(
                    b, plans, chunks, p.reverse, launcher{&G_.members()});
                for (int c = 0; c != 2; ++c)
                {
                    st_.wait_s[c] += gs.wait_s[c];
                    st_.busy_s[c] += gs.busy_s[c];
                }
                st_.graph_s += gs.wall_s;
                cd[0] = gs.class_done_s[0];
                cd[1] = gs.class_done_s[1];
                st_.overlapped += gs.overlapped;
                std::string names;
                for (auto const& x : b.nodes)
                    names += (names.empty() ? "" : ",") + x.name;
                last_.push_back("[" + names + "] " + chalpx::describe(p));
            }
            GL.observe(chalpx::clock_s() - t0, cd[0], cd[1]);
        }

        // the correctness check of the graph runner: every batch through the
        // graph runner, with plans that change from call to call (shares 0, 1
        // and in between, every layout, grain, fewer writers, both orders)
        void run_check(chalpx::graph_batch& b)
        {
            int const k = ck_++;
            std::vector<chalpx::split_plan> plans;
            std::vector<std::uint32_t> chunks;
            for (std::size_t j = 0; j != b.nodes.size(); ++j)
            {
                strategy& S = single(b.nodes[j]);
                static constexpr double fs[] = {0.0, 1.0, 0.5, 0.3, 0.8, 0.0};
                chalpx::loop_learner::point pt;
                pt.f = fs[(std::size_t(k) + j) % 6];
                if (k % 6 == 5)
                    pt.f = j % 2 ? 1.0 : 0.0;
                static constexpr chalpx::scheme sc[] = {
                    chalpx::scheme::block_rule, chalpx::scheme::block_nosteal,
                    chalpx::scheme::shared, chalpx::scheme::striped};
                pt.sch = sc[(std::size_t(k) / 2 + j) % 4];
                pt.g = k % 3 == 1 ? 4 : 0;
                if (k % 4 == 3)
                    pt.a[1] = 4;
                if (k % 5 == 4)
                    pt.a[0] = 7;
                plans.push_back(S.learner()->plan_at(pt, b.nodes[j].n));
                chunks.push_back(1);
            }
            G_.run(b, plans, chunks, k % 2 == 0, launcher{&G_.members()});
            last_.push_back("check pattern " + std::to_string(k));
        }

        // the group of a loop call (sticky: its step and item count)
        chalpx::quick_learner& quick(
            chalpx::graph_batch const& b, chalpx::graph_node const& x)
        {
            std::string k = by_step_ ? b.step + ":" + std::to_string(x.n) :
                                       x.name + ":" + std::to_string(x.n);
            if (g_lease_memory)
                if (std::uint64_t const ls =
                        g_lease.load(std::memory_order_relaxed))
                    k += "|lease:" + std::to_string(ls);
            auto it = quick_l_.find(k);
            if (it != quick_l_.end())
                return *it->second;
            chalpx::site_record const* site = chalpx::find_site(x.name.c_str());
            chalpx::loop_kind const kind =
                site ? site->kind_of() : chalpx::loop_kind::unknown;
            chalpx::quick_options qo = qopt_;
            if (online_cv_)
                qo.versions = chalpx::versions_of(x.name.c_str());
            auto Q = std::make_unique<chalpx::quick_learner>(
                R1_.members(), qo, kind);
            if (mode_ == "sticky-kind")
            {
                auto e = g_kind_prior.find(int(kind));
                if (e != g_kind_prior.end())
                    Q->set_start(e->second.data());
            }
            kinds_[k] = int(kind);
            if (load_)
            {
                auto e = load_->sticky.find(mode_ + "|" + k);
                if (e != load_->sticky.end())
                    Q->preload(e->second);
            }
            return *quick_l_.emplace(k, std::move(Q)).first->second;
        }

        void run_quick(chalpx::graph_batch& b)
        {
            for (auto& x : b.nodes)
            {
                chalpx::quick_learner& Q = quick(b, x);
                // a loop the plugin marked uneven (items of different cost:
                // CG's rows, IS's keys) may steal inside its class: without it
                // the core with the costly items finishes last. Its rows still
                // start on the same core each time; only the tail moves.
                chalpx::split_plan p = Q.plan();
                chalpx::site_record const* site =
                    chalpx::find_site(x.name.c_str());
                if (site && site->uneven() && mode_ != "sticky-even" && !l10b_)
                    p.steal[0] = p.steal[1] = true;
                chalpx::call_stats s;
                chalpx::class_versions = cv_;
                if (pre_ && out_.size() == R1_.members().size())
                    p.out = out_;
                // co-run: cores lent to the LLM sit out (never the caller's own)
                {
                    long const here = worker_now();
                    auto const& ms = R1_.members();
                    for (auto const& m : ms)
                        if (long(m.worker) == here)
                            g_sim_caller_cpu.store(
                                m.cpu, std::memory_order_relaxed);
                    std::uint64_t const lease =
                        g_lease.load(std::memory_order_relaxed);
                    if (lease != last_lease_)
                    {
                        last_lease_ = lease;
                        if (fix_ && !g_lease_memory)
                            for (auto& q : quick_l_)
                                q.second
                                    ->disturbed();    // a new core set: new CUSUM reference, no relearn
                    }
                    if (lease)
                    {
                        if (p.out.size() != ms.size())
                            p.out.assign(ms.size(), 0);
                        for (std::size_t k = 0; k != ms.size(); ++k)
                            if (long(ms[k].worker) != here && leased(ms[k].cpu))
                                p.out[k] = 1;
                    }
                }
                if (l10d_)
                    p.steal[0] = p.steal[1] =
                        Q.steal_for(x.name);    // per loop
                if (l10b_ && !p.steal[0])
                    s = R1_.run(p, x.n, 1, launcher{&R1_.members()},
                        x.body);    // stick
                else if (l10_)
                {
                    // start on the sticky rows, steal one chunk
                    // from the back of a class-mate when done (late: only
                    // while it has 3 chunks or more left)
                    // at least 8 chunks per member (n/160 alone would give
                    // 48 cores ~3.5 chunks each, so the "late" rule would
                    // leave nothing to steal); with 20 cores this is n/160
                    std::size_t const mm =
                        std::max<std::size_t>(160, 8 * R2_.members().size());
                    std::uint32_t const g =
                        std::max<std::uint32_t>(1, std::uint32_t(x.n / mm));
                    p.grain[0] = p.grain[1] = g;
                    p.late = late_ ? 3 * g : 0;
                    p.steal[0] = p.steal[1] = true;
                    s = R2_.run(p, x.n, 1, launcher{&R2_.members()}, x.body);
                }
                else
                    s = R1_.run(p, x.n, 1, launcher{&R1_.members()}, x.body);
                if (l10d_)
                    Q.observe(s, x.name);
                else
                    Q.observe(s);
                if (pre_)
                    watch_preempt(s);
                bool rq_hop = false;
                if (rq_)
                    rq_hop = watch_runq(s);
                if (hop_)
                    watch_caller(s, rq_hop);
                // where a call's time goes (for neighbour sync
                // and one-dispatch-per-step: wall - max busy = dispatch and
                // barrier; max busy - mean busy = imbalance)
                {
                    auto& c = callstat_[x.name];
                    double mx = 0, sum = 0;
                    int on = 0;
                    for (std::size_t k = 0; k != s.busy_s.size(); ++k)
                        if (s.items[k])
                        {
                            mx = std::max(mx, s.busy_s[k]);
                            sum += s.busy_s[k];
                            ++on;
                        }
                    ++c.calls;
                    c.wall += s.wall_s;
                    double ml = 0;
                    for (double l : s.lost_s)
                        ml = std::max(ml, l);
                    c.lost += ml;
                    c.maxb += mx;
                    c.meanb += on ? sum / on : 0;
                    for (int cc = 0; cc != 2; ++cc)
                        c.steals += double(s.steals[cc].stolen_local +
                            s.steals[cc].stolen_remote);
                }
                if (std::find(touched_.begin(), touched_.end(), &Q) ==
                    touched_.end())
                    touched_.push_back(&Q);
                char buf[96];
                std::snprintf(buf, sizeof buf, "%s %.2f%s", x.name.c_str(),
                    Q.little_share(), Q.learning() ? " (learning)" : "");
                last_.push_back(buf);
            }
        }

        // sticky-kind: what a finished group learned, by its loop kind
        // (the geometric mean of all finished groups of that kind)
        void remember_kind(chalpx::quick_learner const& q)
        {
            for (auto const& [k, p] : quick_l_)
                if (p.get() == &q)
                {
                    auto& e = g_kind_prior[kinds_[k]];
                    auto& n = g_kind_count[kinds_[k]];
                    double const* w = q.weights();
                    double norm = 0;
                    for (int g = 0; g != 2 * chalpx::max_clusters; ++g)
                        norm = std::max(norm, w[g]);
                    for (int g = 0; g != 2 * chalpx::max_clusters; ++g)
                    {
                        double const x = norm > 0 && w[g] > 0 ? w[g] / norm : 0;
                        if (x <= 0)
                            continue;
                        e[std::size_t(g)] = e[std::size_t(g)] > 0 ?
                            std::exp((std::log(e[std::size_t(g)]) * n +
                                         std::log(x)) /
                                (n + 1)) :
                            x;
                    }
                    ++n;
                    return;
                }
        }

        // sticky-graph: a batch with loops that may run side by side, once
        // every loop's group has learned, goes to a graph learner whose
        // points are LITTLE shares per loop (0 = big only, 1 = LITTLE only)
        // applied to the groups' sticky plans. Its "seq" point is the sticky
        // way (one loop after the other). false: not this batch.
        bool run_sticky_graph(chalpx::graph_batch& b)
        {
            if (b.sequential || b.nodes.size() < 2)
                return false;
            std::vector<chalpx::quick_learner*> qs;
            for (auto const& x : b.nodes)
            {
                chalpx::quick_learner& Q = quick(b, x);
                if (Q.learning())
                    return false;
                qs.push_back(&Q);
            }
            std::vector<char> const fr = chalpx::free_nodes(b);
            if (std::find(fr.begin(), fr.end(), char(1)) == fr.end())
                return false;
            std::string const k = "sg|" + b.key();
            auto it = graphs_.find(k);
            if (it == graphs_.end())
            {
                std::vector<double> alone, tb, tl;
                for (std::size_t j = 0; j != b.nodes.size(); ++j)
                {
                    alone.push_back(qs[j]->little_share());
                    double const rb = qs[j]->class_rate(0),
                                 rl = qs[j]->class_rate(1);
                    tb.push_back(rb > 0 ? b.nodes[j].n / rb : 0);
                    tl.push_back(rl > 0 ? b.nodes[j].n / rl : 0);
                }
                auto L = std::make_unique<chalpx::graph_learner>(
                    alone, fr, gopt_, tb, tl);
                if (load_)
                {
                    auto e = load_->graphs.find(k);
                    if (e != load_->graphs.end() &&
                        (e->second.p.seq ||
                            e->second.p.f.size() == b.nodes.size()))
                    {
                        if (e->second.tentative)
                            L->preload_tentative(e->second.p);
                        else
                            L->preload(e->second.p);
                    }
                }
                it = graphs_.emplace(k, std::move(L)).first;
            }
            chalpx::graph_learner& GL = *it->second;
            chalpx::graph_point const p = GL.next();
            double const t0 = chalpx::clock_s();
            double cd[2] = {-1, -1};
            if (p.seq)
            {
                ++st_.seq_batches;
                run_quick(b);
            }
            else
            {
                ++st_.graph_batches;
                std::vector<chalpx::split_plan> plans;
                std::vector<std::uint32_t> chunks;
                for (std::size_t j = 0; j != b.nodes.size(); ++j)
                {
                    chalpx::split_plan pl = qs[j]->plan_at(p.f[j]);
                    chalpx::site_record const* site =
                        chalpx::find_site(b.nodes[j].name.c_str());
                    if (site && site->uneven())
                        pl.steal[0] = pl.steal[1] = true;
                    plans.push_back(pl);
                    chunks.push_back(1);
                }
                auto const gs = G_.run(
                    b, plans, chunks, p.reverse, launcher{&G_.members()});
                for (int c = 0; c != 2; ++c)
                {
                    st_.wait_s[c] += gs.wait_s[c];
                    st_.busy_s[c] += gs.busy_s[c];
                }
                st_.graph_s += gs.wall_s;
                cd[0] = gs.class_done_s[0];
                cd[1] = gs.class_done_s[1];
                st_.overlapped += gs.overlapped;
                std::string names;
                for (auto const& x : b.nodes)
                    names += (names.empty() ? "" : ",") + x.name;
                last_.push_back(
                    "[" + names + "] sticky " + chalpx::describe(p));
            }
            GL.observe(chalpx::clock_s() - t0, cd[0], cd[1]);
            return true;
        }

        void run_alone(chalpx::graph_batch& b, char const* note)
        {
            for (auto& x : b.nodes)
            {
                strategy& S = single(x);
                S.call(x.body, true);
                char buf[96];
                std::snprintf(buf, sizeof buf, "%s alone %.2f%s",
                    x.name.c_str(), S.learner()->best_share(), note);
                last_.push_back(buf);
            }
        }

        void run_hpx(chalpx::graph_batch& b)
        {
            auto ex = chalpx::executor_of_pool(E_.pool_all);
            if (!uses_graph(mode_) || b.nodes.size() == 1)
            {
                for (auto& x : b.nodes)
                    hpx_loop(E_.pool_all, 0, x.n, 1, x.body, true, bf_).get();
                return;
            }
            std::vector<hpx::shared_future<void>> f(b.nodes.size());
            bool const bf = bf_;
            for (std::size_t j = 0; j != b.nodes.size(); ++j)
            {
                std::vector<hpx::shared_future<void>> deps;
                for (int p : b.nodes[j].preds)
                    deps.push_back(f[std::size_t(p)]);
                chalpx::graph_node const* x = &b.nodes[j];
                f[j] = hpx::async(ex, [ex, x, deps, bf] {
                    for (auto const& d : deps)
                        d.wait();
                    hpx_for_inside(ex, x->n, 1, x->body, true, bf);
                }).share();
            }
            for (auto& x : f)
                x.get();
        }

        env const& E_;
        std::string mode_;
        chalpx::graph_runner G_;
        chalpx::split_runner R1_;    // sticky / quick modes
        chalpx::split_runner R2_;    // one-chunk tail stealing
        bool l10_ = false, late_ = true;
        struct callstat
        {
            long calls = 0;
            double wall = 0, maxb = 0, meanb = 0, steals = 0, lost = 0;
        };
        // preemption awareness
        bool l10b_ = false, pre_ = false, cv_ = false, fix_ = false,
             online_cv_ = false;
        bool l10d_ = false, l10e_ = false, chalpx_ = false, two_bad_ = false,
             hop_ = false;
        double caller_gap_ = 0;
        // the caller (the HPX thread that runs the program
        // and starts every call) shares its core with another process when
        // a call's time outside all members (before the first starts, after
        // the last ends) keeps being long. Then it moves: one empty task on
        // the healthiest other member's worker, and waiting for it, brings
        // the caller there (HPX resumes a waiting thread where the task it
        // waited for finished); the hot team follows the caller.
        void watch_caller(chalpx::call_stats const& s, bool force = false)
        {
            if (s.wall_s <= 0)
                return;
            double const gap =
                s.first_start_s + std::max(0.0, s.wall_s - s.last_end_s);
            double const f =
                gap >= 200e-6 ? std::min(1.0, gap / s.wall_s) : 0.0;
            caller_gap_ = 0.75 * caller_gap_ + 0.25 * f;
            if (caller_gap_ <= g_hop_level && !force)
                return;
            if (force)
                ++g_rq_hops;
            auto const& ms = R1_.members();
            long const here = worker_now();
            std::size_t best = ms.size();
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                if (long(ms[k].worker) == here ||
                    (k < out_.size() && out_[k]) || leased(ms[k].cpu))
                    continue;
                double const l = k < lost_.size() ? lost_[k] : 0.0;
                if (best == ms.size() || l < lost_[best] - 1e-12 ||
                    (l <= lost_[best] + 1e-12 &&
                        ms[k].cls == chalpx::core_class::big &&
                        ms[best].cls != chalpx::core_class::big))
                    best = k;
            }
            caller_gap_ = 0;
            if (best == ms.size())
                return;
            // the hot team's members spin on their workers: stop it first
            // (the empty task could wait behind them), start it again from
            // where the caller is then
            if (g_team)
            {
                std::vector<chalpx::member> const tm = g_team->ms;
                team_end(*g_team);
                hpx::async(chalpx::executor_on(ms[best].worker), [] {}).get();
                team_begin(*g_team, tm);
            }
            else
                hpx::async(chalpx::executor_on(ms[best].worker), [] {}).get();
            ++g_hops;
            if (worker_now() == here)
                ++g_hop_stuck;
        }
        // preemption from the kernel's own count. Every
        // window of >= g_rq_window seconds, read each member thread's
        // run-queue wait (runnable, not running) and the caller's. A member
        // that waited more than g_pre_level of the window sits out (the same
        // rules as watch_preempt: at most 3 per class, tried again later); a
        // caller that waited more than g_hop_level of it moves (returns true).
        // Per-call clocks only see preemption INSIDE a call; with long time
        // slices (Linux CFS on many cores: ~12 ms) the caller loses its core
        // between calls and per-call clocks see nothing.
        bool watch_runq(chalpx::call_stats const& s)
        {
            auto const& ms = R1_.members();
            std::size_t const M = ms.size();
            if (rq_tid_.size() != M)
            {
                rq_tid_.assign(M, 0);
                rq_w_.assign(M, -1.0);
            }
            if (s.tid.size() == M)
                for (std::size_t k = 0; k != M; ++k)
                    if (s.tid[k] && s.tid[k] != rq_tid_[k])
                    {
                        rq_tid_[k] = s.tid[k];
                        rq_w_[k] = -1.0;    // new thread: a new baseline
                    }
            double const now = chalpx::clock_s();
            long const me = chalpx::os_tid();
            if (rq_t0_ <= 0 || me != rq_me_)
            {
                rq_t0_ = now;
                rq_me_ = me;
                rq_cw_ = chalpx::runq_wait_s(me);
                for (std::size_t k = 0; k != M; ++k)
                    rq_w_[k] =
                        rq_tid_[k] ? chalpx::runq_wait_s(rq_tid_[k]) : -1.0;
                return false;
            }
            double const dt = now - rq_t0_;
            if (dt < g_rq_window)
                return false;
            ++rq_windows_;
            bool changed = false;
            if (lost_.size() == M)
                for (std::size_t k = 0; k != M; ++k)
                {
                    if (!rq_tid_[k])
                        continue;
                    double const w = chalpx::runq_wait_s(rq_tid_[k]);
                    double const f =
                        (w >= 0 && rq_w_[k] >= 0) ? (w - rq_w_[k]) / dt : 0.0;
                    rq_w_[k] = w;
                    if (out_[k] || f <= g_pre_level)
                        continue;
                    lost_[k] = std::max(
                        lost_[k], std::min(1.0, f));    // the hop avoids it too
                    int n = 0, size = 0;
                    for (std::size_t j = 0; j != M; ++j)
                    {
                        n += out_[j] && ms[j].cls == ms[k].cls;
                        size += ms[j].cls == ms[k].cls;
                    }
                    if (n < std::min(3, size - 1))
                    {
                        out_[k] = 1;
                        since_[k] = 0;
                        wait_[k] = back_[k] < 64 ?
                            std::min(32 * g_pre_retry, 2 * wait_[k]) :
                            g_pre_retry;
                        back_[k] = 0;
                        ++excl_;
                        ++rq_outs_;
                        changed = true;
                    }
                }
            if (changed && fix_)
                for (auto& q : quick_l_)
                    q.second->disturbed();
            double const cw = chalpx::runq_wait_s(me);
            double const cf =
                (cw >= 0 && rq_cw_ >= 0) ? (cw - rq_cw_) / dt : 0.0;
            rq_cw_ = cw;
            rq_t0_ = now;
            if (cf > g_hop_level)
            {
                rq_t0_ = 0;    // the caller's thread changes: new baselines
                return true;
            }
            return false;
        }
        std::uint64_t last_lease_ = 0;
        std::vector<long> rq_tid_;
        std::vector<double> rq_w_;
        double rq_t0_ = 0, rq_cw_ = -1;
        long rq_me_ = 0, rq_windows_ = 0, rq_outs_ = 0;
        bool rq_ = false;
        std::vector<int> bad_;
        std::vector<double> lost_;
        std::vector<char> out_;
        std::vector<int> since_, wait_, back_;
        long excl_ = 0, readmit_ = 0;
        // A member's share of each call it lost (started late or preempted;
        // only losses of 50 us or more count), smoothed. Over 15%: it sits
        // out (its class-mates take its items); after 256 calls it is tried
        // again, and if it is out again within 64 calls, the wait doubles
        // (up to 8192 calls). At most 3 per class sit out.
        void watch_preempt(chalpx::call_stats const& s)
        {
            auto const& ms = R1_.members();
            std::size_t const M = ms.size();
            if (lost_.size() != M)
            {
                lost_.assign(M, 0.0);
                out_.assign(M, 0);
                since_.assign(M, 0);
                wait_.assign(M, g_pre_retry);
                back_.assign(M, 1 << 30);
                bad_.assign(M, 0);
            }
            bool changed = false;
            if (s.lost_s.size() != M || s.wall_s <= 0)
                return;
            for (std::size_t k = 0; k != M; ++k)
            {
                if (out_[k])
                {
                    if (++since_[k] >= wait_[k])
                    {
                        out_[k] = 0;
                        lost_[k] = 0;
                        back_[k] = 0;
                        bad_[k] = 0;
                        ++readmit_;
                        changed = true;
                    }
                    continue;
                }
                if (back_[k] < (1 << 30))
                    ++back_[k];
                double const l = s.lost_s[k];
                double const f = l >= 50e-6 ? std::min(1.0, l / s.wall_s) : 0.0;
                lost_[k] = 0.75 * lost_[k] + 0.25 * f;
                bad_[k] = f > 0 ? bad_[k] + 1 : 0;
                if (lost_[k] > g_pre_level && (!two_bad_ || bad_[k] >= 2))
                {
                    int n = 0, size = 0;
                    for (std::size_t j = 0; j != M; ++j)
                    {
                        n += out_[j] && ms[j].cls == ms[k].cls;
                        size += ms[j].cls == ms[k].cls;
                    }
                    // at most 3 per class, and never the whole class
                    if (n < std::min(3, size - 1))
                    {
                        out_[k] = 1;
                        since_[k] = 0;
                        wait_[k] = back_[k] < 64 ?
                            std::min(32 * g_pre_retry, 2 * wait_[k]) :
                            g_pre_retry;
                        ++excl_;
                        changed = true;
                    }
                }
            }
            if (changed && fix_)
                for (auto& q : quick_l_)
                    q.second->disturbed();
        }
        std::map<std::string, callstat> callstat_;
        chalpx::graph_driver D_;
        chalpx::plan_book const* load_ = nullptr;
        bool bf_ = false, hpx_ = false, share_ = true, l6_ = false;
        long team_jobs_ = 0, team_restarts_ = 0, team_base_ = 0,
             restart_base_ = 0;
        int ck_ = 0;

        // the hot team starts at this executor's first batch and
        // belongs to it until another executor runs a batch (only ONE team
        // may spin on the cores; two would take turns on every core)
        void ensure_team()
        {
            if (!wants_team(mode_))
                return;
            if (g_team_owner == this)
            {
                team_jobs_ = g_team_obj.team.jobs() - team_base_;
                team_restarts_ = g_team_obj.restarts - restart_base_;
                return;
            }
            if (g_team_owner)
                team_end(g_team_obj);
            team_begin(g_team_obj, G_.members());
            g_team = &g_team_obj;
            g_team_owner = this;
            team_base_ = g_team_obj.team.jobs() - team_jobs_;
            restart_base_ = g_team_obj.restarts - team_restarts_;
        }
        chalpx::graph_learn_options gopt_;
        std::map<std::string, std::unique_ptr<loop_def>> defs_;
        std::map<std::string, std::unique_ptr<strategy>> singles_;
        std::map<std::string, std::unique_ptr<chalpx::graph_learner>> graphs_;
        bool quick_ = false, by_step_ = false;
        chalpx::quick_options qopt_;
        std::map<std::string, std::unique_ptr<chalpx::quick_learner>> quick_l_;
        std::vector<chalpx::quick_learner*> touched_;
        std::map<std::string, int> kinds_;
        std::vector<std::string> last_;
        exec_stats st_;
    };

    std::string graph_text(char const* step)
    {
        auto const recs = chalpx::step_records(step);
        if (recs.empty())
            return "(no graph record)";
        std::string v;
        for (auto const* r : recs)
        {
            std::string w;
            for (std::uint32_t k = 0; k != r->index; ++k)
                if (r->waits_for(int(k)) || r->why[k])
                    w += (w.empty() ? "" : ",") + std::to_string(k) + ":" +
                        chalpx::short_name(chalpx::edge_why(r->why[k]));
            v += (v.empty() ? "" : "  ") + std::to_string(r->index) + "." +
                r->loop + (w.empty() ? "" : "<" + w + ">") +
                (r->flush ? "|" : "");
        }
        if (recs[0]->flags & chalpx::graph_opaque)
            v += "  [opaque]";
        return v;
    }

    // every mode must give the serial result, bit for bit
    template <typename Init, typename Step, typename Sum>
    int check_one(env const& E, std::string const& what, char const* sname,
        std::vector<std::string> const& modes, int steps, Init&& init,
        Step&& step, Sum&& sum, std::string& line)
    {
        init();
        {
            prog_exec ref(E, "serial");
            for (int c = 0; c != steps; ++c)
                ref.step(sname, step);
        }
        double const want = sum();
        int bad = 0;
        for (auto const& m : modes)
        {
            prog_exec X(E, m);
            if (!X.unavailable().empty())
                continue;
            init();
            for (int c = 0; c != steps; ++c)
                X.step(sname, step);
            double const got = sum();
            bool const ok = got == want;
            bad += !ok;
            line += " " + m + (ok ? ":ok" : ":FAILED");
            if (!ok)
                std::printf(
                    "  CHECK FAILED: %s, mode %s: checksum %.17g vs serial %.17g\n",
                    what.c_str(), m.c_str(), got, want);
        }
        return bad;
    }

    int check_steps(env const& E, std::vector<loop_def>& loops,
        std::vector<step_def> const& steps,
        std::function<bool(step_def const&)> const& selected,
        std::vector<std::string> const& modes, int calls)
    {
        int bad = 0;
        for (auto const& S : steps)
        {
            if (!selected(S))
                continue;
            std::string line;
            bad += check_one(
                E, "step " + S.name, S.name.c_str(), modes, calls,
                [&] { init_step(loops, S); }, S.run,
                [&] { return checksum_step(loops, S); }, line);
            std::printf("  check %-16s%s   [%s]\n", S.name.c_str(),
                line.c_str(), graph_text(S.name.c_str()).c_str());
        }
        return bad;
    }

    int check_programs(env const& E, std::vector<program_def> const& progs,
        std::function<bool(program_def const&)> const& selected,
        std::vector<std::string> const& modes, int calls)
    {
        int bad = 0;
        for (auto const& P : progs)
        {
            if (!selected(P))
                continue;
            std::string line;
            bad += check_one(E, "program " + P.name, P.name.c_str(), modes,
                calls, P.init, P.step, P.checksum, line);
            std::printf("  check %-4s%s\n", P.name.c_str(), line.c_str());
        }
        return bad;
    }

    // Time a step function under every mode: learn (until no learner is
    // learning), then reps x (>= rep_s and >= 10 steps); ms per step.
    // Programs also get the "whole run" number: `run_steps` steps from a
    // fresh start, learning included (cold), and again from the plan file the
    // cold run wrote (warm).
    struct timing_row
    {
        std::string what, mode;
        double best_ms = 0, median_ms = 0, learn_ms = 0;
        int learn_steps = 0;
        double run_s = 0, warm_s = 0;
        std::string plan;
    };

    // how long a learner may learn in time_one's steady-state part
    // (--learn-s, default 60 s)
    double g_learn_cap_s = 60;
    bool g_spin_caller = false;    // a neighbour on the caller's core, per mode

    template <typename Init, typename Step>
    timing_row time_one(env const& E, std::string const& what,
        char const* sname, std::string const& mode, int reps, double rep_s,
        int warm, int run_steps, chalpx::quiet_check& quiet, int tries,
        Init&& init, Step&& step, std::FILE* csv, std::string const& plan_file,
        std::string* plans_out)
    {
        timing_row t;
        t.what = what;
        t.mode = mode;
        // ---- the whole run from a fresh start (cold), learning included
        bool const chalpx = mode.rfind("hpx", 0) != 0;
        if (run_steps > 0)
        {
            init();
            prog_exec X(E, mode);
            double const t0 = chalpx::clock_s();
            for (int c = 0; c != run_steps; ++c)
                X.step(sname, step);
            t.run_s = chalpx::clock_s() - t0;
            if (chalpx && !plan_file.empty())
            {
                chalpx::plan_book pb;
                pb.load(plan_file);    // keep other programs' lines
                X.save(pb);
                pb.save(plan_file);
                // ---- warm: the same run, starting from what the cold run learned
                chalpx::plan_book loaded;
                loaded.load(plan_file);
                init();
                prog_exec Y(E, mode, &loaded);
                double const t1 = chalpx::clock_s();
                for (int c = 0; c != run_steps; ++c)
                    Y.step(sname, step);
                t.warm_s = chalpx::clock_s() - t1;
            }
        }
        // ---- steady state
        init();
        prog_exec X(E, mode);
        double learn_s = 0;
        int learn_n = 0;
        for (int w = 0;; ++w)
        {
            bool const l = X.learning() || w == 0;
            // stop learning at 20000 steps or 60 s (a learner that never settles)
            if ((!l || w >= 20000 || learn_s > g_learn_cap_s) &&
                w >= learn_n + warm)
                break;
            double const s = X.step(sname, step);
            if (l)
            {
                learn_s += s;
                learn_n = w + 1;
            }
        }
        t.learn_ms = learn_s * 1e3;
        t.learn_steps = learn_n;
        X.reset_stats();
        std::vector<double> ms;
        for (int rep = 0; rep != reps; ++rep)
        {
            double r = 0;
            int calls = 0;
            auto const v = chalpx::run_quietly(quiet, tries, [&](int) {
                double const t0 = chalpx::clock_s();
                calls = 0;
                while (calls < 10 || chalpx::clock_s() - t0 < rep_s)
                {
                    X.step(sname, step);
                    ++calls;
                }
                r = (chalpx::clock_s() - t0) * 1e3 / calls;
            });
            ms.push_back(r);
            if (csv)
            {
                auto const& st = X.stats();
                std::fprintf(csv,
                    "%s,%s,%d,%d,%.5f,%.2f,%d,%.4f,%.4f,%ld,%ld,%ld,%.4f,%.4f,%.4f,%.4f,%ld,%ld,%d,\"%s\"\n",
                    what.c_str(), mode.c_str(), rep, calls, r, t.learn_ms,
                    t.learn_steps, t.run_s, t.warm_s, st.batches,
                    st.graph_batches, st.seq_batches, st.wait_s[0],
                    st.wait_s[1], st.busy_s[0], st.busy_s[1], st.alias_checked,
                    st.alias_dropped, int(v.quiet), X.plan().c_str());
            }
        }
        t.best_ms = min_of(ms);
        t.median_ms = median(ms);
        t.plan = X.plan();
        if (plans_out && chalpx)
            *plans_out = X.describe_learners();
        return t;
    }

    void print_header()
    {
        std::printf("  %-14s %-15s %9s %9s %8s %7s %9s %9s %9s  %s\n", "",
            "mode", "best ms", "median ms", "vs ref", "learn", "learn ms",
            "run s", "warm s", "what it did");
    }

    void print_row(timing_row const& t, double ref_ms, std::string const& plan)
    {
        std::printf(
            "  %-14s %-15s %9.4f %9.4f %7.2fx %7d %9.1f %9.3f %9.3f  %s\n",
            t.what.c_str(), t.mode.c_str(), t.best_ms, t.median_ms,
            ref_ms > 0 ? ref_ms / t.best_ms : 0.0, t.learn_steps, t.learn_ms,
            t.run_s, t.warm_s, plan.c_str());
        std::fflush(stdout);
    }

    char const* timing_csv_header()
    {
        return "what,mode,rep,steps,ms_per_step,learn_ms,learn_steps,run_s,warm_s,batches,graph_batches,seq_batches,"
               "wait_big_s,wait_little_s,busy_big_s,busy_little_s,alias_checked,alias_dropped,quiet,plan\n";
    }

    // ============================================================= chunks
    // Chunk-size comparison on one class: the CHALPX dealt loop (shared
    // layout) with chunks of k items against HPX's for_loop with
    // dynamic_chunk_size(k); plus own ranges, and fewer writers.
    void run_chunks(env const& E, std::vector<loop_def>& loops,
        std::vector<std::string> const& cloops,
        std::vector<std::uint32_t> const& ks, int reps, double rep_s,
        chalpx::quiet_check& quiet, int tries, std::FILE* csv)
    {
        if (csv)
            std::fprintf(csv,
                "loop,class,how,chunk,cores,rep,ms_per_call,gb_s,busy_cores,quiet\n");
        std::printf(
            "\n== chunks: one loop on ONE class; our dealt chunks of k items vs HPX dynamic_chunk_size(k)\n");
        for (auto const& ln : cloops)
        {
            loop_def* L = find_loop(loops, ln);
            if (!L)
            {
                std::printf("  (no loop '%s')\n", ln.c_str());
                continue;
            }
            L->init();
            for (chalpx::core_class cls :
                {chalpx::core_class::little, chalpx::core_class::big})
            {
                std::vector<chalpx::member> mine;
                for (auto const& m : E.members)
                    if (m.cls == cls)
                        mine.push_back(m);
                std::string const pool = E.pool_of[chalpx::ci(cls)];
                if (mine.empty())
                    continue;
                char const* cname =
                    cls == chalpx::core_class::big ? "big" : "LITTLE";
                std::printf("\n  %s on %zu %s cores (%u items)%s\n",
                    L->name.c_str(), mine.size(), cname, L->n,
                    L->bytes_written > 0 ? "" :
                                           "  (GB/s only for store and triad)");
                std::printf("  %-10s %6s %6s %9s %8s %7s\n", "how", "chunk",
                    "cores", "best ms", "GB/s", "busy");
                chalpx::split_runner R(mine);
                std::size_t const nw = hpx::get_num_worker_threads();
                std::vector<double> busy_w(nw, 0.0);
                body_fn hpx_body = [&](std::uint32_t b, std::uint32_t e) {
                    std::size_t const w = hpx::get_worker_thread_num();
                    double const t = chalpx::clock_s();
                    L->body(b, e);
                    if (w < busy_w.size())
                        busy_w[w] += chalpx::clock_s() - t;
                };
                auto measure = [&](std::string const& how, std::uint32_t k,
                                   int cores, auto&& one) {
                    for (int w = 0; w != 3; ++w)
                        one();
                    std::vector<double> ms;
                    double busy = 0;
                    for (int rep = 0; rep != reps; ++rep)
                    {
                        double r = 0;
                        auto const v =
                            chalpx::run_quietly(quiet, tries, [&](int) {
                                std::fill(busy_w.begin(), busy_w.end(), 0.0);
                                double const t0 = chalpx::clock_s();
                                int calls = 0;
                                while (calls < 10 ||
                                    chalpx::clock_s() - t0 < rep_s)
                                {
                                    one();
                                    ++calls;
                                }
                                double const wall = chalpx::clock_s() - t0;
                                r = wall * 1e3 / calls;
                                double b = 0;
                                for (double x : busy_w)
                                    b += x;
                                busy = wall > 0 ? b / wall : 0;
                            });
                        ms.push_back(r);
                        double const gbs = L->bytes_written > 0 ?
                            L->bytes_written * L->n / (r * 1e-3) / 1e9 :
                            0;
                        if (csv)
                            std::fprintf(csv,
                                "%s,%s,%s,%u,%d,%d,%.5f,%.2f,%.2f,%d\n",
                                L->name.c_str(), cname, how.c_str(), k, cores,
                                rep, r, gbs, busy, int(v.quiet));
                    }
                    double const best = min_of(ms);
                    std::printf("  %-10s %6u %6d %9.4f %8.1f %7.1f\n",
                        how.c_str(), k, cores, best,
                        L->bytes_written > 0 ?
                            L->bytes_written * L->n / (best * 1e-3) / 1e9 :
                            0.0,
                        busy);
                    std::fflush(stdout);
                };
                // our runner: busy time per member
                auto ours = [&](chalpx::split_plan const& p) {
                    return [&, p] {
                        auto const s = R.run(
                            p, L->n, L->chunk, launcher{&R.members()}, L->body);
                        for (std::size_t k = 0;
                             k != s.busy_s.size() && k != R.members().size();
                             ++k)
                            if (R.members()[k].worker < busy_w.size())
                                busy_w[R.members()[k].worker] += s.busy_s[k];
                    };
                };
                chalpx::split_plan base;
                base.set = cls == chalpx::core_class::big ?
                    chalpx::core_set::big :
                    chalpx::core_set::little;
                base.steal[0] = base.steal[1] = false;
                {
                    chalpx::split_plan p = base;
                    measure("own", 1, int(mine.size()), ours(p));
                }
                for (std::uint32_t k : ks)
                {
                    chalpx::split_plan p = base;
                    p.lay = chalpx::layout::shared;
                    p.grain[0] = p.grain[1] = k;
                    measure("dealt", k, int(mine.size()), ours(p));
                }
                // fewer writers, dealt with chunks of 8
                for (std::uint8_t a : {std::uint8_t(4), std::uint8_t(7)})
                    if (a < mine.size())
                    {
                        chalpx::split_plan p = base;
                        p.lay = chalpx::layout::shared;
                        p.grain[0] = p.grain[1] = 8;
                        p.active[0] = p.active[1] = a;
                        measure("dealt-w", 8, a, ours(p));
                    }
                if (pool.empty())
                {
                    std::printf(
                        "  HPX for_loop: needs one pool per class (--pools=2)\n");
                    continue;
                }
                for (std::uint32_t k : ks)
                    measure("hpx-dyn", k, int(mine.size()),
                        [&] { hpx_loop(pool, 0, L->n, k, hpx_body).get(); });
                measure("hpx-for", 0, int(mine.size()),
                    [&] { hpx_loop(pool, 0, L->n, 1, hpx_body, false).get(); });
                measure("hpx-bf", 0, int(mine.size()), [&] {
                    hpx_loop(pool, 0, L->n, 1, hpx_body, true, true).get();
                });
            }
        }
        std::printf(
            "\nbusy = time inside the loop body of all cores / wall time (how many cores were\n"
            "working at once, on average). dealt-w: dealt chunks of 8 on fewer cores.\n");
    }

    // ============================================================ co-run
    // --colo: one program (LULESH) under CHALPX, and (with --llm-model) an LLM
    // serving requests in the SAME process: llama.cpp's graphs run as HPX
    // tasks (ggml_chalpx_set_launcher), on the cores the runtime lends the LLM
    // for each request (--llm-lease). Step times and request records are
    // written with CLOCK_REALTIME stamps, like the two-process baselines.
    double real_now()
    {
        timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
    }

#ifdef CHALPX_WITH_LLAMA
    std::vector<long> g_worker_of_cpu;    // cpu -> HPX worker (-1: none)

    // ggml calls this for every graph, from the LLM's thread (not an HPX
    // thread): one bound task per member on the worker of its cpu, and wait
    void colo_launch(void*, int n, int const* mem, int const* cpus,
        void (*run)(void*, int), void* pool)
    {
        struct wait_state
        {
            int left;
            std::mutex m;
            std::condition_variable cv;
        } w;
        w.left = n;
        std::size_t const nw = chalpx::num_workers();
        for (int i = 0; i < n; ++i)
        {
            int const c = cpus[i];
            long wk = (c >= 0 && std::size_t(c) < g_worker_of_cpu.size()) ?
                g_worker_of_cpu[std::size_t(c)] :
                -1;
            if (wk < 0)
                wk = long(std::size_t(i) % nw);
            int const j = mem[i];
            hpx::post(chalpx::executor_on_big_stack(std::size_t(wk)),
                [&w, run, pool, j] {
                    run(pool, j);
                    std::lock_guard<std::mutex> g(w.m);
                    if (--w.left == 0)
                        w.cv.notify_one();
                });
        }
        std::unique_lock<std::mutex> lk(w.m);
        w.cv.wait(lk, [&] { return w.left == 0; });
    }

    // which cores the LLM gets for a request.
    //   big, little, all: that class / every core (never the simulation's caller's core)
    //   cpus:LIST         a fixed list
    //   auto              learned: each of big, little, all for `per` requests, then the set
    //                     with the best expected score (below); again every `again` requests
    //   auto-slack        the most simulation steps/s among
    //                     the sets whose ms/token is within `slack` of the fastest
    //
    // auto's score of a set c, from what the requests so far measured:
    //   S_c   ms/token on c (median of its requests), S_min the fastest set's
    //   b     the LLM's busy fraction at S_min: lease time so far, each request scaled
    //         to the fastest set (dt * S_min / S_used), over the time since the first
    //         request; b_c = b * S_c / S_min (capped at 0.95)
    //   LLM   latency with queueing, one server and near-constant service time (M/D/1,
    //         Pollaczek-Khinchine): L(S, b) = S (1 + b / (2 (1 - b)));
    //         LLM term = L(S_min, b) / L(S_c, b_c)
    //   sim   steps/s during c's requests r_c, and between requests r_free;
    //         sim term = (1 - b_c) + b_c r_c / r_free
    //   score = LLM term + sim term (the run's "sum": 2 = neither slowed down)
    struct lease_policy
    {
        std::string mode;
        std::uint64_t big = 0, little = 0, all = 0, fixed = 0;
        double slack = 0.10;
        int per = 2, again = 64;
        // auto state
        std::vector<std::string> names{"big", "little", "all"};
        std::vector<std::vector<double>> tpot, rate;
        std::vector<double> req_dt,
            req_tp;    // every request: lease time and ms/token
        int n = 0, choice = -1, cur = 0;
        long steps0 = 0;
        double t0 = 0, t_first = -1;
        long free_steps = 0, free_s0 = 0;
        double free_t = 0, free_t0 = -1;
        std::string label = "-";

        bool learned() const
        {
            return mode == "auto" || mode == "auto-slack";
        }
        // never the simulation's caller's core (it runs its share itself and never yields)
        static std::uint64_t usable(std::uint64_t mk)
        {
            int const cc = g_sim_caller_cpu.load();
            if (cc >= 0 && cc < 64)
                mk &= ~(std::uint64_t(1) << cc);
            return mk;
        }
        std::uint64_t mask_of(std::string const& m) const
        {
            return m == "big" ? big :
                m == "little" ? little :
                m == "all"    ? all :
                                fixed;
        }
        std::uint64_t begin()
        {
            std::string m = mode;
            double const now = real_now();
            long const st = g_sim_steps.load();
            if (free_t0 >= 0)    // the simulation's steps between requests
            {
                free_steps += st - free_s0;
                free_t += now - free_t0;
            }
            if (t_first < 0)
                t_first = now;
            if (learned())
            {
                int const cycle = int(names.size()) * per;
                if (choice < 0)
                    cur = std::min(n / per,
                        int(names.size()) - 1);    // first look at every set
                else if (n >= again && n % again < cycle)
                    cur = (n % again) / per;    // look again
                else
                    cur = choice;
                m = names[std::size_t(cur)];
            }
            label = m;
            steps0 = st;
            t0 = now;
            std::uint64_t mk = usable(mask_of(m));
            if (!mk)    // an empty set (no core of that class): every core but the caller's
            {
                mk = usable(all);
                label = m + "(empty:all)";
            }
            return mk;
        }
        void end(double tp)
        {
            double const now = real_now();
            free_t0 = now;
            free_s0 = g_sim_steps.load();
            if (!learned())
                return;
            double const dt = now - t0;
            if (tpot.empty())
            {
                tpot.resize(names.size());
                rate.resize(names.size());
            }
            if (dt > 0 && tp > 0)
            {
                tpot[std::size_t(cur)].push_back(tp);
                rate[std::size_t(cur)].push_back(
                    double(g_sim_steps.load() - steps0) / dt);
                req_dt.push_back(dt);
                req_tp.push_back(tp);
            }
            ++n;
            int const cycle = int(names.size()) * per;
            bool const explored = (choice < 0 && n == cycle) ||
                (choice >= 0 && n >= again && n % again == cycle);
            if (!explored)
                return;
            auto med = [](std::vector<double> v) {
                if (v.empty())
                    return 0.0;
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            double best_t = 1e30;
            std::vector<double> t(names.size()), r(names.size()),
                sc(names.size(), -1);
            for (std::size_t c = 0; c != names.size(); ++c)
            {
                std::vector<double> a(tpot[c].end() -
                        std::min<std::ptrdiff_t>(
                            per, std::ptrdiff_t(tpot[c].size())),
                    tpot[c].end());
                std::vector<double> b(rate[c].end() -
                        std::min<std::ptrdiff_t>(
                            per, std::ptrdiff_t(rate[c].size())),
                    rate[c].end());
                t[c] = med(a);
                r[c] = med(b);
                if (t[c] > 0)
                    best_t = std::min(best_t, t[c]);
            }
            int pick = 0;
            double b = 0, r_free = 0;
            if (mode == "auto-slack")
            {
                double best_r = -1;
                for (std::size_t c = 0; c != names.size(); ++c)
                    if (t[c] > 0 && t[c] <= (1 + slack) * best_t &&
                        r[c] > best_r)
                    {
                        best_r = r[c];
                        pick = int(c);
                    }
            }
            else
            {
                // busy fraction at the fastest set, and the simulation's speed between requests
                double busy = 0;
                for (std::size_t i = 0; i != req_dt.size(); ++i)
                    busy += req_dt[i] * best_t / req_tp[i];
                double const span = now - t_first;
                b = span > 0 ? std::min(0.95, busy / span) : 0.5;
                r_free = free_t > 0.5 ? double(free_steps) / free_t : 0;
                if (r_free <=
                    0)    // no gap yet: the best rate seen in a request
                    for (double x : r)
                        r_free = std::max(r_free, x);
                auto L = [](double S, double bb) {
                    return S * (1 + bb / (2 * (1 - bb)));
                };
                double best_sc = -1;
                for (std::size_t c = 0; c != names.size(); ++c)
                {
                    if (t[c] <= 0)
                        continue;
                    double const bc = std::min(0.95, b * t[c] / best_t);
                    double const llm = L(best_t, b) / L(t[c], bc);
                    double const sim = (1 - bc) +
                        bc * (r_free > 0 ? std::min(1.0, r[c] / r_free) : 0);
                    sc[c] = llm + sim;
                    if (sc[c] > best_sc)
                    {
                        best_sc = sc[c];
                        pick = int(c);
                    }
                }
            }
            choice = pick;
            std::printf("  lease %s after %d requests:", mode.c_str(), n);
            for (std::size_t c = 0; c != names.size(); ++c)
            {
                std::printf(" %s %.2f ms/token %.1f steps/s", names[c].c_str(),
                    t[c] * 1e3, r[c]);
                if (sc[c] >= 0)
                    std::printf(" score %.2f", sc[c]);
                std::printf(";");
            }
            if (mode == "auto")
                std::printf(
                    " (busy %.2f at the fastest set, %.1f steps/s between requests)",
                    b, r_free);
            std::printf(" -> %s\n", names[std::size_t(pick)].c_str());
            std::fflush(stdout);
        }
    };
#endif

    int run_colo(env const& E, std::vector<program_def> const& progs,
        hpx::program_options::variables_map& vm)
    {
        std::string const pname = vm["programs"].as<std::string>();
        auto const pm = split_list(vm["prog-modes"].as<std::string>());
        std::string const mode = pm.empty() ? std::string("chalpx") : pm.front();
        program_def const* P = nullptr;
        for (auto const& p : progs)
            if (p.name == pname)
                P = &p;
        if (!P)
        {
            std::printf("--colo: no program %s\n", pname.c_str());
            return hpx::local::finalize();
        }
        double const colo_s = vm["colo-s"].as<double>();
        std::string const steps_out = vm["colo-out"].as<std::string>();
        std::string const ready = vm["colo-ready"].as<std::string>();
        std::string const model = vm["llm-model"].as<std::string>();
        std::printf("\n== co-run: %s under %s for %.0f s%s\n", P->name.c_str(),
            mode.c_str(), colo_s,
            model.empty() ? " (no LLM in this process)" :
                            (", LLM in this process, lease " +
                                vm["llm-lease"].as<std::string>())
                                .c_str());
        P->init();
        prog_exec X(E, mode);
        // learn, then a few steps more
        double const tl = chalpx::clock_s();
        for (int w = 0;; ++w)
        {
            X.step(P->name.c_str(), P->step);
            if ((!X.learning() && w >= 50) ||
                chalpx::clock_s() - tl > g_learn_cap_s)
                break;
        }
        std::printf("  learned in %.1f s\n", chalpx::clock_s() - tl);
        std::fflush(stdout);

#ifdef CHALPX_WITH_LLAMA
        std::thread llm;
        std::atomic<bool> llm_done{model.empty()};
        lease_policy L;
        if (!model.empty())
        {
            g_worker_of_cpu.assign(1024, -1);
            std::uint64_t all = 0;
            for (std::size_t w = 0; w != chalpx::num_workers(); ++w)
            {
                int const c = chalpx::worker_cpu(w);
                if (c >= 0 && c < 1024)
                    g_worker_of_cpu[std::size_t(c)] = long(w);
            }
            for (auto const& m : E.members)
                if (m.cpu >= 0 && m.cpu < 64)
                {
                    std::uint64_t const b = std::uint64_t(1) << m.cpu;
                    all |= b;
                    (m.cls == chalpx::core_class::big ? L.big : L.little) |= b;
                }
            L.all = all;
            if (!L.big ||
                !L.little)    // one core class only: nothing to choose between classes
                L.names = {"all"};
            L.mode = vm["llm-lease"].as<std::string>();
            L.slack = vm["llm-slack"].as<double>();
            if (L.mode.rfind("cpus:", 0) == 0)
            {
                for (int c : llmd::parse_cpus(L.mode.substr(5)))
                    if (c >= 0 && c < 64)
                        L.fixed |= std::uint64_t(1) << c;
                L.mode = "fixed";
            }
            llmd::options o;
            o.model = model;
            o.trace = vm["llm-trace"].as<std::string>();
            o.rate = vm["llm-rate"].as<double>();
            o.dur_s = vm["llm-dur"].as<double>();
            o.max_ctx = vm["llm-max-ctx"].as<int>();
            o.max_gen = vm["llm-max-gen"].as<int>();
            o.out = vm["llm-out"].as<std::string>();
            o.tag = vm["llm-tag"].as<std::string>();
            o.greedy_n = vm["llm-greedy"].as<int>();
            o.greedy_out = vm["llm-greedy-out"].as<std::string>();
            o.n_threads = int(E.members.size());
            std::string cl;
            for (auto const& m : E.members)
                cl += (cl.empty() ? "" : ",") + std::to_string(m.cpu);
            o.cpus =
                cl;    // one ggml member per CHALPX core; the lease picks who takes part
            setenv("GGML_CHALPX", "1", 1);
            ggml_chalpx_set_launcher(colo_launch, nullptr);
            llmd::hooks h;
            h.begin = [&](int, int, int) {
                std::uint64_t const m = L.begin();
                ggml_chalpx_set_allowed(m);
                g_lease.store(m);
                // the LLM's own thread (graph building, waiting) runs on the lent cores too:
                // between graphs their workers idle, so it takes nothing from the simulation
                cpu_set_t cs;
                CPU_ZERO(&cs);
                for (int c = 0; c < 64; ++c)
                    if ((m >> c) & 1u)
                        CPU_SET(c, &cs);
                if (m)
                    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            };
            h.end = [&](int i, double tp, double) {
                g_lease.store(0);
                if (i >= 0)
                    L.end(tp);
            };
            h.label = [&] { return L.label; };
            llm = std::thread([o, h, &llm_done] {
                llmd::run(o, h);
                llm_done = true;
            });
        }
#else
        bool const llm_done = true;
        if (!model.empty())
            std::printf(
                "  (this chalpx_bench was built without llama.cpp: -DCHALPX_LLAMA_SRC=...)\n");
#endif
        // --colo-hold=big|little: those cores are lent the whole time, to nobody (no LLM):
        // how fast the simulation runs on the rest (a diagnostic for the co-run)
        std::string const hold = vm["colo-hold"].as<std::string>();
        if (!hold.empty() && model.empty())
        {
            std::uint64_t mk = 0;
            for (auto const& m : E.members)
                if (m.cpu >= 0 && m.cpu < 64 &&
                    (m.cls == chalpx::core_class::big) == (hold == "big"))
                    mk |= std::uint64_t(1) << m.cpu;
            int const cc = g_sim_caller_cpu.load();
            if (cc >= 0 && cc < 64)
                mk &= ~(std::uint64_t(1) << cc);
            g_lease.store(mk);
            std::printf(
                "  holding the %s cores the whole run (no LLM): mask 0x%llx, caller cpu %d\n",
                hold.c_str(), (unsigned long long) mk, cc);
            std::fflush(stdout);
        }
        if (!ready.empty())
            if (std::FILE* f = std::fopen(ready.c_str(), "w"))
                std::fclose(f);
        std::vector<double> t_end;
        t_end.reserve(1 << 20);
        double const t0 = real_now();
        while (real_now() - t0 < colo_s || !llm_done)
        {
            X.step(P->name.c_str(), P->step);
            t_end.push_back(real_now());
            g_sim_steps.fetch_add(1, std::memory_order_relaxed);
        }
#ifdef CHALPX_WITH_LLAMA
        if (llm.joinable())
            llm.join();
        g_lease.store(0);
#endif
        g_lease.store(0);
        double const t1 = real_now();
        std::printf("  co-run %s %s: %zu steps in %.1f s = %.2f steps/s\n",
            P->name.c_str(), mode.c_str(), t_end.size(), t1 - t0,
            double(t_end.size()) / (t1 - t0));
        if (!steps_out.empty())
            if (std::FILE* f = std::fopen(steps_out.c_str(), "w"))
            {
                std::fprintf(f, "# %s %s start %.6f\n", P->name.c_str(),
                    mode.c_str(), t0);
                for (double t : t_end)
                    std::fprintf(f, "%.6f\n", t);
                std::fclose(f);
            }
        std::fflush(stdout);
        return hpx::local::finalize();
    }

    // ======================================================= HPX executor
    // --exec-check: HPX's own algorithms through the CHALPX executor
    // (executor.hpp) must give the same result, bit for bit, as the serial
    // reference and as the same loops called through R.loop. Loops: a
    // triad (for_loop), a stencil with neighbours (for_loop over rows,
    // different item counts), a reduction (hpx::transform_reduce: the
    // executor's bulk path WITH results) and hpx::for_each over a vector.
    // And: an item that throws reaches the caller as hpx::exception_list.
    int run_exec_check(
        env const& E, std::vector<std::string> const& modes, int steps)
    {
        std::size_t const n = 100000, rows = 300, cols = 257;
        std::vector<double> a(n), b(n), c(n), g(rows * cols), h(rows * cols);
        double red = 0;
        auto init = [&] {
            for (std::size_t i = 0; i != n; ++i)
            {
                a[i] = 0;
                b[i] = 1.0 + 1e-3 * double(i % 977);
                c[i] = 2.0 - 1e-4 * double(i % 313);
            }
            for (std::size_t i = 0; i != g.size(); ++i)
                g[i] = h[i] = double(i % 101) * 0.01;
            red = 0;
        };
        auto triad_i = [&](std::size_t i) {
            a[i] = a[i] * 0.5 + b[i] + 1.5 * c[i];
        };
        auto row_i = [&](std::size_t r) {
            if (r == 0 || r + 1 == rows)
                return;
            for (std::size_t j = 1; j + 1 < cols; ++j)
                h[r * cols + j] = 0.2 *
                    (g[r * cols + j] + g[(r - 1) * cols + j] +
                        g[(r + 1) * cols + j] + g[r * cols + j - 1] +
                        g[r * cols + j + 1]);
        };
        auto copy_i = [&](std::size_t r) {
            for (std::size_t j = 0; j != cols; ++j)
                g[r * cols + j] = h[r * cols + j];
        };
        auto sum = [&] {
            double s = red;
            for (std::size_t i = 0; i != n; ++i)
                s += a[i] * double(1 + i % 7);
            for (std::size_t i = 0; i != g.size(); ++i)
                s += g[i] * double(1 + i % 5);
            return s;
        };
        // one step through R.loop (the reference way programs call CHALPX)
        auto step_loop = [&](chalpx::step_runner& R) {
            struct d_t
            {
                decltype(triad_i)* t;
                decltype(row_i)* r;
                decltype(copy_i)* c;
            } d{&triad_i, &row_i, &copy_i};
            R.loop(
                "x-triad", std::uint32_t(n),
                [](d_t& d, std::uint32_t b, std::uint32_t e) {
                    for (std::uint32_t i = b; i != e; ++i)
                        (*d.t)(i);
                },
                d);
            R.loop(
                "x-stencil", std::uint32_t(rows),
                [](d_t& d, std::uint32_t b, std::uint32_t e) {
                    for (std::uint32_t i = b; i != e; ++i)
                        (*d.r)(i);
                },
                d);
            R.loop(
                "x-copy", std::uint32_t(rows),
                [](d_t& d, std::uint32_t b, std::uint32_t e) {
                    for (std::uint32_t i = b; i != e; ++i)
                        (*d.c)(i);
                },
                d);
            R.end();
            // the reduction, serially in item order (what the executor's
            // per-item results must reproduce)
            double s = 0;
            for (std::size_t i = 0; i < n; i += 97)
                s += a[i] * b[i];
            red += s * 1e-6;
        };
        // the same step through HPX's algorithms on the CHALPX executor
        auto step_exec = [&](chalpx::step_runner& R) {
            namespace ex = hpx::execution::experimental;
            chalpx::chalpx_executor X(R);
            auto pol = hpx::execution::par.on(X);
            hpx::experimental::for_loop(
                hpx::execution::par.on(ex::with_annotation(X, "x-triad")),
                std::size_t(0), n, triad_i);
            hpx::experimental::for_loop(
                hpx::execution::par.on(ex::with_annotation(X, "x-stencil")),
                std::size_t(0), rows, row_i);
            std::vector<std::size_t> idx(rows);
            for (std::size_t r = 0; r != rows; ++r)
                idx[r] = r;
            hpx::for_each(
                pol, idx.begin(), idx.end(), [&](std::size_t r) { copy_i(r); });
            // a reduction with results per item: one item per 97 elements,
            // so the order of the additions is the serial one only if the
            // executor returns the results in shape order
            std::size_t const m = (n + 96) / 97;
            std::vector<double> part(m);
            hpx::experimental::for_loop(pol, std::size_t(0), m,
                [&](std::size_t k) { part[k] = a[k * 97] * b[k * 97]; });
            double s = 0;
            for (double x : part)
                s += x;
            red += s * 1e-6;
        };
        int bad = 0;
        init();
        {
            prog_exec ref(E, "serial");
            for (int k = 0; k != steps; ++k)
                ref.step("exec-check", step_loop);
        }
        double const want = sum();
        std::printf(
            "\n== exec-check: HPX algorithms through the CHALPX executor, %d steps, serial checksum %.17g\n",
            steps, want);
        // results with values (transform_reduce): the executor's bulk path
        // that returns one result per item, in shape order
        {
            prog_exec X(
                E, modes.empty() ? std::string("chalpx") : modes.front());
            double r1 = 0;
            X.step("exec-reduce", [&](chalpx::step_runner& R) {
                chalpx::chalpx_executor ex(R);
                r1 = hpx::transform_reduce(hpx::execution::par.on(ex),
                    b.begin(), b.end(), c.begin(), 0.0);
            });
            double r0 = 0;
            for (std::size_t i = 0; i != n; ++i)
                r0 += b[i] * c[i];
            bool const ok = std::abs(r1 - r0) <= 1e-9 * std::abs(r0);
            bad += !ok;
            std::printf(
                "  transform_reduce through the executor: %.17g vs serial %.17g (%s, sums in another order "
                "so equal to 1e-9)\n",
                r1, r0, ok ? "ok" : "FAILED");
        }
        // an item that throws
        {
            prog_exec X(
                E, modes.empty() ? std::string("chalpx") : modes.front());
            bool caught = false;
            std::atomic<int> ran{0};
            X.step("exec-throw", [&](chalpx::step_runner& R) {
                chalpx::chalpx_executor ex(R);
                try
                {
                    hpx::experimental::for_loop(
                        hpx::execution::par.on(ex), 0, 1000, [&](int i) {
                            ++ran;
                            if (i == 517)
                                throw std::runtime_error("item 517");
                        });
                }
                catch (hpx::exception_list const& l)
                {
                    caught = l.size() >= 1;
                }
                catch (std::exception const&)
                {
                    caught = true;
                }
            });
            bad += !caught || ran.load() != 1000;
            std::printf("  an item that throws: %s (%d of 1000 items ran)\n",
                caught && ran.load() == 1000 ?
                    "ok, the caller gets the exception" :
                    "FAILED",
                ran.load());
        }
        for (auto const& m : modes)
        {
            for (int how = 0; how != 2; ++how)
            {
                prog_exec X(E, m);
                if (!X.unavailable().empty())
                {
                    std::printf("  %-14s skipped: %s\n", m.c_str(),
                        X.unavailable().c_str());
                    break;
                }
                init();
                for (int k = 0; k != steps; ++k)
                {
                    if (how == 0)
                        X.step("exec-check", step_loop);
                    else
                        X.step("exec-check", step_exec);
                }
                double const got = sum();
                bool const ok = got == want;
                bad += !ok;
                // the plans CHALPX used in the last step (which classes,
                // shares, items): shows the loops went through its runner
                std::printf(
                    "  %-14s %-22s %s  checksum %.17g  %s\n      last step: %s\n",
                    m.c_str(), how ? "for_loop(par.on(exec))" : "R.loop",
                    ok ? "ok    " : "FAILED", got,
                    X.learning() ? "  (still learning)" : "", X.plan().c_str());
            }
        }
        std::printf("exec-check: %s\n", bad ? "FAILED" : "all ok");
        return bad;
    }

    // --exec-overhead: what one loop call costs (as --overhead)
    // with HPX's own low-overhead path next to it:
    //   hpx-for       HPX's default for_loop (par, the stock parallel
    //                 executor) on the caller's pool
    //   fj-static     for_loop on HPX's fork_join_executor, loop_schedule::static_
    //   fj-dynamic    ... loop_schedule::dynamic (HPX's in-range stealing)
    //   team          CHALPX's runner with its hot team (--overhead's number)
    //   chalpx-loop   the whole CHALPX system (prog_exec, mode chalpx: learner,
    //                 sticky groups, sit-out and run-queue checks), one loop
    //                 per step through R.loop
    //   chalpx-for    the same through hpx::experimental::for_loop on the
    //                 CHALPX executor (executor.hpp)
    // All on the same workers: run it with --pools=1 (one pool of all cores,
    // as --overhead), so that the fork_join_executor, which
    // serves one pool, spans every core too.
    void run_exec_overhead(env const& E, int reps, std::FILE* csv)
    {
        std::uint32_t const n = 2048;
        static constexpr int iters_list[] = {0, 16, 64, 256, 1024, 4096};
        ovh_data d;
        d.out.assign(n, 0);
        body_fn body = [&d](std::uint32_t b, std::uint32_t e) {
            ovh_items(d, b, e);
        };
        auto per_i = [&d](std::uint32_t i) { ovh_items(d, i, i + 1); };
        chalpx::split_runner R(E.members);
        chalpx::split_plan cap;
        for (int c = 0; c != 2; ++c)
            for (int k = 0; k != chalpx::max_clusters; ++k)
            {
                double sum = 0;
                int cnt = 0;
                for (auto const& m : R.members())
                    if (chalpx::ci(m.cls) == c && m.cluster == k && m.cpu >= 0)
                    {
                        sum += double(chalpx::machine()
                                          .facts[std::size_t(m.cpu)]
                                          .capacity);
                        ++cnt;
                    }
                cap.w[c][k] = cnt && sum > 0 ? sum / cnt : 1.0;
            }
        namespace ex = hpx::execution::experimental;
        std::printf(
            "\n== exec-overhead: one loop call of %u items, each a chain of `iters` FMAs, %zu workers "
            "(median of %d calls, us per call)\n",
            n, R.members().size(), reps);
        std::printf("  %6s %9s %9s %9s %9s %9s %11s %11s\n", "iters", "serial",
            "hpx-for", "fj-static", "fj-dynamic", "team", "chalpx-loop",
            "chalpx-for");
        if (csv)
            std::fprintf(
                csv, "iters,serial_us,mode,us_per_loop,p10_us,p90_us\n");
        for (int iters : iters_list)
        {
            d.iters = iters;
            double const t0 = chalpx::clock_s();
            for (int r = 0; r != 20; ++r)
                body(0, n);
            double const serial_us = (chalpx::clock_s() - t0) / 20 * 1e6;
            std::printf("  %6d %9.1f", iters, serial_us);
            auto measure = [&](char const* mode, int width, auto&& one) {
                std::vector<double> t;
                for (int w = 0; w != std::max(10, reps / 20); ++w)
                    one();
                for (int r = 0; r != reps; ++r)
                {
                    double const a = chalpx::clock_s();
                    one();
                    t.push_back((chalpx::clock_s() - a) * 1e6);
                }
                std::sort(t.begin(), t.end());
                double const med = t[t.size() / 2], p10 = t[t.size() / 10],
                             p90 = t[t.size() * 9 / 10];
                std::printf(" %*.2f", width, med);
                if (csv)
                    std::fprintf(csv, "%d,%.3f,%s,%.4f,%.4f,%.4f\n", iters,
                        serial_us, mode, med, p10, p90);
                std::fflush(stdout);
            };
            // HPX: the stock parallel executor, then the fork-join executor
            // (created on the caller's pool, the caller takes part)
            measure("hpx-for", 9, [&] {
                hpx::experimental::for_loop(
                    hpx::execution::par, std::uint32_t(0), n, per_i);
            });
            {
                ex::fork_join_executor fj(hpx::threads::thread_priority::bound,
                    hpx::threads::thread_stacksize::small_,
                    ex::fork_join_executor::loop_schedule::static_);
                measure("fj-static", 9, [&] {
                    hpx::experimental::for_loop(
                        hpx::execution::par.on(fj), std::uint32_t(0), n, per_i);
                });
            }
            {
                ex::fork_join_executor fj(hpx::threads::thread_priority::bound,
                    hpx::threads::thread_stacksize::small_,
                    ex::fork_join_executor::loop_schedule::dynamic);
                measure("fj-dynamic", 9, [&] {
                    hpx::experimental::for_loop(
                        hpx::execution::par.on(fj), std::uint32_t(0), n, per_i);
                });
            }
            {
                team_scope ts(R.members(), true);
                measure("team", 9,
                    [&] { R.run(cap, n, 1, launcher{&R.members()}, body); });
            }
            // the whole system; it learns in the warm-up calls first
            auto chalpx = [&](char const* mode, bool through_for) {
                prog_exec X(E, "chalpx");
                auto one = [&] {
                    if (through_for)
                        X.step("ovh", [&](chalpx::step_runner& RR) {
                            chalpx::chalpx_executor cx(RR);
                            hpx::experimental::for_loop(
                                hpx::execution::par.on(
                                    ex::with_annotation(cx, "ovh")),
                                std::uint32_t(0), n, per_i);
                        });
                    else
                        X.step("ovh", [&](chalpx::step_runner& RR) {
                            RR.loop(
                                "ovh", n,
                                [](ovh_data& dd, std::uint32_t b,
                                    std::uint32_t e) { ovh_items(dd, b, e); },
                                d);
                        });
                };
                for (int w = 0; w != 300 && X.learning(); ++w)
                    one();
                measure(mode, 11, one);
            };
            chalpx("chalpx-loop", false);
            chalpx("chalpx-for", true);
            std::printf("\n");
        }
        std::printf(
            "\nteam = the --overhead number (CHALPX runner, hot team, fixed plan). chalpx-* include "
            "the learner and the\nsit-out/run-queue checks of mode chalpx; chalpx-for adds HPX's algorithm "
            "and the executor on top of chalpx-loop.\n");
    }

}    // namespace

int hpx_main(hpx::program_options::variables_map& vm)
{
    chalpx::print_pools();
    for (auto const& p : chalpx::pool_problems())
        std::printf("PROBLEM: %s\n", p.c_str());
    chalpx::quiet_check quiet;
    std::printf("%s\n", quiet.describe().c_str());

    env E;
    for (chalpx::core_class c :
        {chalpx::core_class::big, chalpx::core_class::little})
        for (std::size_t w : chalpx::workers_of(c))
            E.members.push_back(
                {w, c, chalpx::worker_cluster(w), chalpx::worker_cpu(w)});
    for (auto const& pl : chalpx::plans())
    {
        if (pl.mixed)
            E.pool_all = pl.name;
        else
        {
            std::string& p = E.pool_of[chalpx::ci(pl.cls)];
            p = p.empty() ? pl.name :
                            std::string("\x01");    // more than one pool: none
        }
    }
    for (auto& p : E.pool_of)
        if (p == "\x01")
            p.clear();
    if (chalpx::plans().size() == 1 && !chalpx::plans().front().mixed)
        E.pool_all = chalpx::plans().front().name;
    E.steal_min_us = vm["steal-min-us"].as<double>();
    // --mix=B+L: CHALPX uses only B big and L LITTLE cores, taken
    // from both clusters in turn (the HPX baselines keep all cores)
    if (std::string const mix = vm["mix"].as<std::string>(); !mix.empty())
    {
        int want[2] = {0, 0};
        if (std::sscanf(mix.c_str(), "%d+%d", &want[0], &want[1]) != 2)
        {
            std::printf(
                "--mix=%s: expected B+L, for example 5+5\n", mix.c_str());
            return hpx::local::finalize();
        }
        std::vector<chalpx::member> keep;
        for (int c = 0; c != 2; ++c)
        {
            std::vector<chalpx::member> byc[chalpx::max_clusters];
            for (auto const& m : E.members)
                if (chalpx::ci(m.cls) == c)
                    byc[std::clamp(m.cluster, 0, chalpx::max_clusters - 1)]
                        .push_back(m);
            int taken = 0;
            for (std::size_t i = 0; taken < want[c]; ++i)
            {
                bool any = false;
                for (int k = 0; k != chalpx::max_clusters && taken < want[c];
                     ++k)
                    if (i < byc[k].size())
                    {
                        keep.push_back(byc[k][i]);
                        ++taken;
                        any = true;
                    }
                if (!any)
                    break;
            }
        }
        E.members = keep;
        std::printf("--mix=%s: CHALPX uses these cores only\n", mix.c_str());
        std::string cl;
        for (auto const& m : keep)
            cl += (cl.empty() ? "" : ",") + std::to_string(m.cpu);
        std::printf("mix cpus: %s\n", cl.c_str());
        if (vm.count("print-mix"))
            return hpx::local::finalize();
    }

    std::printf("members: %zu big + %zu LITTLE\n",
        std::size_t(std::count_if(E.members.begin(), E.members.end(),
            [](auto const& m) { return m.cls == chalpx::core_class::big; })),
        std::size_t(std::count_if(
            E.members.begin(), E.members.end(), [](auto const& m) {
                return m.cls == chalpx::core_class::little;
            })));

    kdata D;
    auto loops = make_loops(vm["size"].as<double>(), D);
    auto const steps = make_steps(D, loops);
    app_data A;
    auto progs = make_programs(A, vm["prog-size"].as<double>());
    // the known suites (NAS, PolyBench); with --suites the
    // programs stay only if the list says l7
    if (std::string const sl = vm["suites"].as<std::string>(); !sl.empty())
    {
        if (sl.find("l7") == std::string::npos)
            progs.clear();
        std::string const cls = vm["npb-class"].as<std::string>();
        add_suites(progs, sl, cls.empty() ? 'B' : char(std::toupper(cls[0])),
            vm["poly-size"].as<std::string>());
        std::printf("suites %s: NPB class %s, PolyBench %s, %zu programs\n",
            sl.c_str(), cls.c_str(), vm["poly-size"].as<std::string>().c_str(),
            progs.size());
    }
    g_learn_cap_s = vm["learn-s"].as<double>();
    g_spin_caller = vm.count("spin-caller") != 0;
    g_lease_memory = vm["lease-memory"].as<int>() != 0;
    g_pre_level = vm["pre-level"].as<double>();
    g_runq = vm["runq"].as<int>() != 0;
    g_rq_window = vm["rq-window"].as<double>();
    g_pre_retry = vm["pre-retry"].as<int>();
    g_hop_level = vm["hop-level"].as<double>();
    auto const want_loops = split_list(vm["loops"].as<std::string>());
    auto const modes = split_list(vm["modes"].as<std::string>());
    double const rep_s = vm["rep-s"].as<double>();
    int const reps = vm["reps"].as<int>();
    int const tries = vm["tries"].as<int>();
    int const warm = vm["warm"].as<int>();
    std::string const out = vm["out"].as<std::string>();
    std::string const host = hostname();
    int const npools = int(chalpx::plans().size());
    std::string const ptag = "-p" + std::to_string(npools);
    auto selected = [&](loop_def const& l) {
        return want_loops.empty() ||
            std::find(want_loops.begin(), want_loops.end(), l.name) !=
            want_loops.end();
    };
    bool const no_check = vm.count("no-check") != 0;

    // =============================================== the plugin's records
    print_sites(loops);
    std::printf(
        "\n== the record's seed (model.hpp, off by default) and the steps' graph records\n"
        "   (i.loop<k:why> = loop call i waits for call k; | = statements after it need loops done)\n");
    for (auto const& L : loops)
        if (L.site)
            std::printf("  %-8s seed %s  (%s)\n", L.name.c_str(),
                L.seed.share >= 0 ? (std::to_string(L.seed.share).substr(0, 5) +
                                        (L.seed.one_pass ? ", one-pass" : ""))
                                        .c_str() :
                                    "-",
                L.seed.why);
    for (auto const& S : steps)
        std::printf("  step %-16s %s\n", S.name.c_str(),
            graph_text(S.name.c_str()).c_str());
    for (auto const& P : progs)
    {
        if (P.steps.empty())
            std::printf("  program %-4s %s\n", P.name.c_str(),
                graph_text(P.name.c_str()).c_str());
        for (auto const& sn : P.steps)
            std::printf("  program %-10s step %-14s %s\n", P.name.c_str(),
                sn.c_str(), graph_text(sn.c_str()).c_str());
    }
    if (vm.count("sites"))
        return hpx::local::finalize();

    // ================================================== co-run with an LLM
    if (vm.count("colo"))
        return run_colo(E, progs, vm);

    // ================================================== steps and programs
    if (vm.count("steps") || vm.count("programs"))
    {
        bool const is_steps = vm.count("steps") != 0;
        auto const want =
            split_list(is_steps ? vm["steps"].as<std::string>() :
                                  vm["programs"].as<std::string>());
        auto pick = [&](std::string const& n) {
            return want.empty() ||
                std::find(want.begin(), want.end(), n) != want.end();
        };
        auto const pmodes = split_list(vm["prog-modes"].as<std::string>());
        auto const cmodes = split_list(vm["check-modes"].as<std::string>());
        int const check_calls = vm["check-steps"].as<int>();
        if (!no_check)
        {
            std::printf(
                "\n== check %s: every mode gives the serial result, bit for bit (%d steps each)\n",
                is_steps ? "steps" : "programs", check_calls);
            int const bad = is_steps ?
                check_steps(
                    E, loops, steps,
                    [&](step_def const& x) { return pick(x.name); }, cmodes,
                    check_calls) :
                check_programs(
                    E, progs,
                    [&](program_def const& x) { return pick(x.name); }, cmodes,
                    check_calls);
            std::printf("check: %s\n", bad ? "FAILED" : "PASS");
            if (bad)
                return hpx::local::finalize();
        }
        std::string const plan_file = vm["plans"].as<std::string>();
        int const run_steps_opt = is_steps ? 0 : vm["run-steps"].as<int>();
        int run_steps = run_steps_opt;
        // ---- --verify = the suites' own check: NITER steps from
        // init() in every mode, then the official reference values
        if (!is_steps && vm.count("verify"))
        {
            std::FILE* vcsv = open_csv(out, "verify-" + host + ptag + ".csv");
            if (vcsv)
                std::fprintf(vcsv, "what,mode,niter,run_s,ok,detail\n");
            std::printf(
                "\n== verify: NITER steps from init() in every mode, then the suite's own check\n");
            int vbad = 0;
            for (auto const& P : progs)
            {
                if (!pick(P.name) || !P.verify || P.niter <= 0)
                    continue;
                for (auto const& m : pmodes)
                {
                    {
                        prog_exec probe(E, m);
                        if (!probe.unavailable().empty())
                            continue;
                    }
                    P.init();
                    double run_s = 0;
                    {
                        prog_exec X(E, m);
                        double const t0 = chalpx::clock_s();
                        for (int c = 0; c != P.niter; ++c)
                            X.step(P.name.c_str(), P.step);
                        run_s = chalpx::clock_s() - t0;
                    }
                    bool ok = false;
                    std::string const detail = P.verify(ok);
                    vbad += !ok;
                    std::printf("  %-12s %-15s %4d steps %9.3f s  %s  %s\n",
                        P.name.c_str(), m.c_str(), P.niter, run_s,
                        ok ? "VERIFIED" : "FAILED  ", detail.c_str());
                    std::fflush(stdout);
                    if (vcsv)
                        std::fprintf(vcsv, "%s,%s,%d,%.4f,%d,\"%s\"\n",
                            P.name.c_str(), m.c_str(), P.niter, run_s, int(ok),
                            detail.c_str());
                }
            }
            if (vcsv)
                std::fclose(vcsv);
            std::printf(
                "verify: %s (%d failed)\n", vbad ? "FAILED" : "PASS", vbad);
            return hpx::local::finalize();
        }
        std::FILE* csv = open_csv(out,
            std::string(is_steps ? "steps-" : "programs-") + host + ptag +
                ".csv");
        if (csv)
            std::fprintf(csv, "%s", timing_csv_header());
        std::printf(
            "\n== %s: ms per step after learning (best and median of %d repetitions of >= %.2f s)%s\n",
            is_steps ? "steps" : "programs", reps, rep_s,
            run_steps > 0 ?
                "; run s = a whole run of --run-steps steps from a fresh start, warm s = the same "
                "run starting from the plan file the first one wrote" :
                "");
        print_header();
        auto one = [&](std::string const& what, char const* sname, auto&& init,
                       auto&& stepfn) {
            if (is_steps)
                std::printf("  %-14s graph: %s\n", what.c_str(),
                    graph_text(sname).c_str());
            else
                std::printf("  %-14s graph: %s\n", what.c_str(),
                    graph_text(sname).c_str());
            double ref = 0;
            std::string learned;
            for (auto const& m : pmodes)
            {
                prog_exec probe(E, m);
                if (!probe.unavailable().empty())
                {
                    std::printf("  %-14s %-15s (%s)\n", "", m.c_str(),
                        probe.unavailable().c_str());
                    continue;
                }
                std::string pl;
                bool const tell = m == "sticky" || m == "quick" ||
                    m.rfind("l10", 0) == 0 || m.rfind("chalpx", 0) == 0 ||
                    m.rfind("set-", 0) == 0;
                chalpx::caller_spinner spin;
                g_hops = g_hop_stuck = 0;
                if (g_spin_caller)
                {
                    spin.start();
                    std::printf(
                        "  %-14s %-15s (neighbour on the caller's cpu %d)\n",
                        "", m.c_str(), spin.cpu);
                }
                timing_row const t = time_one(E, what, sname, m, reps, rep_s,
                    warm, run_steps, quiet, tries, init, stepfn, csv, plan_file,
                    (m == "graph" || tell) ? &pl : nullptr);
                spin.stop();
                if (ref <= 0)
                    ref = t.best_ms;    // the first mode is the reference
                print_row(t, ref, t.plan);
                if (tell && !pl.empty())
                {
                    std::printf("  learned %s %s:\n%s", what.c_str(), m.c_str(),
                        pl.c_str());
                    pl.clear();
                }
                if (!pl.empty())
                    learned = pl;
            }
            if (!learned.empty())
                std::printf(
                    "  what the graph mode learned:\n%s", learned.c_str());
        };
        if (is_steps)
        {
            for (auto const& S : steps)
                if (pick(S.name))
                    one(
                        S.name, S.name.c_str(), [&] { init_step(loops, S); },
                        S.run);
        }
        else
        {
            for (auto const& P : progs)
                if (pick(P.name))
                {
                    std::printf("  %s: %s\n", P.name.c_str(), P.what.c_str());
                    // --run-steps=-1: one official run (the suite's NITER)
                    run_steps = run_steps_opt >= 0 ?
                        run_steps_opt :
                        (P.niter > 0 ? P.niter : 50);
                    one(P.name, P.name.c_str(), P.init, P.step);
                    for (auto const& sn : P.steps)
                        std::printf("  %-14s step %s: %s\n", "", sn.c_str(),
                            graph_text(sn.c_str()).c_str());
                }
        }
        if (csv)
            std::fclose(csv);
        std::printf(
            "\nvs ref > 1: faster than the first mode (%s). learn = steps until no learner was "
            "learning.\n",
            pmodes.empty() ? "" : pmodes.front().c_str());
        return hpx::local::finalize();
    }

    // ============================================================= overhead
    if (vm.count("overhead"))
    {
        std::FILE* ocsv = open_csv(out, "overhead-" + host + ptag + ".csv");
        run_overhead(E, vm["overhead-reps"].as<int>(), ocsv);
        if (ocsv)
            std::fclose(ocsv);
        return hpx::local::finalize();
    }

    // ============================================================= HPX executor
    if (vm.count("exec-check"))
    {
        std::vector<std::string> em =
            split_list(vm["exec-modes"].as<std::string>());
        int const bad = run_exec_check(E, em, vm["exec-steps"].as<int>());
        hpx::local::finalize();
        return bad ? 1 : 0;
    }
    if (vm.count("exec-overhead"))
    {
        std::FILE* ocsv =
            open_csv(out, "exec-overhead-" + host + ptag + ".csv");
        run_exec_overhead(E, vm["overhead-reps"].as<int>(), ocsv);
        if (ocsv)
            std::fclose(ocsv);
        return hpx::local::finalize();
    }

    // ============================================================= chunks
    if (vm.count("chunks"))
    {
        std::vector<std::uint32_t> ks;
        for (auto const& k : split_list(vm["chunk-sizes"].as<std::string>()))
            ks.push_back(std::uint32_t(std::max(1, std::atoi(k.c_str()))));
        std::FILE* ccsv = open_csv(out, "chunks-" + host + ptag + ".csv");
        run_chunks(E, loops, split_list(vm["chunk-loops"].as<std::string>()),
            ks, reps, rep_s, quiet, tries, ccsv);
        if (ccsv)
            std::fclose(ccsv);
        return hpx::local::finalize();
    }

    // ============================================================= trials
    if (vm["trials"].as<int>() > 0)
    {
        std::FILE* tcsv = open_csv(out, "trials-" + host + ptag + ".csv");
        run_trials(E, loops, selected,
            split_list(vm["trial-modes"].as<std::string>()),
            vm["trials"].as<int>(), rep_s, quiet, tries, tcsv);
        if (tcsv)
            std::fclose(tcsv);
        return hpx::local::finalize();
    }

    // ============================================================ writers
    if (vm.count("writers"))
    {
        std::FILE* wcsv = open_csv(out, "writers-" + host + ptag + ".csv");
        run_writers(E, loops, split_list(vm["writer-loops"].as<std::string>()),
            reps, rep_s, quiet, tries, wcsv);
        if (wcsv)
            std::fclose(wcsv);
        return hpx::local::finalize();
    }

    // =================================================== drift experiment
    if (vm.count("drift"))
    {
        double const total = vm["drift-s"].as<double>();
        double const period = vm["drift-period"].as<double>();
        std::FILE* dcsv = open_csv(out, "drift-" + host + ptag + ".csv");
        if (dcsv)
            std::fprintf(dcsv,
                "loop,mode,t_s,phase,calls,ms_per_call,little_share,scheme,relearns,relearns_ratio,ratio\n");
        std::printf(
            "\n== drift: loop 'phased' = fma (compute) and store take turns every %.1f s; %.0f s per mode\n",
            period, total);
        std::printf("  %-14s %9s %9s %9s %9s %9s %8s\n", "mode", "fma ms",
            "store ms", "all ms", "re-learns", "by ratio", "calls");
        auto ph = make_phased(period);
        for (std::string const m :
            {"learn", "learn4", "learn-noratio", "learn-nodrift"})
        {
            strategy S(E, ph, m);
            ph.init();
            double const t0 = chalpx::clock_s();
            double win_t = 0, sum[2] = {0, 0};
            int win_n = 0, cnt[2] = {0, 0}, calls = 0;
            double share = 0;
            int last_phase = 0;
            while (chalpx::clock_s() - t0 < total)
            {
                // the phase this call runs in (new_call computes the same)
                int const phase = int((chalpx::clock_s() - t0) / period) % 2;
                auto const o = S.call(ph.body);
                ++calls;
                sum[phase] += o.s.wall_s;
                ++cnt[phase];
                win_t += o.s.wall_s;
                ++win_n;
                share += o.s.little_share();
                last_phase = phase;
                if (win_t >= 5e-3)
                {
                    if (dcsv)
                        std::fprintf(dcsv,
                            "phased,%s,%.4f,%d,%d,%.5f,%.4f,%s,%d,%d,%.4f\n",
                            m.c_str(), chalpx::clock_s() - t0, last_phase,
                            win_n, win_t * 1e3 / win_n, share / win_n,
                            scheme_of(S.last_plan()).c_str(),
                            S.learner()->relearns(),
                            S.learner()->relearns_by_ratio(),
                            S.learner()->ratio_now());
                    win_t = 0;
                    win_n = 0;
                    share = 0;
                }
            }
            std::printf("  %-14s %9.4f %9.4f %9.4f %9d %9d %8d\n", m.c_str(),
                cnt[0] ? sum[0] * 1e3 / cnt[0] : 0.0,
                cnt[1] ? sum[1] * 1e3 / cnt[1] : 0.0,
                (sum[0] + sum[1]) * 1e3 / std::max(1, calls),
                S.learner()->relearns(), S.learner()->relearns_by_ratio(),
                calls);
            std::fflush(stdout);
        }
        // no change at all: a long run of the 46 us jacobi loop
        std::printf(
            "\n== drift: jacobi (46 us per call, nothing changes) for %.0f s per mode\n",
            total / 2);
        std::printf(
            "  %-14s %9s %9s %8s\n", "mode", "ms/call", "re-learns", "calls");
        if (auto* J = find_loop(loops, "jacobi"))
        {
            J->init();
            for (std::string const m : {"learn", "learn4", "learn2"})
            {
                strategy S(E, *J, m);
                double const t0 = chalpx::clock_s();
                double tsum = 0, win_t = 0;
                int calls = 0, win_n = 0;
                while (chalpx::clock_s() - t0 < total / 2)
                {
                    auto const o = S.call(J->body);
                    tsum += o.s.wall_s;
                    win_t += o.s.wall_s;
                    ++win_n;
                    ++calls;
                    if (win_t >= 5e-3)
                    {
                        if (dcsv)
                            std::fprintf(dcsv,
                                "jacobi,%s,%.4f,0,%d,%.5f,%.4f,%s,%d,%d,%.4f\n",
                                m.c_str(), chalpx::clock_s() - t0, win_n,
                                win_t * 1e3 / win_n, o.s.little_share(),
                                scheme_of(S.last_plan()).c_str(),
                                S.learner()->relearns(),
                                S.learner()->relearns_by_ratio(),
                                S.learner()->ratio_now());
                        win_t = 0;
                        win_n = 0;
                    }
                }
                std::printf("  %-14s %9.4f %9d %8d\n", m.c_str(),
                    tsum * 1e3 / std::max(1, calls), S.learner()->relearns(),
                    calls);
                std::fflush(stdout);
            }
        }
        if (dcsv)
            std::fclose(dcsv);
        return hpx::local::finalize();
    }

    // ---- correctness first
    if (!no_check)
    {
        std::printf(
            "\n== check: every mode (+ shared and striped), 3 calls, items run exactly once, "
            "same result as serial\n");
        int bad = 0;
        for (auto& L : loops)
            if (selected(L))
                bad += check_loop(E, L, modes);
        std::printf("check: %s\n", bad ? "FAILED" : "PASS");
        if (bad)
            return hpx::local::finalize();
    }
    if (vm.count("check-only"))
        return hpx::local::finalize();

    // =========================================== sweep: share x scheme grid
    if (vm.count("sweep"))
    {
        double const step = vm["sweep-step"].as<double>();
        auto const schemes = split_list(vm["sweep-schemes"].as<std::string>());
        std::FILE* scsv = open_csv(out, "sweep-" + host + ptag + ".csv");
        if (scsv)
            std::fprintf(scsv,
                "loop,scheme,little_share_target,little_share,rep,ms_per_call,big_done_ms,"
                "little_done_ms,quiet\n");
        for (auto& L : loops)
        {
            if (!selected(L))
                continue;
            L.init();
            std::printf(
                "\n== sweep %s (%s): %u items; ms per call (best of %d) by LITTLE share and scheme\n",
                L.name.c_str(), chalpx::name(L.kind), L.n, reps);
            std::printf("  %6s", "share");
            for (auto const& s : schemes)
                std::printf(" %13s", s.c_str());
            std::printf("\n");
            int const steps = int(std::lround(1.0 / step));
            for (int i = 0; i <= steps; ++i)
            {
                double const f = std::min(1.0, i * step);
                std::printf("  %6.2f", f);
                for (auto const& sc : schemes)
                {
                    strategy S(E, L, "even");
                    chalpx::split_plan p;
                    // "shared:8" = shared with chunks of 8 items
                    std::string const base = sc.substr(0, sc.find(':'));
                    if (sc.find(':') != std::string::npos)
                        p.grain[0] = p.grain[1] = std::uint32_t(std::max(
                            1, std::atoi(sc.c_str() + sc.find(':') + 1)));
                    p.steal[0] = p.steal[1] = base != "block-nosteal";
                    p.lay = base == "shared" ? chalpx::layout::shared :
                        base == "striped"    ? chalpx::layout::striped :
                                               chalpx::layout::block;
                    std::size_t const nb = S.runner().count(
                                          chalpx::core_class::big),
                                      nl = S.runner().count(
                                          chalpx::core_class::little);
                    if (f <= 0)
                        p.set = chalpx::core_set::big;
                    else if (f >= 1)
                        p.set = chalpx::core_set::little;
                    else
                        p.set_class(chalpx::core_class::little,
                            f / (1 - f) * double(nb) / double(nl));
                    S.set_plan(p);
                    for (int w = 0; w != 3; ++w)
                        S.call(L.body);
                    std::vector<double> ms;
                    rep_out r;
                    for (int rep = 0; rep != reps; ++rep)
                    {
                        auto const v = chalpx::run_quietly(quiet, tries,
                            [&](int) { r = run_rep(S, L, rep_s, 10); });
                        ms.push_back(r.ms_per_call);
                        if (scsv)
                            std::fprintf(scsv,
                                "%s,%s,%.3f,%.4f,%d,%.5f,%.5f,%.5f,%d\n",
                                L.name.c_str(), sc.c_str(), f, r.share, rep,
                                r.ms_per_call, r.big_done, r.little_done,
                                int(v.quiet));
                    }
                    std::printf(" %13.4f", min_of(ms));
                }
                std::printf("\n");
                std::fflush(stdout);
            }
        }
        if (scsv)
            std::fclose(scsv);
        return hpx::local::finalize();
    }

    // ================================================ every loop x every mode
    std::FILE* csv = open_csv(out, "split-" + host + ptag + ".csv");
    std::FILE* lcsv = open_csv(out, "learn-" + host + ptag + ".csv");
    std::FILE* tcsv = open_csv(out, "probes-" + host + ptag + ".csv");
    if (csv)
        std::fprintf(csv,
            "loop,kind,pools,mode,rep,calls,ms_per_call,little_share,big_done_ms,"
            "little_done_ms,core_use,steals_local,steals_remote,scheme,learn_calls,relearns,quiet,plugin_kind,learn_ms\n");
    if (tcsv)
        std::fprintf(tcsv,
            "loop,mode,little_share,scheme,best_ms_per_call,stage,grain,writers_big,writers_little\n");
    if (lcsv)
        std::fprintf(lcsv,
            "loop,mode,call,set,little_share,scheme,wall_ms,big_done_ms,little_done_ms\n");

    std::printf(
        "\nms = milliseconds per call (best and median of %d repetitions of >= %.2f s).\n"
        "LITTLE = share of items given to LITTLE cores; big/LITTLE done = when each\n"
        "class finished (ms into the call); use = busy time of all cores / (cores x time).\n",
        reps, rep_s);
    for (auto& L : loops)
    {
        if (!selected(L))
            continue;
        L.init();
        std::printf(
            "\n== loop %s (plugin: %s%s; hand: %s): %u items, chunk %u, %s\n",
            L.name.c_str(), chalpx::name(L.plugin_kind()),
            L.uneven() ? ", uneven" : "", chalpx::name(L.kind), L.n, L.chunk,
            L.what.c_str());
        std::printf("  %-15s %8s %9s %7s %7s %8s %8s %5s %-13s %5s\n", "mode",
            "best ms", "median ms", "vs even", "LITTLE", "big done", "LIT done",
            "use", "scheme", "noisy");
        double even_ms = 0;
        for (auto const& m : modes)
        {
            strategy S(E, L, m);
            if (auto const why = S.unavailable(); !why.empty())
            {
                std::printf("  %-15s (skipped: %s)\n", m.c_str(), why.c_str());
                continue;
            }
            // warm-up; for learn modes this is where the learning happens:
            // until the learner exploits (at most 4000 calls), then `warm` more
            double learn_ms = 0;
            int learn_n = 0;
            for (int w = 0;; ++w)
            {
                bool const learning = S.learning() && w < 4000;
                if (!learning && w >= (S.learner() ? learn_n + warm : warm))
                    break;
                auto const o = S.call(L.body);
                if (learning)
                {
                    learn_ms += o.s.wall_s * 1e3;
                    learn_n = w + 1;
                }
                if (lcsv && S.learner())
                    std::fprintf(lcsv, "%s,%s,%d,%s,%.4f,%s,%.5f,%.5f,%.5f\n",
                        L.name.c_str(), m.c_str(), w,
                        chalpx::name(S.last_plan().set), o.s.little_share(),
                        scheme_of(S.last_plan()).c_str(), o.s.wall_s * 1e3,
                        o.s.done_s[0] * 1e3, o.s.done_s[1] * 1e3);
            }
            std::vector<double> ms;
            rep_out r, sum;
            int noisy = 0;
            for (int rep = 0; rep != reps; ++rep)
            {
                int used = 0;
                auto const v = chalpx::run_quietly(
                    quiet, tries, [&](int) { r = run_rep(S, L, rep_s, 10); },
                    &used);
                noisy += used - 1 + (v.quiet ? 0 : 1);
                ms.push_back(r.ms_per_call);
                sum.share += r.share / reps;
                sum.big_done += r.big_done / reps;
                sum.little_done += r.little_done / reps;
                sum.use += r.use / reps;
                sum.local += r.local / reps;
                sum.remote += r.remote / reps;
                if (csv)
                    std::fprintf(csv,
                        "%s,%s,%d,%s,%d,%d,%.5f,%.4f,%.5f,%.5f,%.4f,%.2f,%.2f,%s,%d,%d,%d,%s,%.3f\n",
                        L.name.c_str(), chalpx::name(L.kind), npools, m.c_str(),
                        rep, r.calls, r.ms_per_call, r.share, r.big_done,
                        r.little_done, r.use, r.local, r.remote,
                        S.chalpx() ? scheme_of(S.last_plan()).c_str() : "hpx",
                        S.learner() ? S.learner()->learning_calls() : 0,
                        S.learner() ? S.learner()->relearns() : 0, int(v.quiet),
                        chalpx::name(L.plugin_kind()), learn_ms);
            }
            double const best = min_of(ms);
            if (m == "even")
                even_ms = best;
            bool const hx = S.chalpx();
            std::printf("  %-15s %8.4f %9.4f", m.c_str(), best, median(ms));
            if (even_ms > 0)
                std::printf(" %6.2fx", even_ms / best);
            else
                std::printf(
                    " %7s", "-");    // no even run in this list of modes
            std::printf(" %7.3f", sum.share);
            if (hx)
                std::printf(" %8.4f %8.4f %4.0f%% %-13s", sum.big_done,
                    sum.little_done, 100 * sum.use,
                    scheme_of(S.last_plan()).c_str());
            else
                std::printf(" %8s %8s %5s %-13s", "-", "-", "-", "hpx");
            std::printf(" %5d\n", noisy);
            if (auto const* lr = S.learner())
            {
                std::printf(
                    "  %15s learned in %d calls, %.2f ms (= %.1f calls at the best time), "
                    "%d re-learns: %s\n",
                    "", lr->learning_calls(), learn_ms,
                    best > 0 ? learn_ms / best : 0.0, lr->relearns(),
                    lr->describe().c_str());
                if (tcsv)
                    for (auto const& t : lr->probes())
                        std::fprintf(tcsv, "%s,%s,%.4f,%s,%.6f,%d,%u,%d,%d\n",
                            L.name.c_str(), m.c_str(), t.f, chalpx::name(t.sch),
                            t.tpi * 1e3 * L.n, t.stage, std::max(1u, t.g),
                            int(t.a[0]), int(t.a[1]));
            }
            std::fflush(stdout);
        }
    }
    std::printf(
        "\nvs even > 1: faster than the even split. LITTLE share 0.000 = big only,\n"
        "1.000 = LITTLE only. No CHALPX mode ever runs an item on the other class.\n");
    if (csv)
        std::fclose(csv);
    if (lcsv)
        std::fclose(lcsv);
    if (tcsv)
        std::fclose(tcsv);
    return hpx::local::finalize();
}

int main(int argc, char* argv[])
{
    namespace po = hpx::program_options;
    po::options_description opts("chalpx_bench");
    chalpx::add_options(opts);
    opts.add_options()("loops", po::value<std::string>()->default_value(""),
        "loops to run (fma,chain,l2,triad,store,gather,jacobi,spmv,stencil,gemm,nbody,mandel), empty = all")(
        "modes",
        po::value<std::string>()->default_value(
            "even,capacity,table,big,little,table-hpx,learn4,learn-kind5,learn,learn-kind,learn-hand"),
        "strategies")("reps", po::value<int>()->default_value(5),
        "repetitions per mode")("rep-s",
        po::value<double>()->default_value(0.4),
        "seconds per repetition (at least)")("warm",
        po::value<int>()->default_value(5), "warm-up calls after learning")(
        "tries", po::value<int>()->default_value(5),
        "tries per repetition until it is quiet")("size",
        po::value<double>()->default_value(1.0),
        "scale the number of items of the loops")("steal-min-us",
        po::value<double>()->default_value(100),
        "learn: steal only if a class's share takes at least this long")(
        "sweep",
        "instead of the modes: ms per call for every LITTLE share x scheme")(
        "sweep-step", po::value<double>()->default_value(0.1),
        "share step of --sweep")("sweep-schemes",
        po::value<std::string>()->default_value(
            "block,block-nosteal,shared,striped,shared:8"),
        "schemes of --sweep (shared:8 = shared with chunks of 8 items)")(
        "drift", "instead of the modes: the drift experiment")("drift-s",
        po::value<double>()->default_value(6.0), "drift: seconds per mode")(
        "drift-period", po::value<double>()->default_value(1.0),
        "drift: seconds between changes")(
        "no-check", "skip the correctness check")(
        "check-only", "only the correctness check")(
        "sites", "only print the plugin's loop records")("trials",
        po::value<int>()->default_value(0),
        "instead of the modes: learn every loop this many times from scratch")(
        "trial-modes",
        po::value<std::string>()->default_value(
            "learn4,learn-kind5,learn,learn-kind"),
        "learners for --trials")("steps",
        po::value<std::string>()->implicit_value(""),
        "instead of the modes: the steps as graphs (all, or a list like fma+store,triad+store)")(
        "programs", po::value<std::string>()->implicit_value(""),
        "instead of the modes: the whole programs (all, or cg,mp,pb)")(
        "prog-modes",
        po::value<std::string>()->default_value(
            "hpx-seq20,hpx-graph20,seq,graph"),
        "modes for --steps / --programs (the first is the reference)")(
        "check-modes",
        po::value<std::string>()->default_value(
            "seq,graph-check,graph,hpx-seq20,hpx-graph20,hpx-graph20:bf"),
        "modes the correctness check of --steps / --programs runs")(
        "check-steps", po::value<int>()->default_value(6),
        "steps per mode in that check")("run-steps",
        po::value<int>()->default_value(300),
        "--programs: steps of the whole run from a fresh start (0 = none, -1 = the suite's NITER, 50 for a program without one)")(
        "runq", po::value<int>()->default_value(1),
        "chalpx: also watch each thread's run-queue wait (kernel schedstat) in windows (0 = off)")(
        "rq-window", po::value<double>()->default_value(0.05),
        "seconds per run-queue window")("pre-level",
        po::value<double>()->default_value(0.15),
        "a member's smoothed lost share above which it sits out")("pre-retry",
        po::value<int>()->default_value(256),
        "calls before a sat-out member is tried again (doubles up to 32x if it is out again soon)")(
        "hop-level", po::value<double>()->default_value(0.3),
        "the caller's smoothed time outside all members above which it moves")(
        "print-mix", "with --mix: print the cpus it takes and stop")(
        "spin-caller",
        "each mode gets a spinning process on the core its caller is on when the mode starts")(
        "suites", po::value<std::string>()->default_value(""),
        "npb, poly or npb,poly (add l7 to keep cg,mp,pb)")("npb-class",
        po::value<std::string>()->default_value("B"), "NAS class (S W A B C)")(
        "poly-size", po::value<std::string>()->default_value("LARGE"),
        "PolyBench dataset (MINI ... EXTRALARGE)")("verify",
        "with --programs: NITER steps per mode, then the suite's own check")(
        "learn-s", po::value<double>()->default_value(60.0),
        "--programs: seconds a learner may learn before timing")("plans",
        po::value<std::string>()->default_value(""),
        "--programs: plan file the whole run writes and the warm run reads (empty = no warm run)")(
        "mix", po::value<std::string>()->default_value(""),
        "B+L = CHALPX uses B big and L LITTLE cores (e.g. 5+5)")("overhead",
        "instead of the modes: what one loop call costs (launch, team, HPX)")(
        "exec-overhead",
        "instead of the modes: one loop call's cost with HPX's for_loop, fork_join_executor (static, "
        "dynamic), the CHALPX team, and CHALPX through R.loop and through its HPX executor (--pools=1)")(
        "exec-check",
        "instead of the modes: HPX algorithms through the CHALPX executor give the serial result")(
        "exec-modes",
        po::value<std::string>()->default_value(
            "chalpx,chalpx-nopre,sticky,quick,seq"),
        "--exec-check: modes to check")("exec-steps",
        po::value<int>()->default_value(40),
        "--exec-check: steps per mode")("overhead-reps",
        po::value<int>()->default_value(2000), "--overhead: calls per point")(
        "prog-size", po::value<double>()->default_value(1.0),
        "scale the programs' problem sizes")("chunks",
        "instead of the modes: one class alone, dealt chunks vs HPX dynamic_chunk_size")(
        "chunk-loops",
        po::value<std::string>()->default_value("store,triad,stencil"),
        "loops for --chunks")("chunk-sizes",
        po::value<std::string>()->default_value("1,2,4,8,16,32,64"),
        "chunk sizes for --chunks")("colo",
        "instead of the modes: run --programs=P (first of --prog-modes) for --colo-s seconds, "
        "with an LLM in the same process if --llm-model is given")("colo-s",
        po::value<double>()->default_value(60),
        "--colo: seconds of timed steps (at least as long as the LLM runs)")(
        "colo-out", po::value<std::string>()->default_value(""),
        "--colo: file for the step end times")("colo-ready",
        po::value<std::string>()->default_value(""),
        "--colo: file created once the program has learned")("llm-model",
        po::value<std::string>()->default_value(""),
        "--colo: GGUF model of the LLM in this process")("llm-trace",
        po::value<std::string>()->default_value(""),
        "--colo: Azure trace CSV for the arrivals")("llm-rate",
        po::value<double>()->default_value(0.5),
        "--colo: requests per second")("llm-dur",
        po::value<double>()->default_value(60), "--colo: seconds of arrivals")(
        "llm-max-ctx", po::value<int>()->default_value(256),
        "--colo: prompt cap")("llm-max-gen",
        po::value<int>()->default_value(64), "--colo: output cap")("llm-out",
        po::value<std::string>()->default_value(""),
        "--colo: request records (JSON lines)")("llm-tag",
        po::value<std::string>()->default_value(""),
        "--colo: tag of the request records")("llm-lease",
        po::value<std::string>()->default_value("auto"),
        "--colo: cores lent per request: big, little, all, auto, auto-slack, cpus:LIST")(
        "lease-memory", po::value<int>()->default_value(1),
        "--colo: one plan per lent core set (0: one plan, reset on change)")(
        "colo-hold", po::value<std::string>()->default_value(""),
        "--colo without an LLM: keep big or little cores lent the whole run")(
        "llm-slack", po::value<double>()->default_value(0.10),
        "--colo, lease auto-slack: ms/token allowed above the fastest set")(
        "llm-greedy", po::value<int>()->default_value(0),
        "--colo: first greedy-decode this many tokens of a fixed prompt")(
        "llm-greedy-out", po::value<std::string>()->default_value(""),
        "--colo: file for those token ids")("writers",
        "instead of the modes: the writer-count sweep (needs --pools=2 for the HPX lines)")(
        "writer-loops", po::value<std::string>()->default_value("store"),
        "loops for --writers (store, triad)")("out",
        po::value<std::string>()->default_value(""), "folder for CSV files");
    hpx::local::init_params p;
    p.desc_cmdline = opts;
    chalpx::install(p);
    int const rc = hpx::local::init(hpx_main, argc, argv, p);
    std::printf(
        "sit-out check: %ld calls with a sitting-out core in a class limited by active, %ld calls with no core left\n",
        chalpx::g_sitout_active_calls.load(),
        chalpx::g_sitout_empty_calls.load());
    return rc;
}
