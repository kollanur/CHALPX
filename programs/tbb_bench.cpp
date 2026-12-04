//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// the TBB baselines (work stealing). The same loops, steps and
// programs as chalpx_bench and omp_bench (workloads.hpp and suites/: the same item
// functions, the same data), every loop call run as
//     tbb::parallel_for(tbb::blocked_range<uint32_t>(0, n, grain),
//                       [&](auto r) { body(r.begin(), r.end()); }, partitioner);
// one loop after the other, on all 20 cores. oneTBB's scheduler is a
// work-stealing scheduler ACROSS all cores (any idle worker steals from any
// other, big or LITTLE): the classic answer to "just use work stealing".
//   tbb-auto       auto_partitioner (the default): splits a few times more
//                  than there are threads, then on demand when stolen
//   tbb-simple     simple_partitioner, grain 1: one task per item, stolen
//                  freely (the finest work stealing)
//   tbb-simple:k   the same with grain k
//   tbb-static     static_partitioner: equal blocks, one per thread, no
//                  stealing (like omp static)
//   tbb-affinity   affinity_partitioner kept per loop call site: replays the
//                  previous call's mapping of ranges to threads (cache
//                  affinity), stealing what is left
// oneTBB's own answer to big and LITTLE cores (oneTBB 2021+: tbb::info::
// core_types() and task_arena::constraints::set_core_type, through TBBBind
// and hwloc's CPU kinds):
//   tbb-big        one arena on the most performant core type only (what
//                  oneTBB's documentation suggests for work that must be fast);
//                  simple_partitioner inside it
//   tbb-types      one arena per core type; every loop is split between them
//                  in proportion to their core counts, and each arena runs its
//                  part with simple_partitioner (stealing only inside a core
//                  type, as CHALPX), with no learning
// When TBB sees only one core type (no TBBBind, or hwloc without CPU kinds),
// the same arenas are made by hand: plain arenas whose threads an observer
// pins to CHALPX's own big and LITTLE CPU lists. The first line of output says
// which ("core types: tbb" or "core types: pinned by hand").
// Threads: --threads=20 (tbb::global_control). --pin (default on) pins TBB's
// worker k to the k-th CPU of the process's mask (a task_scheduler_observer),
// as OMP_PROC_BIND does for OpenMP; --pin=0 leaves placement to Linux.
//   ./tbb_bench --what=programs --suites=npb,poly --out=DIR

#include "common.hpp"
#include "workloads.hpp"

#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>
#include <tbb/task_arena.h>
#include <tbb/task_scheduler_observer.h>
#include <tbb/version.h>
#include <tbb/info.h>
#include <tbb/task_group.h>
#include <chalpx/topology.hpp>

#include <map>
#include <memory>
#include <mutex>
#include <sched.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
#include <chalpx/spinner.hpp>

#include <unistd.h>

namespace {

    using namespace work;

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

    // the mode of the calls that follow (set_schedule's TBB counterpart)
    struct tbb_mode
    {
        enum kind_t
        {
            automatic,
            simple,
            stat,
            affinity,
            big,
            types
        } kind = automatic;
        std::uint32_t grain = 1;
    };
    tbb_mode g_mode;

    // tbb-auto, tbb-simple, tbb-simple:4, tbb-static, tbb-affinity
    bool set_schedule(std::string const& mode)
    {
        std::string kind = mode;
        int chunk = 0;
        if (auto c = mode.find(':'); c != std::string::npos)
        {
            kind = mode.substr(0, c);
            chunk = std::atoi(mode.c_str() + c + 1);
        }
        g_mode.grain = std::uint32_t(chunk > 0 ? chunk : 1);
        if (kind == "tbb-auto")
            g_mode.kind = tbb_mode::automatic;
        else if (kind == "tbb-simple")
            g_mode.kind = tbb_mode::simple;
        else if (kind == "tbb-static")
            g_mode.kind = tbb_mode::stat;
        else if (kind == "tbb-affinity")
            g_mode.kind = tbb_mode::affinity;
        else if (kind == "tbb-big")
            g_mode.kind = tbb_mode::big;
        else if (kind == "tbb-types")
            g_mode.kind = tbb_mode::types;
        else
            return false;
        return true;
    }

    // one affinity_partitioner per loop call site (name and size), kept for
    // the whole run, as a TBB programmer keeps one per loop
    tbb::affinity_partitioner& affinity_of(std::string const& key)
    {
        static std::map<std::string, std::unique_ptr<tbb::affinity_partitioner>>
            m;
        auto& p = m[key];
        if (!p)
            p = std::make_unique<tbb::affinity_partitioner>();
        return *p;
    }

    // ---- core-type arenas (tbb-big, tbb-types)

    class arena_pinner final : public tbb::task_scheduler_observer
    {
    public:
        arena_pinner(tbb::task_arena& a, std::vector<int> cpus)
          : tbb::task_scheduler_observer(a)
          , cpus_(std::move(cpus))
        {
            observe(true);
        }
        ~arena_pinner() override
        {
            observe(false);
        }
        void on_scheduler_entry(bool) override
        {
            int const k = tbb::this_task_arena::current_thread_index();
            if (k < 0 || cpus_.empty())
                return;
            cpu_set_t m;
            CPU_ZERO(&m);
            CPU_SET(cpus_[std::size_t(k) % cpus_.size()], &m);
            sched_setaffinity(0, sizeof m, &m);
        }

    private:
        std::vector<int> cpus_;
    };

    struct type_arenas
    {
        std::unique_ptr<tbb::task_arena> big,
            little;    // big: the caller joins it (one slot kept for it)
        std::unique_ptr<tbb::task_arena>
            big_bg;    // tbb-types: big arena without the caller's slot
        std::unique_ptr<arena_pinner> pb, pl, pbg;
        int nb = 0, nl = 0;
        std::string how;
    };

    type_arenas& arenas(int threads)
    {
        static std::unique_ptr<type_arenas> A;
        if (A)
            return *A;
        A = std::make_unique<type_arenas>();
        auto types = tbb::info::core_types();
        auto const& T = chalpx::machine();
        std::vector<int> bc = T.cpus_of(chalpx::core_class::big),
                         lc = T.cpus_of(chalpx::core_class::little);
        if (types.size() >= 2)
        {
            // core_types() is sorted from the least to the most performant
            auto const tb = types.back(), tl = types.front();
            A->nb = tbb::info::default_concurrency(
                tbb::task_arena::constraints{}.set_core_type(tb));
            A->nl = tbb::info::default_concurrency(
                tbb::task_arena::constraints{}.set_core_type(tl));
            A->big = std::make_unique<tbb::task_arena>(
                tbb::task_arena::constraints{}
                    .set_core_type(tb)
                    .set_max_concurrency(A->nb),
                1);
            A->big_bg = std::make_unique<tbb::task_arena>(
                tbb::task_arena::constraints{}
                    .set_core_type(tb)
                    .set_max_concurrency(A->nb),
                0);
            A->little = std::make_unique<tbb::task_arena>(
                tbb::task_arena::constraints{}
                    .set_core_type(tl)
                    .set_max_concurrency(A->nl),
                1);
            A->how = "tbb (" + std::to_string(types.size()) +
                " core types: " + std::to_string(A->nb) + " big, " +
                std::to_string(A->nl) + " LITTLE)";
        }
        else
        {
            if (bc.empty() ||
                lc.empty())    // a symmetric machine: "big" = every core
            {
                bc = bc.empty() ? lc : bc;
                lc.clear();
            }
            A->nb = int(bc.size());
            A->nl = int(lc.size());
            A->big = std::make_unique<tbb::task_arena>(A->nb, 1);
            A->big_bg = std::make_unique<tbb::task_arena>(A->nb, 0);
            A->pb = std::make_unique<arena_pinner>(*A->big, bc);
            A->pbg = std::make_unique<arena_pinner>(*A->big_bg, bc);
            if (A->nl)
            {
                A->little = std::make_unique<tbb::task_arena>(A->nl, 1);
                A->pl = std::make_unique<arena_pinner>(*A->little, lc);
            }
            A->how = "pinned by hand (TBB sees " +
                std::to_string(types.size()) +
                " core type(s)): " + std::to_string(A->nb) + " big, " +
                std::to_string(A->nl) + " LITTLE";
        }
        (void) threads;
        return *A;
    }

    void tbb_run(std::string const& key, std::uint32_t n, body_fn const& body)
    {
        if (g_mode.kind == tbb_mode::big || g_mode.kind == tbb_mode::types)
        {
            type_arenas& A = arenas(0);
            auto part = [&body](std::uint32_t b, std::uint32_t e) {
                tbb::parallel_for(
                    tbb::blocked_range<std::uint32_t>(b, e, g_mode.grain),
                    [&](tbb::blocked_range<std::uint32_t> const& x) {
                        body(x.begin(), x.end());
                    },
                    tbb::simple_partitioner());
            };
            if (g_mode.kind == tbb_mode::big || !A.little || A.nl == 0)
            {
                A.big->execute([&] { part(0, n); });
                return;
            }
            // split by core counts: big cores take [0, nb_items), LITTLE the rest
            std::uint32_t const nbi = std::uint32_t(
                std::llround(double(n) * double(A.nb) / double(A.nb + A.nl)));
            tbb::task_group g;
            A.big_bg->execute([&] { g.run([&] { part(0, nbi); }); });
            A.little->execute([&] { part(nbi, n); });
            A.big_bg->execute([&] { g.wait(); });
            return;
        }
        tbb::blocked_range<std::uint32_t> const r(0, n, g_mode.grain);
        auto f = [&](tbb::blocked_range<std::uint32_t> const& x) {
            body(x.begin(), x.end());
        };
        switch (g_mode.kind)
        {
        case tbb_mode::simple:
            tbb::parallel_for(r, f, tbb::simple_partitioner());
            break;
        case tbb_mode::stat:
            tbb::parallel_for(r, f, tbb::static_partitioner());
            break;
        case tbb_mode::affinity:
            tbb::parallel_for(r, f, affinity_of(key));
            break;
        default:
            tbb::parallel_for(r, f, tbb::auto_partitioner());
            break;
        }
    }

    void omp_loop(std::uint32_t n, body_fn const& body)
    {
        tbb_run("loop:" + std::to_string(n), n, body);
    }

    // a step_runner that runs every loop at once, with TBB (or serially)
    class omp_runner final : public chalpx::step_runner
    {
    public:
        explicit omp_runner(bool serial)
          : serial_(serial)
        {
        }
        // CHALPX_LOOP_TIMES=1 prints the mean time per call
        // of every loop this runner ran (after the mode's row)
        ~omp_runner() override
        {
            if (serial_ || !std::getenv("CHALPX_LOOP_TIMES"))
                return;
            for (auto const& [name, t] : times_)
                std::printf("    looptime %s calls %ld mean_us %.2f\n",
                    name.c_str(), t.first,
                    t.first ? t.second / double(t.first) * 1e6 : 0.0);
        }
        void end() override {}

    protected:
        void run_loop(char const* name, std::uint32_t n, chalpx::item_body body,
            chalpx::arg_span const*, int) override
        {
            if (serial_)
            {
                body(0, n);
                return;
            }
            double const t0 = now_s();
            tbb_run(std::string(name) + ":" + std::to_string(n), n, body);
            auto& t = times_[name ? name : "?"];
            ++t.first;
            t.second += now_s() - t0;
        }

    private:
        bool serial_;
        std::map<std::string, std::pair<long, double>> times_;
    };

    // --pin: worker k -> the k-th CPU of the process's affinity mask
    class pinner final : public tbb::task_scheduler_observer
    {
    public:
        pinner()
        {
            cpu_set_t m;
            CPU_ZERO(&m);
            if (sched_getaffinity(0, sizeof m, &m) == 0)
                for (int c = 0; c != CPU_SETSIZE; ++c)
                    if (CPU_ISSET(c, &m))
                        cpus_.push_back(c);
            observe(true);
        }
        ~pinner() override
        {
            observe(false);
        }
        void on_scheduler_entry(bool) override
        {
            if (cpus_.empty() || g_mode.kind == tbb_mode::big ||
                g_mode.kind == tbb_mode::types)
                return;
            int const k = tbb::this_task_arena::current_thread_index();
            if (k < 0)
                return;
            cpu_set_t m;
            CPU_ZERO(&m);
            CPU_SET(cpus_[std::size_t(k) % cpus_.size()], &m);
            sched_setaffinity(0, sizeof m, &m);
        }
        std::size_t cpus() const
        {
            return cpus_.size();
        }

    private:
        std::vector<int> cpus_;
    };

    std::FILE* open_csv(
        std::string const& dir, std::string const& name, char const* header)
    {
        if (dir.empty())
            return nullptr;
        std::FILE* f = std::fopen((dir + "/" + name).c_str(), "w");
        if (f)
            std::fprintf(f, "%s\n", header);
        return f;
    }

    struct opts
    {
        std::vector<std::string> what{"loops", "steps", "programs"};
        std::vector<std::string> modes{
            "tbb-auto", "tbb-simple", "tbb-static", "tbb-affinity"};
        std::vector<std::string> loops;
        int reps = 5;
        double rep_s = 0.4;
        int run_steps = 300;
        int check_steps = 6;
        double size = 1.0, prog_size = 1.0;
        std::string out;
        std::string suites, npb_class = "B", poly_size = "LARGE";
        std::vector<std::string> programs;    // empty = all
        bool verify = false;
        bool spin_caller = false;    // busy neighbour on the main thread's core
        int threads = 20;
        bool pin = true;
    };

    opts parse(int argc, char** argv)
    {
        opts o;
        for (int i = 1; i < argc; ++i)
        {
            std::string a = argv[i];
            auto val = [&](char const* k) -> char const* {
                std::size_t const n = std::strlen(k);
                return a.compare(0, n, k) == 0 ? a.c_str() + n : nullptr;
            };
            if (auto v = val("--what="))
                o.what = split_list(v);
            else if (auto v = val("--modes="))
                o.modes = split_list(v);
            else if (auto v = val("--loops="))
                o.loops = split_list(v);
            else if (auto v = val("--reps="))
                o.reps = std::atoi(v);
            else if (auto v = val("--rep-s="))
                o.rep_s = std::atof(v);
            else if (auto v = val("--run-steps="))
                o.run_steps = std::atoi(v);
            else if (auto v = val("--size="))
                o.size = std::atof(v);
            else if (auto v = val("--prog-size="))
                o.prog_size = std::atof(v);
            else if (auto v = val("--out="))
                o.out = v;
            else if (auto v = val("--check-steps="))
                o.check_steps = std::atoi(v);
            else if (auto v = val("--suites="))
                o.suites = v;
            else if (auto v = val("--npb-class="))
                o.npb_class = v;
            else if (auto v = val("--poly-size="))
                o.poly_size = v;
            else if (auto v = val("--programs="))
                o.programs = split_list(v);
            else if (a == "--spin-caller")
                o.spin_caller = true;
            else if (a == "--verify")
                o.verify = true;
            else if (auto v = val("--threads="))
                o.threads = std::atoi(v);
            else if (a == "--pin")
                o.pin = true;
            else if (auto v = val("--pin="))
                o.pin = std::atoi(v) != 0;
            else
            {
                std::printf(
                    "tbb_bench: unknown argument %s\n"
                    "  --what=loops,steps,programs --modes=tbb-auto,tbb-simple[:k],tbb-static,tbb-affinity --threads=20 --pin=1\n"
                    "  --loops=... --reps=5 --rep-s=0.4 --run-steps=300 --size=1 --prog-size=1 --out=DIR\n"
                    "  --suites=npb,poly[,l7] --npb-class=B --poly-size=LARGE --programs=a,b --verify\n"
                    "           --run-steps=-1 = one official run (the suite's NITER; 50 without one)\n",
                    a.c_str());
                std::exit(2);
            }
        }
        return o;
    }

    bool want(std::vector<std::string> const& v, std::string const& x)
    {
        return std::find(v.begin(), v.end(), x) != v.end();
    }

}    // namespace

int main(int argc, char** argv)
{
    opts const o = parse(argc, argv);
    std::string const host = hostname();
    tbb::global_control const gc(tbb::global_control::max_allowed_parallelism,
        std::size_t(std::max(1, o.threads)));
    std::unique_ptr<pinner> pin;
    if (o.pin)
        pin = std::make_unique<pinner>();
    std::printf(
        "tbb_bench: oneTBB %d.%d (interface %d), %d threads (arena %d), pinned %s\n",
        TBB_VERSION_MAJOR, TBB_VERSION_MINOR, TBB_INTERFACE_VERSION, o.threads,
        tbb::this_task_arena::max_concurrency(),
        pin ? ("to " + std::to_string(pin->cpus()) + " CPUs").c_str() : "no");
    for (auto const& m : o.modes)
        if (m.rfind("tbb-big", 0) == 0 || m.rfind("tbb-types", 0) == 0)
        {
            std::printf(
                "tbb_bench: core types: %s\n", arenas(o.threads).how.c_str());
            break;
        }
    int bad = 0;

    kdata D;
    auto loops = make_loops(o.size, D);

    // ------------------------------------------------------------ loops
    if (want(o.what, "loops"))
    {
        std::FILE* csv = open_csv(o.out, "tbb-loops-" + host + ".csv",
            "loop,mode,rep,calls,ms_per_call,check");
        std::printf(
            "\n== single loops, TBB on all threads (best and median of %d repetitions)\n",
            o.reps);
        std::printf("  %-9s %-15s %9s %9s %s\n", "loop", "mode", "best ms",
            "median", "check");
        for (auto& L : loops)
        {
            if (!o.loops.empty() && !want(o.loops, L.name))
                continue;
            // reference: one serial call after init
            L.init();
            L.new_call();
            L.body(0, L.n);
            double const ref = L.checksum();
            for (auto const& m : o.modes)
            {
                if (!set_schedule(m))
                {
                    std::printf("  unknown mode %s\n", m.c_str());
                    continue;
                }
                L.init();
                L.new_call();
                omp_loop(L.n, L.body);
                double const got = L.checksum();
                bool const ok = got == ref;
                bad += !ok;
                std::vector<double> ms;
                for (int r = 0; r != o.reps; ++r)
                {
                    for (int w = 0; w != 3; ++w)
                    {
                        L.new_call();
                        omp_loop(L.n, L.body);
                    }
                    int calls = 0;
                    double const t0 = now_s();
                    while (calls < 5 || now_s() - t0 < o.rep_s)
                    {
                        L.new_call();
                        omp_loop(L.n, L.body);
                        ++calls;
                    }
                    double const t = (now_s() - t0) * 1e3 / calls;
                    ms.push_back(t);
                    if (csv)
                        std::fprintf(csv, "%s,%s,%d,%d,%.5f,%d\n",
                            L.name.c_str(), m.c_str(), r, calls, t, int(ok));
                }
                std::printf("  %-9s %-15s %9.4f %9.4f %s\n", L.name.c_str(),
                    m.c_str(), min_of(ms), median(ms), ok ? "ok" : "WRONG");
                std::fflush(stdout);
            }
        }
        if (csv)
            std::fclose(csv);
    }

    // ------------------------------------------------- steps and programs
    for (char const* kind : {"steps", "programs"})
    {
        if (!want(o.what, kind))
            continue;
        bool const is_steps = std::strcmp(kind, "steps") == 0;
        struct item
        {
            std::string name;
            std::function<void()> init;
            std::function<void(chalpx::step_runner&)> step;
            std::function<double()> sum;
            int niter = 0;
        };
        std::vector<item> items;
        std::vector<step_def> steps;
        app_data A;
        std::vector<program_def> progs;
        if (is_steps)
        {
            steps = make_steps(D, loops);
            for (auto const& s : steps)
                items.push_back(
                    {s.name, [&loops, &s] { init_step(loops, s); }, s.run,
                        [&loops, &s] { return checksum_step(loops, s); }, 0});
        }
        else
        {
            progs = make_programs(A, o.prog_size);
            if (!o.suites.empty())
            {
                if (o.suites.find("l7") == std::string::npos)
                    progs.clear();
                add_suites(progs, o.suites,
                    o.npb_class.empty() ? 'B' :
                                          char(std::toupper(o.npb_class[0])),
                    o.poly_size);
            }
            for (auto const& p : progs)
                if (o.programs.empty() || want(o.programs, p.name))
                    items.push_back(
                        {p.name, p.init, p.step, p.checksum, p.niter});
            // --verify = NITER steps from init() per mode, then the
            // suite's own check (no timing)
            if (o.verify)
            {
                std::FILE* vcsv = open_csv(o.out, "tbb-verify-" + host + ".csv",
                    "what,mode,niter,run_s,ok,detail");
                std::printf(
                    "\n== verify: NITER steps from init() per mode, then the suite's own check\n");
                for (auto const& p : progs)
                {
                    if ((!o.programs.empty() && !want(o.programs, p.name)) ||
                        !p.verify || p.niter <= 0)
                        continue;
                    for (auto const& m : o.modes)
                    {
                        if (!set_schedule(m))
                            continue;
                        omp_runner R(false);
                        p.init();
                        double const t0 = now_s();
                        for (int k = 0; k != p.niter; ++k)
                            p.step(R);
                        double const run_s = now_s() - t0;
                        bool ok = false;
                        std::string const detail = p.verify(ok);
                        bad += !ok;
                        std::printf("  %-12s %-15s %4d steps %9.3f s  %s  %s\n",
                            p.name.c_str(), m.c_str(), p.niter, run_s,
                            ok ? "VERIFIED" : "FAILED  ", detail.c_str());
                        std::fflush(stdout);
                        if (vcsv)
                            std::fprintf(vcsv, "%s,%s,%d,%.4f,%d,\"%s\"\n",
                                p.name.c_str(), m.c_str(), p.niter, run_s,
                                int(ok), detail.c_str());
                    }
                }
                if (vcsv)
                    std::fclose(vcsv);
                continue;
            }
        }
        std::FILE* csv =
            open_csv(o.out, std::string("tbb-") + kind + "-" + host + ".csv",
                "what,mode,rep,steps,ms_per_step,run_s,check");
        std::printf(
            "\n== %s, every loop by TBB on all threads, one after the other\n",
            kind);
        std::printf("  %-16s %-15s %9s %9s %10s %s\n", "what", "mode",
            "best ms", "median", "run s", "check");
        for (auto& it : items)
        {
            it.init();
            {
                omp_runner ser(true);
                for (int k = 0; k != o.check_steps; ++k)
                    it.step(ser);
            }
            double const ref = it.sum();
            for (auto const& m : o.modes)
            {
                if (!set_schedule(m))
                    continue;
                omp_runner R(false);
                // a neighbour on the core the main thread is on now
                chalpx::caller_spinner spin;
                if (o.spin_caller)
                {
                    it.step(
                        R);    // OpenMP binds the master at its first region
                    spin.start();
                    std::printf(
                        "  %-16s %-15s (neighbour on the caller's cpu %d)\n",
                        it.name.c_str(), m.c_str(), spin.cpu);
                }
                it.init();
                for (int k = 0; k != o.check_steps; ++k)
                    it.step(R);
                bool const ok = o.check_steps == 0 ||
                    it.sum() == ref;    // 0 check steps: no check
                bad += !ok;
                // the whole run from a fresh start (nothing to learn: the
                // same as steady state, kept for the table)
                double run_s = 0;
                int const rsteps = o.run_steps >= 0 ?
                    o.run_steps :
                    (it.niter > 0 ? it.niter : 50);
                if (!is_steps && rsteps > 0)
                {
                    it.init();
                    double const t0 = now_s();
                    for (int k = 0; k != rsteps; ++k)
                        it.step(R);
                    run_s = now_s() - t0;
                }
                it.init();
                std::vector<double> ms;
                for (int r = 0; r != o.reps; ++r)
                {
                    for (int w = 0; w != 3; ++w)
                        it.step(R);
                    int n = 0;
                    double const t0 = now_s();
                    while (n < 5 || now_s() - t0 < o.rep_s)
                    {
                        it.step(R);
                        ++n;
                    }
                    double const t = (now_s() - t0) * 1e3 / n;
                    ms.push_back(t);
                    if (csv)
                        std::fprintf(csv, "%s,%s,%d,%d,%.5f,%.4f,%d\n",
                            it.name.c_str(), m.c_str(), r, n, t, run_s,
                            int(ok));
                }
                std::printf("  %-16s %-15s %9.4f %9.4f %10.3f %s\n",
                    it.name.c_str(), m.c_str(), min_of(ms), median(ms), run_s,
                    o.check_steps == 0 ? "-" :
                        ok             ? "ok" :
                                         "WRONG");
                spin.stop();
                std::fflush(stdout);
            }
        }
        if (csv)
            std::fclose(csv);
    }
    std::printf(
        "\ntbb_bench: %s (%d wrong results)\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
