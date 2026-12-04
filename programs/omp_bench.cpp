//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// the OpenMP baselines. The same loops, steps and programs as
// chalpx_bench (workloads.hpp: the same item functions, the same data), run the
// way an OpenMP programmer would run them: every loop call is
//     #pragma omp parallel for schedule(runtime)
//     for (i = 0; i < n; ++i) body(i, i + 1);
// one loop after the other, on all 20 cores, with libomp's static, dynamic
// and guided schedules (omp-static, omp-dynamic[:k], omp-guided). No HPX in
// this program. The OpenMP baseline on the same machine, with the same machine code.
//   OMP_NUM_THREADS=20 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active \
//     ./omp_bench --what=loops,steps,programs --out=DIR
// OMP_WAIT_POLICY=active keeps libomp's threads spinning between loops
// (libomp's hot team), the fair match for CHALPX's hot team. scripts/arm-main.sh
// sets all four variables.

#include <time.h>
#include "common.hpp"
#include "workloads.hpp"

#include <omp.h>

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
#include <fstream>
#include <map>

#include <sched.h>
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

    // ---- AID, the asymmetry-aware loop schedules of Saez
    // et al. (IEEE TPDS / Euro-Par: "AID: asymmetric iteration distribution"
    // for OpenMP on big.LITTLE), the standard asymmetry-aware OpenMP loop
    // scheduler to compare against. Per loop, the first 2 calls run dynamically and
    // measure the speedup factor SF = per-thread rate of big / of LITTLE;
    // after that
    //   omp-aid-static  every thread one contiguous block, big threads SF
    //                   times the items of a LITTLE thread
    //   omp-aid-hybrid  the same for 80% of the items, the last 20% dealt
    //                   dynamically (one item at a time)
    // (AID samples at the start of every loop instance; keeping SF per loop
    // name is kinder to AID: no sampling cost after the first 2 calls.)
    int g_aid = 0;    // 0 off, 1 static, 2 hybrid
    struct aid_state
    {
        int calls = 0;
        double items[2] = {0, 0}, busy[2] = {0, 0};
        double sf = 1;
    };
    std::map<std::string, aid_state> g_aid_state;
    std::vector<int> g_tcls;    // thread -> 0 big, 1 LITTLE

    long max_khz(int cpu)
    {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
            "/cpufreq/cpuinfo_max_freq");
        long v = 0;
        f >> v;
        return v;
    }
    void aid_classes()
    {
        if (!g_tcls.empty())
            return;
        int const T = omp_get_max_threads();
        g_tcls.assign(std::size_t(T), 0);
        long hi = 0;
        for (int c = 0; c != 1024; ++c)
        {
            long const f = max_khz(c);
            if (f <= 0 && c > 0)
                break;
            hi = std::max(hi, f);
        }
#pragma omp parallel
        {
            int const t = omp_get_thread_num();
            long const f = max_khz(sched_getcpu());
            g_tcls[std::size_t(t)] = (f > 0 && f < hi) ? 1 : 0;
        }
    }
    void aid_loop(
        char const* name, std::uint32_t n, chalpx::item_body const& body)
    {
        aid_classes();
        aid_state& a = g_aid_state[name ? name : "?"];
        int const T = omp_get_max_threads();
        if (a.calls < 2)
        {
            // sampling: dynamic, one item at a time, per-thread rate
            std::vector<double> it(std::size_t(T), 0), bu(std::size_t(T), 0);
            std::atomic<std::uint32_t> next{0};
#pragma omp parallel
            {
                int const t = omp_get_thread_num();
                double const t0 = now_s();
                std::uint32_t cnt = 0;
                for (std::uint32_t i;
                     (i = next.fetch_add(1, std::memory_order_relaxed)) < n;
                     ++cnt)
                    body(i, i + 1);
                it[std::size_t(t)] = cnt;
                bu[std::size_t(t)] = now_s() - t0;
            }
            for (int t = 0; t != T; ++t)
            {
                a.items[g_tcls[std::size_t(t)]] += it[std::size_t(t)];
                a.busy[g_tcls[std::size_t(t)]] += bu[std::size_t(t)];
            }
            if (++a.calls == 2 && a.busy[0] > 0 && a.busy[1] > 0 &&
                a.items[1] > 0)
                a.sf = std::clamp(
                    (a.items[0] / a.busy[0]) / (a.items[1] / a.busy[1]), 0.25,
                    8.0);
            return;
        }
        double const part = g_aid == 2 ? 0.8 : 1.0;
        std::uint32_t const ns = std::uint32_t(double(n) * part);
        std::vector<std::uint32_t> first(std::size_t(T) + 1, 0);
        double W = 0;
        for (int t = 0; t != T; ++t)
            W += g_tcls[std::size_t(t)] ? 1.0 : a.sf;
        double acc = 0;
        for (int t = 0; t != T; ++t)
        {
            acc += g_tcls[std::size_t(t)] ? 1.0 : a.sf;
            first[std::size_t(t) + 1] =
                t + 1 == T ? ns : std::uint32_t(double(ns) * acc / W + 0.5);
        }
        std::atomic<std::uint32_t> next{ns};
#pragma omp parallel
        {
            int const t = omp_get_thread_num();
            std::uint32_t const b = first[std::size_t(t)],
                                e = first[std::size_t(t) + 1];
            if (b < e)
                body(b, e);
            for (std::uint32_t i;
                 (i = next.fetch_add(1, std::memory_order_relaxed)) < n;)
                body(i, i + 1);
        }
    }

    // omp-static, omp-dynamic, omp-dynamic:8, omp-guided
    bool set_schedule(std::string const& mode)
    {
        g_aid = 0;
        g_aid_state.clear();
        if (mode == "omp-aid-static" || mode == "omp-aid-hybrid")
        {
            g_aid = mode == "omp-aid-static" ? 1 : 2;
            return true;
        }
        std::string kind = mode;
        int chunk = 0;
        if (auto c = mode.find(':'); c != std::string::npos)
        {
            kind = mode.substr(0, c);
            chunk = std::atoi(mode.c_str() + c + 1);
        }
        if (kind == "omp-static")
            omp_set_schedule(omp_sched_static, chunk);
        else if (kind == "omp-dynamic")
            omp_set_schedule(omp_sched_dynamic, chunk > 0 ? chunk : 1);
        else if (kind == "omp-guided")
            omp_set_schedule(omp_sched_guided, chunk > 0 ? chunk : 1);
        else
            return false;
        return true;
    }

    void omp_loop(std::uint32_t n, body_fn const& body)
    {
        std::int64_t const N = n;
#pragma omp parallel for schedule(runtime)
        for (std::int64_t i = 0; i < N; ++i)
            body(std::uint32_t(i), std::uint32_t(i + 1));
    }

    // a step_runner that runs every loop at once, with OpenMP (or serially)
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
            if (g_aid)
                aid_loop(name, n, body);
            else
            {
                std::int64_t const N = n;
#pragma omp parallel for schedule(runtime)
                for (std::int64_t i = 0; i < N; ++i)
                    body(std::uint32_t(i), std::uint32_t(i + 1));
            }
            auto& t = times_[name ? name : "?"];
            ++t.first;
            t.second += now_s() - t0;
        }

    private:
        bool serial_;
        std::map<std::string, std::pair<long, double>> times_;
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
            "omp-static", "omp-dynamic", "omp-guided"};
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
        bool spin_caller = false;    // busy neighbour on the master's core
        // co-run: run the first of --programs with the first of
        // --modes for colo_s seconds after 50 warm-up steps, step end times
        // (CLOCK_REALTIME) to colo_out, colo_ready created when warm
        double colo_s = 0;
        std::string colo_out, colo_ready;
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
            else if (auto v = val("--colo-s="))
                o.colo_s = std::atof(v);
            else if (auto v = val("--colo-out="))
                o.colo_out = v;
            else if (auto v = val("--colo-ready="))
                o.colo_ready = v;
            else if (a == "--spin-caller")
                o.spin_caller = true;
            else if (a == "--verify")
                o.verify = true;
            else
            {
                std::printf(
                    "omp_bench: unknown argument %s\n"
                    "  --what=loops,steps,programs --modes=omp-static,omp-dynamic[:k],omp-guided\n"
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
    if (o.colo_s > 0)
    {
        app_data A;
        std::vector<program_def> progs = make_programs(A, o.prog_size);
        if (!o.suites.empty())
            add_suites(progs, o.suites,
                o.npb_class.empty() ? 'B' : char(std::toupper(o.npb_class[0])),
                o.poly_size);
        program_def const* P = nullptr;
        for (auto const& p : progs)
            if (!o.programs.empty() && p.name == o.programs.front())
                P = &p;
        std::string const m =
            o.modes.empty() ? std::string("omp-static") : o.modes.front();
        if (!P || !set_schedule(m))
        {
            std::printf(
                "omp_bench --colo-s: need --programs=P and a valid --modes\n");
            return 2;
        }
        auto real = [] {
            timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
        };
        omp_runner R(false);
        P->init();
        for (int k = 0; k != 50; ++k)
            P->step(R);
        if (!o.colo_ready.empty())
            if (std::FILE* f = std::fopen(o.colo_ready.c_str(), "w"))
                std::fclose(f);
        std::vector<double> t_end;
        t_end.reserve(1 << 20);
        double const t0 = real();
        while (real() - t0 < o.colo_s)
        {
            P->step(R);
            t_end.push_back(real());
        }
        double const t1 = real();
        std::printf("  co-run %s %s: %zu steps in %.1f s = %.2f steps/s\n",
            P->name.c_str(), m.c_str(), t_end.size(), t1 - t0,
            double(t_end.size()) / (t1 - t0));
        if (!o.colo_out.empty())
            if (std::FILE* f = std::fopen(o.colo_out.c_str(), "w"))
            {
                std::fprintf(
                    f, "# %s %s start %.6f\n", P->name.c_str(), m.c_str(), t0);
                for (double t : t_end)
                    std::fprintf(f, "%.6f\n", t);
                std::fclose(f);
            }
        return 0;
    }
    std::string const host = hostname();
    std::printf(
        "omp_bench: OpenMP %d, %d threads, OMP_PLACES=%s OMP_PROC_BIND=%s OMP_WAIT_POLICY=%s\n",
        _OPENMP, omp_get_max_threads(),
        std::getenv("OMP_PLACES") ? std::getenv("OMP_PLACES") : "(unset)",
        std::getenv("OMP_PROC_BIND") ? std::getenv("OMP_PROC_BIND") : "(unset)",
        std::getenv("OMP_WAIT_POLICY") ? std::getenv("OMP_WAIT_POLICY") :
                                         "(unset)");
    int bad = 0;

    kdata D;
    auto loops = make_loops(o.size, D);

    // ------------------------------------------------------------ loops
    if (want(o.what, "loops"))
    {
        std::FILE* csv = open_csv(o.out, "omp-loops-" + host + ".csv",
            "loop,mode,rep,calls,ms_per_call,check");
        std::printf(
            "\n== single loops, OpenMP on all threads (best and median of %d repetitions)\n",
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
                std::FILE* vcsv = open_csv(o.out, "omp-verify-" + host + ".csv",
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
            open_csv(o.out, std::string("omp-") + kind + "-" + host + ".csv",
                "what,mode,rep,steps,ms_per_step,run_s,check");
        std::printf(
            "\n== %s, every loop by OpenMP on all threads, one after the other\n",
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
        "\nomp_bench: %s (%d wrong results)\n", bad ? "FAIL" : "PASS", bad);
    return bad ? 1 : 0;
}
