//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Build one HPX thread pool per core class (or per class and cluster) from
// the class map in topology.hpp.
//
//   int main(int argc, char** argv) {
//       hpx::local::init_params p;
//       chalpx::add_options(desc);     // adds --pools=1|2|4
//       chalpx::install(p);            // pools + worker bookkeeping
//       return hpx::local::init(hpx_main, argc, argv, p);
//   }
//
// HPX steals only between workers of the same pool, so with one pool per
// class a task given to the big pool never runs on a LITTLE core and vice
// versa (in-class stealing).
//   --pools=2  "big" = all big cores, "little" = all LITTLE cores
//   --pools=4  "big-c0" "big-c1" "little-c0" "little-c1": no stealing
//              across clusters either
//   --pools=1  "all" = every core in one pool. CHALPX loops still place work
//              by core class (executor_on), but ordinary HPX tasks may then
//              be stolen across classes.
//
// HPX requires a pool named "default" or an explicit default pool. The first
// big pool is made the default, so hpx_main and every task without an
// executor start on big cores.
//
// HPX numbers PUs by hwloc's logical index and Linux by the OS index. They
// usually agree, but os_cpu_of_pu() asks hwloc, and pool_problems() checks
// after start-up that every worker runs on a CPU of its pool's class.

#pragma once

#include <chalpx/pmu.hpp>
#include <chalpx/topology.hpp>

#include <hpx/execution.hpp>
#include <hpx/future.hpp>
#include <hpx/modules/resource_partitioner.hpp>
#include <hpx/modules/topology.hpp>
#include <hpx/program_options.hpp>
#include <hpx/runtime.hpp>
#include <hpx/runtime_local/thread_hooks.hpp>
#include <hpx/runtime_local/thread_pool_helpers.hpp>

#include <hwloc.h>
#include <sched.h>
#if defined(__aarch64__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace chalpx {

    // ---------------------------------------------------------------- plan
    // A pool before HPX exists: its name, class, cluster (-1 = all clusters)
    // and the OS CPUs that belong in it.
    struct pool_plan
    {
        std::string name;
        core_class cls = core_class::big;
        int cluster = -1;
        std::vector<int> cpus;
        bool mixed = false;    // both classes in one pool (--pools=1 only)
    };

    // layout 2: one pool per class. layout 4: one pool per class and cluster.
    // layout 1: one pool for every core (a baseline, not CHALPX).
    inline std::vector<pool_plan> plan_pools(topology const& t, int layout)
    {
        std::vector<pool_plan> plans;
        if (layout == 1)
        {
            std::vector<int> all;
            for (std::size_t c = 0; c != t.cpu_class.size(); ++c)
                all.push_back(int(c));
            plans.push_back({"all", core_class::big, -1, all, true});
        }
        else if (layout == 4 && t.num_clusters() > 1)
        {
            for (auto const& g : t.groups())
                plans.push_back({std::string(name(g.cls)) + "-c" +
                        std::to_string(g.cluster),
                    g.cls, g.cluster, g.cpus});
        }
        else
        {
            for (core_class c : {core_class::big, core_class::little})
                if (t.count(c))
                    plans.push_back({name(c), c, -1, t.cpus_of(c)});
        }
        return plans;
    }

    // ------------------------------------------------------------ workers
    inline int sve_vector_bytes()
    {
#if defined(__aarch64__) && defined(PR_SVE_GET_VL)
        if (!(getauxval(AT_HWCAP) & HWCAP_SVE))
            return 0;
        int const vl = prctl(PR_SVE_GET_VL);
        return vl < 0 ? 0 : (vl & PR_SVE_VL_LEN_MASK);
#else
        return 0;
#endif
    }

    namespace detail {

        inline constexpr std::size_t max_workers = 256;

        struct worker_info
        {
            std::atomic<int> cpu{-1};
            std::atomic<int> plan{-1};     // index into plans()
            std::atomic<int> local{-1};    // worker number inside its pool
            std::atomic<int> allowed_cpus{0};
            std::atomic<int> sve_bytes{0};
        };

        inline worker_info* workers()
        {
            static worker_info w[max_workers];
            return w;
        }

        // per-worker hardware counters, opened on the worker's own thread
        inline counters* worker_counters()
        {
            static counters c[max_workers];
            return c;
        }

        inline std::vector<std::string>& counter_events()
        {
            static std::vector<std::string> e;
            return e;
        }

        inline std::vector<pool_plan>& plans()
        {
            static std::vector<pool_plan> p;
            return p;
        }

        inline hpx::threads::policies::callback_notifier::on_startstop_type&
        previous_on_start()
        {
            static hpx::threads::policies::callback_notifier::on_startstop_type
                f;
            return f;
        }

    }    // namespace detail

    inline std::vector<pool_plan> const& plans()
    {
        return detail::plans();
    }

    // OS CPU number of HPX PU number `pu` (hwloc logical index), or -1.
    inline int os_cpu_of_pu(hpx::threads::topology const& topo, std::size_t pu)
    {
        hpx::threads::mask_type m = hpx::threads::mask_type();
        hpx::threads::resize(m, topo.get_number_of_pus());
        hpx::threads::set(m, pu);
        hwloc_bitmap_t b = topo.mask_to_bitmap(m, HWLOC_OBJ_PU);
        int const cpu = b ? hwloc_bitmap_first(b) : -1;
        if (b)
            hwloc_bitmap_free(b);
        return cpu;
    }

    // ------------------------------------------------- the rp callback
    // Called by HPX before any worker starts. Creates one pool per plan
    // (only plans that got at least one PU, because HPX refuses empty pools)
    // and puts every PU HPX offers into the pool of its CPU.
    inline void make_pools(hpx::resource::partitioner& rp,
        hpx::program_options::variables_map const& vm)
    {
        int const layout = vm.count("pools") ? vm["pools"].as<int>() : 2;
        auto& plans = detail::plans();
        plans = plan_pools(machine(), layout);

        // which plan does each offered PU belong to? Keep POINTERS to HPX's
        // own pu objects: add_resource marks the pu it is given as used, and
        // HPX later puts every pu not marked into the default pool. A copy
        // would be marked instead, and that core would be added twice.
        std::vector<std::pair<hpx::resource::pu const*, int>> assign;
        std::vector<int> used(plans.size(), 0);
        for (hpx::resource::numa_domain const& d : rp.numa_domains())
            for (hpx::resource::core const& c : d.cores())
                for (hpx::resource::pu const& p : c.pus())
                {
                    int const cpu = os_cpu_of_pu(rp.get_topology(), p.id());
                    for (std::size_t k = 0; k != plans.size(); ++k)
                        if (std::find(plans[k].cpus.begin(),
                                plans[k].cpus.end(),
                                cpu) != plans[k].cpus.end())
                        {
                            assign.emplace_back(&p, int(k));
                            ++used[k];
                            break;
                        }
                }

        // drop plans with no PU (for example --hpx:threads=4), keep order
        std::vector<pool_plan> kept;
        std::vector<int> new_index(plans.size(), -1);
        for (std::size_t k = 0; k != plans.size(); ++k)
            if (used[k])
            {
                new_index[k] = int(kept.size());
                kept.push_back(plans[k]);
            }
        plans = kept;
        if (plans.empty())
            throw std::runtime_error(
                "chalpx::make_pools: no PU matched any core class");

        // the default pool must exist before other pools are created
        rp.set_default_pool_name(plans.front().name);
        for (auto const& pl : plans)
            rp.create_thread_pool(
                pl.name, hpx::resource::scheduling_policy::local_priority_fifo);
        for (auto const& [pu, k] : assign)
            rp.add_resource(
                *pu, plans[std::size_t(new_index[std::size_t(k)])].name);
    }

    // Runs on every OS thread HPX starts, already bound to its core.
    inline void on_worker_start(std::size_t local, std::size_t global,
        char const* pool, char const* postfix)
    {
        if (detail::previous_on_start())
            detail::previous_on_start()(local, global, pool, postfix);
        std::string_view const p(pool ? pool : "");
        int plan = -1;
        for (std::size_t k = 0; k != plans().size(); ++k)
            if (plans()[k].name == p)
                plan = int(k);
        // HPX also starts helper threads (io, timer) in no pool of ours
        if (plan < 0 || global >= detail::max_workers)
            return;
        int const cpu = sched_getcpu();
        cpu_set_t set;
        CPU_ZERO(&set);
        int allowed = 0;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            allowed = CPU_COUNT(&set);
        auto& w = detail::workers()[global];
        w.cpu = cpu;
        w.plan = plan;
        w.local = int(local);
        w.allowed_cpus = allowed;
        w.sve_bytes = sve_vector_bytes();
        if (!detail::counter_events().empty())
            detail::worker_counters()[global].open(
                detail::counter_events(), cpu);
    }

    // Adds --pools to a program's options.
    inline void add_options(hpx::program_options::options_description& desc)
    {
        desc.add_options()("pools",
            hpx::program_options::value<int>()->default_value(2),
            "2: one HPX pool per core class; 4: one per class and cluster; "
            "1: one pool for all cores (baseline only)");
    }

    // Call in main() before hpx::local::init. `events`: hardware counters to
    // open on every worker (see pmu.hpp), empty = none.
    inline void install(
        hpx::local::init_params& p, std::vector<std::string> events = {})
    {
        (void) machine();    // read sysfs now, not inside a worker
        detail::counter_events() = std::move(events);
        detail::previous_on_start() =
            hpx::register_thread_on_start_func(&on_worker_start);
        p.rp_callback = &make_pools;
    }

    // ---------------------------------------------------- questions
    inline std::size_t num_workers()
    {
        return hpx::get_num_worker_threads();
    }
    inline int worker_cpu(std::size_t w)
    {
        return w < detail::max_workers ? detail::workers()[w].cpu.load() : -1;
    }
    inline int worker_plan(std::size_t w)
    {
        return w < detail::max_workers ? detail::workers()[w].plan.load() : -1;
    }
    // the class of the CORE worker w sits on (so it is right in a mixed
    // --pools=1 pool too)
    inline core_class worker_class(std::size_t w)
    {
        int const cpu = worker_cpu(w);
        if (cpu >= 0)
            return machine().class_of_cpu(cpu);
        int const k = worker_plan(w);
        return k < 0 ? core_class::big : plans()[std::size_t(k)].cls;
    }
    inline int worker_cluster(std::size_t w)
    {
        return machine().cluster_of_cpu(worker_cpu(w));
    }
    inline core_class current_class()
    {
        return worker_class(hpx::get_worker_thread_num());
    }
    // counters of worker w: read them only from a task running on w
    inline counters& worker_counters(std::size_t w)
    {
        return detail::worker_counters()[w];
    }

    // HPX worker numbers (global) of a class, in cluster order
    inline std::vector<std::size_t> workers_of(core_class c)
    {
        std::vector<std::size_t> v;
        for (std::size_t w = 0; w != num_workers(); ++w)
            if (worker_plan(w) >= 0 && worker_class(w) == c)
                v.push_back(w);
        std::stable_sort(v.begin(), v.end(), [](std::size_t a, std::size_t b) {
            return worker_cluster(a) < worker_cluster(b);
        });
        return v;
    }

    // ---------------------------------------------------- placing work
    // An executor whose tasks stay on worker w: its own pool, "bound"
    // priority (never stolen), hint = w's number inside that pool.
    inline hpx::execution::parallel_executor executor_on(std::size_t w)
    {
        auto const& pl = plans()[std::size_t(worker_plan(w))];
        return hpx::execution::parallel_executor(
            &hpx::resource::get_thread_pool(pl.name),
            hpx::threads::thread_priority::bound,
            hpx::threads::thread_stacksize::default_,
            hpx::threads::thread_schedule_hint(
                std::int16_t(detail::workers()[w].local.load())));
    }

    // The same with a big stack (2026-12-02: llama.cpp's kernels keep large
    // buffers on the stack; HPX's default task stack is too small for them)
    inline hpx::execution::parallel_executor executor_on_big_stack(
        std::size_t w)
    {
        auto const& pl = plans()[std::size_t(worker_plan(w))];
        return hpx::execution::parallel_executor(
            &hpx::resource::get_thread_pool(pl.name),
            hpx::threads::thread_priority::bound,
            hpx::threads::thread_stacksize::huge,
            hpx::threads::thread_schedule_hint(
                std::int16_t(detail::workers()[w].local.load())));
    }

    // An executor that starts tasks on worker w, but as normal tasks: an
    // idle worker of the SAME pool may steal them (HPX's own stealing).
    inline hpx::execution::parallel_executor executor_near(std::size_t w)
    {
        auto const& pl = plans()[std::size_t(worker_plan(w))];
        return hpx::execution::parallel_executor(
            &hpx::resource::get_thread_pool(pl.name),
            hpx::threads::thread_priority::normal,
            hpx::threads::thread_stacksize::default_,
            hpx::threads::thread_schedule_hint(
                std::int16_t(detail::workers()[w].local.load())));
    }

    // An executor for a whole pool: normal tasks, HPX may steal them, but
    // only inside this pool.
    inline hpx::execution::parallel_executor executor_of_pool(
        std::string const& pool)
    {
        return hpx::execution::parallel_executor(
            &hpx::resource::get_thread_pool(pool));
    }

    // Run f(i) on workers[i] for every i, all at once, and wait.
    template <typename F>
    void run_on_each(std::vector<std::size_t> const& workers, F&& f)
    {
        std::vector<hpx::future<void>> fs;
        fs.reserve(workers.size());
        for (std::size_t i = 0; i != workers.size(); ++i)
            fs.push_back(
                hpx::async(executor_on(workers[i]), [&f, i] { f(i); }));
        hpx::wait_all(fs);
        for (auto& x : fs)
            x.get();    // rethrow
    }

    // ---------------------------------------------------- checks
    inline std::vector<std::string> pool_problems()
    {
        std::vector<std::string> p;
        int sve_first = -1;
        bool sve_differs = false;
        for (std::size_t w = 0; w != num_workers(); ++w)
        {
            auto const& i = detail::workers()[w];
            std::string const W = "worker " + std::to_string(w);
            if (i.plan < 0 || i.cpu < 0)
            {
                p.push_back(W +
                    ": not in a CHALPX pool (on_worker_start did not see it)");
                continue;
            }
            auto const& pl = plans()[std::size_t(i.plan.load())];
            if (i.allowed_cpus != 1)
                p.push_back(W + " may run on " +
                    std::to_string(i.allowed_cpus.load()) +
                    " cpus, so its class can change (keep --hpx:bind=balanced)");
            if (!pl.mixed && machine().class_of_cpu(i.cpu) != pl.cls)
                p.push_back(W + " in pool " + pl.name + " sits on cpu " +
                    std::to_string(i.cpu.load()) + ", a " +
                    name(machine().class_of_cpu(i.cpu)) + " core");
            if (pl.cluster >= 0 &&
                machine().cluster_of_cpu(i.cpu) != pl.cluster)
                p.push_back(W + " in pool " + pl.name + " sits in cluster " +
                    std::to_string(machine().cluster_of_cpu(i.cpu)));
            if (sve_first < 0)
                sve_first = i.sve_bytes;
            else if (i.sve_bytes != sve_first)
                sve_differs = true;
        }
        if (sve_differs)
            p.push_back("SVE vector length differs between workers");
        return p;
    }

    inline void print_pools(std::FILE* out = stdout)
    {
        print_classes(machine(), out);
        std::fprintf(out, "HPX pools (%zu):\n", plans().size());
        for (std::size_t k = 0; k != plans().size(); ++k)
        {
            std::vector<int> cpus;
            for (std::size_t w = 0; w != num_workers(); ++w)
                if (worker_plan(w) == int(k))
                    cpus.push_back(worker_cpu(w));
            std::sort(cpus.begin(), cpus.end());
            std::fprintf(out, "  %-10s %-6s %2zu workers on cpus %s%s\n",
                plans()[k].name.c_str(),
                plans()[k].mixed ? "mixed" : name(plans()[k].cls), cpus.size(),
                cpu_list_string(cpus).c_str(),
                k == 0 ? "   (default pool: hpx_main runs here)" : "");
        }
        if (!detail::counter_events().empty() && num_workers())
        {
            auto const& c = worker_counters(0);
            std::fprintf(out, "counters on worker 0: %s%s%s\n",
                c.ok() ? c.pmu().c_str() : c.error().c_str(),
                c.skipped().empty() ? "" : ", not available: ",
                c.skipped().c_str());
        }
    }

}    // namespace chalpx
