//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Execute a loop across big and LITTLE workers using a supplied plan.
// The plan controls work weights, active workers, layout, chunk sizes,
// implementation versions and stealing.
//
// The runner assigns item ranges, invokes the supplied launcher and body,
// and returns timing and work-distribution statistics.
//
// A persistent learner uses measurements from repeated calls to estimate
// worker rates, test candidate plans and reuse the selected configuration.
// Sustained performance changes can trigger relearning.
//
// This file does not create worker threads or identify loops automatically.

#pragma once

#include <chalpx/kinds.hpp>
#include <chalpx/steal.hpp>
#include <chalpx/topology.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <sys/syscall.h>
#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace chalpx {

    // ---------------------------------------------------------- loop kinds
    // Loop categories and core_bound() are defined in kinds.hpp.
    struct kind_profile
    {
        double little_per_big =
            0;    // per-core speed of LITTLE / big; 0 = unknown
        double c1_per_c0 = 1.0;    // per-core speed of cluster 1 / cluster 0
        bool little_only =
            false;    // Retained profile hint; not used by the learner in this file.
    };

    // Empirical starting profiles; these values are not calibrated here.
    inline kind_profile kind_base_profile(loop_kind k)
    {
        switch (k)
        {
        case loop_kind::compute:
            return {0.36, 1.0, false};
        case loop_kind::latency:
            return {0.72, 1.0, false};
        case loop_kind::cache:
            return {0.50, 1.0, false};
        case loop_kind::stream:
            return {0.93, 1.6, false};
        case loop_kind::store:
            return {1.0, 1.6, true};
        case loop_kind::gather:
            return {1.03, 1.0, false};
        default:
            return {};
        }
    }

    // -------------------------------------------------------------- members
    inline constexpr int max_clusters = 4;

    inline int ci(core_class c)
    {
        return c == core_class::big ? 0 : 1;
    }

    struct member
    {
        std::size_t worker = 0;    // HPX worker number (global)
        core_class cls = core_class::big;
        int cluster = 0;
        int cpu = -1;
    };

    // Which classes take part in a call.
    enum class core_set : std::uint8_t
    {
        both,
        big,
        little
    };

    inline char const* name(core_set s)
    {
        return s == core_set::both ? "both" :
            s == core_set::big     ? "big" :
                                     "LITTLE";
    }

    inline bool uses(core_set s, core_class c)
    {
        return s == core_set::both ||
            (s == core_set::big) == (c == core_class::big);
    }

    // ---------------------------------------------------------------- layout
    enum class layout : std::uint8_t
    {
        block,     // own contiguous range per core, steal inside the class
        shared,    // one counter per class over its assigned range
        striped    // one counter per class, shares interleaved in stripes
    };

    inline char const* name(layout l)
    {
        return l == layout::block ? "block" :
            l == layout::shared   ? "shared" :
                                    "striped";
    }

    // ----------------------------------------------------------------- plan
    struct split_plan
    {
        core_set set = core_set::both;
        // Relative per-worker weights indexed by [class][cluster].
        // Only ratios matter; item allocations are proportional to these weights.
        double w[2][max_clusters] = {{1, 1, 1, 1}, {1, 1, 1, 1}};
        bool steal[2] = {
            true, true};    // block layout: enable stealing within each class
        layout lay = layout::block;
        std::uint32_t stripe =
            0;    // striped: items per stripe (0 = 2 x members)
        std::uint32_t grain[2] = {
            0, 0};    // items per take, per class (0 = the caller's chunk)
        std::uint8_t active[2] = {
            0, 0};    // active-worker limit per class; zero means no limit
        // Experimental block-layout mode: allow iteration stealing across classes.
        // The normal path keeps each class's assigned work within that class.
        bool across = false;
        // Minimum unclaimed victim items before a one-chunk tail steal.
        std::uint32_t late = 0;
        std::vector<double> wk;
        // Members requested to sit out, in runner order; empty means no exclusions.
        // The caller supplies this mask; the runner does not detect interference.
        std::vector<char> out;
        // the code version each class runs (loops with versions)
        std::uint8_t ver[2] = {0, 0};

        void set_class(core_class c, double v)
        {
            for (double& x : w[ci(c)])
                x = v;
        }
    };

    // Limit each class to active[c] eligible members when active[c] > 0.
    // Select in alternating-cluster order after excluding sit-out members.
    // The counters record overlap with sit-outs and empty-selection fallbacks.
    inline std::atomic<long> g_sitout_active_calls{0};
    inline std::atomic<long> g_sitout_empty_calls{0};

    inline std::vector<char> active_mask(
        std::vector<member> const& ms, split_plan const& p)
    {
        std::vector<char> out(ms.size(), 0);
        if (p.out.size() == ms.size())
            for (std::size_t k = 0; k != ms.size(); ++k)
                out[k] = p.out[k] ? 1 : 0;
        std::vector<char> on(ms.size(), 1);
        for (std::size_t k = 0; k != ms.size(); ++k)
            if (out[k])
                on[k] = 0;
        for (int c = 0; c != 2; ++c)
        {
            if (p.active[c] == 0)
                continue;
            for (std::size_t k = 0; k != ms.size(); ++k)
                if (out[k] && ci(ms[k].cls) == c)
                {
                    g_sitout_active_calls.fetch_add(
                        1, std::memory_order_relaxed);
                    break;
                }
            struct entry
            {
                int nth, cluster;
                std::size_t k;
            };
            std::vector<entry> v;
            int seen[max_clusters] = {};
            // Apply the active limit only to members not marked to sit out.
            // This avoids assigning work to a member that will not be launched.
            for (std::size_t k = 0; k != ms.size(); ++k)
                if (ci(ms[k].cls) == c && !out[k])
                {
                    int const cl =
                        std::clamp(ms[k].cluster, 0, max_clusters - 1);
                    v.push_back({seen[cl]++, cl, k});
                }
            std::stable_sort(
                v.begin(), v.end(), [](entry const& a, entry const& b) {
                    return a.nth != b.nth ? a.nth < b.nth :
                                            a.cluster < b.cluster;
                });
            for (std::size_t i = 0; i != v.size(); ++i)
                on[v[i].k] = i < p.active[c];
        }
        // For a nonempty member list, keep at least one participant.
        // If necessary, relax exclusions so work still has an executing member.
        auto any = [&] {
            for (char x : on)
                if (x)
                    return true;
            return false;
        };
        if (!any())
        {
            g_sitout_empty_calls.fetch_add(1, std::memory_order_relaxed);
            for (std::size_t k = 0; k != ms.size(); ++k)
                on[k] = !out[k];
        }
        if (!any())
            for (std::size_t k = 0; k != ms.size(); ++k)
                on[k] = 1;
        return on;
    }

    // Member k receives [first[k], first[k+1]). Normally, excluded classes
    // and inactive members receive empty ranges. If all usable weights vanish,
    // fall back to equal weights among active members, relaxing class selection.
    inline std::vector<std::uint32_t> make_first(
        std::vector<member> const& ms, split_plan const& p, std::uint32_t n)
    {
        std::vector<double> w(ms.size(), 0.0);
        std::vector<char> const on = active_mask(ms, p);
        double sum = 0;
        for (std::size_t k = 0; k != ms.size(); ++k)
        {
            if (!uses(p.set, ms[k].cls) || !on[k])
                continue;
            int const cl = std::clamp(ms[k].cluster, 0, max_clusters - 1);
            w[k] = std::max(0.0, p.w[ci(ms[k].cls)][cl]);
            if (p.wk.size() == ms.size())
                w[k] *= std::max(0.0, p.wk[k]);
            sum += w[k];
        }
        if (sum <=
            0)    // nothing usable: the same for every member that takes part
        {
            // Assign fallback work only to active members; inactive members
            // are not launched and cannot process an assigned range.
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                w[k] = on[k] ? 1.0 : 0.0;
                sum += w[k];
            }
            // With nonempty ms, active_mask() supplies at least one participant.
        }
        std::vector<std::uint32_t> first(ms.size() + 1, 0);
        double acc = 0;
        for (std::size_t k = 0; k != ms.size(); ++k)
        {
            acc += w[k];
            std::uint32_t const f = k + 1 == ms.size() ?
                n :
                std::uint32_t(std::llround(double(n) * acc / sum));
            first[k + 1] = std::clamp(f, first[k], n);
        }
        return first;
    }

    // ----------------------------------------------------------- stripes
    // Interleave class shares in stripes of S items. Full stripes assign
    // sb items to big and S-sb to LITTLE; the tail uses a separately rounded rb.
    // Each class numbers its assigned items virtually; real() maps those
    // indices to contiguous runs in the original iteration space.
    // Example: S=8, sb=3 gives BBBLLLLL BBBLLLLL ...
    struct stripe_map
    {
        std::uint32_t n = 0, S = 1, sb = 0, full = 0, rem = 0, rb = 0;

        stripe_map() = default;
        // big_items determines the target fraction; stripe rounding may alter it.
        stripe_map(std::uint32_t n_, std::uint32_t S_, std::uint32_t big_items)
          : n(n_)
          , S(std::max<std::uint32_t>(1, S_))
        {
            full = n / S;
            rem = n % S;
            double const fb = n ? double(big_items) / double(n) : 0.0;
            sb = std::uint32_t(
                std::clamp<long long>(std::llround(fb * S), 0, S));
            rb = std::uint32_t(
                std::clamp<long long>(std::llround(fb * rem), 0, rem));
        }

        // items per full stripe of class c (0 = big, 1 = LITTLE)
        std::uint32_t per(int c) const
        {
            return c == 0 ? sb : S - sb;
        }
        std::uint32_t count(int c) const
        {
            return full * per(c) + (c == 0 ? rb : rem - rb);
        }

        // f(b, e) for every run of real items in class c's virtual [vb, ve)
        template <typename F>
        void real(int c, std::uint32_t vb, std::uint32_t ve, F&& f) const
        {
            std::uint32_t const p = per(c);
            std::uint32_t const base = c == 0 ? 0 : sb;
            std::uint32_t const in_full = full * p;
            while (vb < ve)
            {
                if (vb < in_full)
                {
                    std::uint32_t const s = vb / p, o = vb % p;
                    std::uint32_t const e = std::min(ve, (s + 1) * p);
                    std::uint32_t const r = s * S + base + o;
                    f(r, r + (e - vb));
                    vb = e;
                }
                else
                {
                    std::uint32_t const r =
                        full * S + (c == 0 ? 0 : rb) + (vb - in_full);
                    f(r, r + (ve - vb));
                    vb = ve;
                }
            }
        }
    };

    // ------------------------------------------------------------ dealer
    // Dynamic chunk allocation from one atomic counter per class.
    // Workers have no initial private ranges; each claims the next chunk.
    // Shared and striped layouts use this allocator with different index maps.
    class dealer
    {
    public:
        void reset(std::uint32_t n)
        {
            next_.store(0, std::memory_order_relaxed);
            end_ = n;
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        template <typename Body>
        void work(std::uint32_t chunk, Body&& body)
        {
            for (;;)
            {
                std::uint32_t const b =
                    next_.fetch_add(chunk, std::memory_order_relaxed);
                if (b >= end_)
                    return;
                body(b, std::min(b + chunk, end_));
            }
        }

    private:
        alignas(64) std::atomic<std::uint32_t> next_{0};
        alignas(64) std::uint32_t end_ = 0;
    };

    // ------------------------------------------------------------ one call
    struct call_stats
    {
        double wall_s = 0;    // whole call, as the caller saw it
        double done_s[2] = {
            0, 0};    // last member of each class done (0 = unused)
        std::uint32_t class_items[2] = {0, 0};    // items each class was GIVEN
        std::vector<std::uint32_t>
            items;    // per member: items it RAN (own + stolen)
        std::vector<double> busy_s;    // per-member elapsed processing interval, including claim/steal work
        // Estimate of delayed start plus elapsed processing time not accounted
        // for by the member's OS-thread CPU clock; not a direct preemption count.
        std::vector<double> lost_s;
        // First member start and last member end, relative to call start.
        // The remaining wall time includes launch and completion overhead;
        // large gaps alone do not identify their cause.
        double first_start_s = 0, last_end_s = 0;
        // OS thread IDs for members that ran; zero for unused members.
        // These can be used to query Linux scheduler wait statistics.
        std::vector<long> tid;
        steal_stats steals[2];
        bool stole[2] = {false, false};
        layout lay = layout::block;

        double little_share() const
        {
            double const t = double(class_items[0]) + double(class_items[1]);
            return t > 0 ? double(class_items[1]) / t : 0;
        }
        // Sum of member processing intervals / (member count * wall time).
        // This includes claiming/stealing overhead, not just useful body execution.
        double use() const
        {
            double b = 0;
            for (double x : busy_s)
                b += x;
            return wall_s > 0 && !busy_s.empty() ?
                b / (double(busy_s.size()) * wall_s) :
                0;
        }
    };

    // CPU time consumed by the calling OS thread, excluding time descheduled.
    inline double thread_cpu_s()
    {
        timespec ts;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
        return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
    }

    // Cache the OS thread ID. runq_wait_s() reads cumulative runnable
    // waiting time from the second schedstat field and converts ns to seconds.
    // Read twice and subtract to measure a particular interval; -1 means unavailable.
    inline long os_tid()
    {
        static thread_local long t = long(::syscall(SYS_gettid));
        return t;
    }
    inline double runq_wait_s(long tid)
    {
        char path[64];
        std::snprintf(path, sizeof path, "/proc/self/task/%ld/schedstat", tid);
        std::FILE* f = std::fopen(path, "r");
        if (!f)
            return -1;
        unsigned long long run = 0, wait = 0;
        int const n = std::fscanf(f, "%llu %llu", &run, &wait);
        std::fclose(f);
        return n == 2 ? 1e-9 * double(wait) : -1;
    }

    inline double clock_s()
    {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    struct steal_policy
    {
        victim_mode mode = victim_mode::cluster_first;    // prefer victims in the same cluster
        bool half = true;    // steal a portion into the thief's own range
        bool count_per_take =
            false;    // true: report completion after each chunk; false: batch reports
    };

    class split_runner
    {
    public:
        // Order members big first, then LITTLE, with cluster order within each class.
        explicit split_runner(std::vector<member> ms, steal_policy sp = {})
          : ms_(std::move(ms))
          , slots_(new slot[ms_.size() ? ms_.size() : 1])
        {
            std::stable_sort(
                ms_.begin(), ms_.end(), [](member const& a, member const& b) {
                    return ci(a.cls) != ci(b.cls) ? ci(a.cls) < ci(b.cls) :
                                                    a.cluster < b.cluster;
                });
            for (int c = 0; c != 2; ++c)
            {
                lo_[c] = hi_[c] = 0;
                std::vector<int> cl;
                bool started = false;
                for (std::size_t k = 0; k != ms_.size(); ++k)
                    if (ci(ms_[k].cls) == c)
                    {
                        if (!started)
                            lo_[c] = k;
                        started = true;
                        hi_[c] = k + 1;
                        cl.push_back(ms_[k].cluster);
                    }
                if (!cl.empty())
                {
                    stealing_[c] =
                        std::make_unique<class_loop>(cl, sp.mode, sp.half);
                    stealing_[c]->set_count_per_take(sp.count_per_take);
                    fixed_[c] = std::make_unique<class_loop>(
                        cl, victim_mode::none, false);
                    deal_[c] = std::make_unique<dealer>();
                }
            }
            // Prepare the optional cross-class stealing domain. Encode class
            // and cluster together so its own group is searched first.
            std::vector<int> all;
            for (auto const& m : ms_)
                all.push_back(ci(m.cls) * max_clusters +
                    std::clamp(m.cluster, 0, max_clusters - 1));
            if (!all.empty())
                across_ = std::make_unique<class_loop>(
                    all, victim_mode::cluster_first, false);
        }

        std::vector<member> const& members() const
        {
            return ms_;
        }
        std::size_t count(core_class c) const
        {
            return hi_[ci(c)] - lo_[ci(c)];
        }

        // Execute body(b,e) over [0,n) according to p.
        // launch(ids,f) must invoke f(k) for every k in ids on ms_[k].worker,
        // permit concurrent progress, and return after all invocations complete.
        template <typename Launch, typename Body>
        call_stats run(split_plan const& p, std::uint32_t n,
            std::uint32_t chunk, Launch&& launch, Body&& body)
        {
            call_stats s;
            s.lay = p.lay;
            std::vector<std::uint32_t> const first = make_first(ms_, p, n);
            std::vector<char> const on = active_mask(ms_, p);
            // items per take, per class
            std::uint32_t const g[2] = {p.grain[0] ? p.grain[0] : chunk,
                p.grain[1] ? p.grain[1] : chunk};
            std::uint32_t const nb = first[hi_[0]];    // big items come first
            // Striped execution interleaves class shares; with only one class
            // it reduces to the shared layout.
            std::uint32_t const S = p.stripe ?
                p.stripe :
                std::uint32_t(std::max<std::size_t>(2, 2 * ms_.size()));
            stripe_map const sm(n, S, nb);
            bool const striped = p.lay == layout::striped && nb > 0 && nb < n;
            class_loop* loop[2] = {nullptr, nullptr};
            std::uint32_t base[2] = {0, nb};
            std::vector<std::size_t> ids;
            for (int c = 0; c != 2; ++c)
            {
                if (hi_[c] == lo_[c])
                    continue;
                std::uint32_t const given =
                    striped ? sm.count(c) : first[hi_[c]] - first[lo_[c]];
                s.class_items[c] = given;
                if (given == 0)
                    continue;    // class not used this call
                if (p.lay == layout::block)
                {
                    s.stole[c] = p.steal[c];
                    loop[c] = p.steal[c] ? stealing_[c].get() : fixed_[c].get();
                    loop[c]->set_min_left(p.late);
                    loop[c]->reset(std::vector<std::uint32_t>(
                        first.begin() + std::ptrdiff_t(lo_[c]),
                        first.begin() + std::ptrdiff_t(hi_[c]) + 1));
                }
                else
                {
                    s.stole[c] =
                        true;    // dealt: every core takes what is next
                    deal_[c]->reset(given);
                }
                for (std::size_t k = lo_[c]; k != hi_[c]; ++k)
                    if (on[k])    // members that sit out are not started
                        ids.push_back(k);
            }
            // Explicit experimental override: steal iteration ranges across classes.
            bool const across = p.across && p.lay == layout::block && across_;
            if (across)
            {
                ids.clear();
                for (std::size_t k = 0; k != ms_.size(); ++k)
                    if (on[k])
                        ids.push_back(k);
                across_->reset(first);
                s.stole[0] = s.stole[1] = true;
            }
            for (std::size_t k = 0; k != ms_.size(); ++k)
                slots_[k] = slot{};
            double const t0 = clock_s();
            launch(ids, [&](std::size_t k) {
                int const c = ci(ms_[k].cls);
                std::uint32_t done = 0;
                // Measure the whole member processing interval rather than each chunk.
                // This includes body execution, chunk claiming, stealing searches and waiting.
                auto counted = [&](std::uint32_t b, std::uint32_t e) {
                    body(b, e);
                    done += e - b;
                };
                this_class = c;
                this_version = p.ver[c];
                double const t_in = clock_s();
                double const cpu_in = thread_cpu_s();
                if (across)
                    across_->work(int(k), g[c], counted);
                else if (loop[c])
                    loop[c]->work(int(k - lo_[c]), g[c], counted);
                else if (striped)
                    deal_[c]->work(g[c], [&](std::uint32_t b, std::uint32_t e) {
                        sm.real(c, b, e, counted);
                    });
                else
                    deal_[c]->work(g[c], [&](std::uint32_t b, std::uint32_t e) {
                        counted(base[c] + b, base[c] + e);
                    });
                this_version = 0;
                double const cpu_out = thread_cpu_s();
                double const t_out = clock_s();
                slots_[k].start = t_in - t0;
                slots_[k].cpu = cpu_out - cpu_in;
                slots_[k].ran = true;
                slots_[k].tid = os_tid();
                slots_[k].busy = done ? t_out - t_in : 0;
                slots_[k].items = done;
                slots_[k].end = t_out - t0;
            });
            s.wall_s = clock_s() - t0;
            s.items.resize(ms_.size());
            s.busy_s.resize(ms_.size());
            s.lost_s.assign(ms_.size(), 0.0);
            s.tid.assign(ms_.size(), 0);
            for (std::size_t k = 0; k != ms_.size(); ++k)
                if (slots_[k].ran)
                    s.tid[k] = slots_[k].tid;
            double first_start = 1e30;
            for (std::size_t k = 0; k != ms_.size(); ++k)
                if (slots_[k].ran)
                    first_start = std::min(first_start, slots_[k].start);
            s.first_start_s = first_start < 1e29 ? first_start : 0;
            for (std::size_t k = 0; k != ms_.size(); ++k)
                if (slots_[k].ran)
                    s.last_end_s = std::max(s.last_end_s, slots_[k].end);
            for (std::size_t k = 0; k != ms_.size(); ++k)
                if (slots_[k].ran)
                    s.lost_s[k] = std::max(0.0, slots_[k].start - first_start) +
                        std::max(0.0,
                            (slots_[k].end - slots_[k].start) - slots_[k].cpu);
            for (std::size_t k = 0; k != ms_.size(); ++k)
            {
                s.items[k] = slots_[k].items;
                s.busy_s[k] = slots_[k].busy;
                int const c = ci(ms_[k].cls);
                s.done_s[c] = std::max(s.done_s[c], slots_[k].end);
            }
            for (int c = 0; c != 2; ++c)
                if (loop[c])
                    s.steals[c] = loop[c]->total();
            return s;
        }

    private:
        struct alignas(64) slot
        {
            double busy = 0;
            double end = 0;
            double start = 0, cpu = 0;
            long tid = 0;
            bool ran = false;
            std::uint32_t items = 0;
        };
        std::vector<member> ms_;
        std::size_t lo_[2] = {0, 0}, hi_[2] = {0, 0};
        std::unique_ptr<class_loop> stealing_[2], fixed_[2];
        std::unique_ptr<dealer> deal_[2];
        std::unique_ptr<class_loop> across_;    // plans with `across`
        std::unique_ptr<slot[]> slots_;
    };

    // ------------------------------------------------------------ learning
    // A "scheme" is how both classes run their shares:
    enum class scheme : std::uint8_t
    {
        block_rule,    // block, steal if the share is long enough
        block_nosteal,    // block layout without stealing
        shared,           // dealt from one counter per class
        striped           // dealt, shares interleaved in stripes
    };

    inline char const* name(scheme s)
    {
        switch (s)
        {
        case scheme::block_rule:
            return "block";
        case scheme::block_nosteal:
            return "block-nosteal";
        case scheme::shared:
            return "shared";
        default:
            return "striped";
        }
    }

    struct learn_options
    {
        int learn_calls = 3;    // calls on both classes, balancing by speed
        bool search = true;     // then search the LITTLE share (false =
                                // keep the balanced split)
        bool schemes = true;    // then try steal off and the dealt layouts
        int probe_calls = 3;    // timed calls per tried point (at least)
        double probe_min_s = 1e-3;    // minimum accumulated probe time for core-bound kinds
        double probe_min_mem_s = 5e-3;    // minimum accumulated probe time for other or unknown kinds
        double min_step = 0.025;          // search stops below this share step
        int max_probes = 64;    // search-point budget before final confirmation
        bool cluster_weights =
            true;          // learn a weight per cluster (else per class)
        int steal = -1;    // block_rule: -1 rule, 0 never, 1 always
        double steal_min_s = 100e-6;    // rule: steal only if the class's share
            // is predicted to take at least this long
        // Search stages and candidate selection.
        bool coarse = true;        // memory kinds: shares 0, .25, .5, .75, 1
                                   // (and balanced) first, then climb
        bool refine_all = true;    // after the scheme stage, a short share
                                   // climb for EVERY scheme within 10% of the
                                   // best
        double competitive = 0.10;
        bool confirm = true;    // re-measure the two best points, keep the
                                // better of the second measurement
        // ---- drift
        double relearn_drift = 0.30;    // re-learn when the time per item moves
            // this far from its reference (0 = never)
        bool drift_by_time =
            true;    // windows of calls lasting >= drift_window_s;
    // false: use a moving average across calls
        double drift_window_s = 10e-3;
        int drift_windows = 3;      // windows in a row outside the band
        bool watch_ratio = true;    // also re-learn when the per-core
                                    // speed ratio LITTLE / big moves by
        double ratio_drift =
            0.25;    // this much (only seen when both classes run)
        // Initial hardware and loop-category information.
        bool capacity_prior =
            true;    // use cpu_capacity when no kind profile supplies ratios
        loop_kind kind =
            loop_kind::unknown;      // the loop's kind (plugin or by hand)
        bool uneven = false;         // the plugin saw a data-dependent trip
                                     // count: keep the scheme stage even for a
                                     // core-bound kind
        std::uint32_t stripe = 0;    // striped: items per stripe (0 = auto)
        // Chunk-size and active-worker-count tuning.
        bool grains =
            true;    // enable chunk-size search for eligible kinds
        bool writers = true;    // enable active-worker-count search for non-core-bound kinds
        std::uint8_t writer_counts[2] = {4, 7};
        bool robust_confirm =
            true;    // enable longer median-scored probes for eligible confirmations/cliffs
        double confirm_min_s =
            20e-3;    // minimum accumulated duration for a long probe
        int confirm_calls = 15;    // minimum timed calls for a long probe
        bool cliff = false;    // optional neighboring-share check
        double cliff_step = 0.05;
        double cliff_jump = 0.10;    // a neighbour this much slower is a cliff
        double cliff_keep =
            0.02;    // step away if the other side is within this
        double seed_share =
            -1;    // first guess from the record (model.hpp); <0: none
        bool seed_fast =
            false;    // optional fast-seed search for modeled one-pass loops
        bool one_pass = false;    // the record says: stream or store, no reuse
        // Confirmation and reduced-worker comparisons.
        bool confirm_plain =
            true;    // include a plain finalist when the leading candidate uses extra tuning
        bool writers_other =
            true;    // one class only: try the other class with few cores
        double writers_other_f = 0.1;    // ... at this share (then rebalanced)
    };

    // Configuration preset with a 2 ms core-bound probe minimum.
    inline learn_options learner_v6_options(learn_options o = {})
    {
        o.probe_min_s = 2e-3;
        return o;
    }

    // Shorter probes and confirmations for loops embedded in repeated
    // application steps, reducing the cost of collecting enough calls.
    inline learn_options in_step_options(learn_options o = {})
    {
        o.probe_min_mem_s = 1.5e-3;
        o.confirm_calls = 9;
        o.confirm_min_s = 4e-3;
        return o;
    }

    // Configuration preset enabling cliff checks while disabling
    // plain-point confirmation and reintroduction of the unused class.
    inline learn_options learner_v5_options(learn_options o = {})
    {
        o.probe_min_s = 1e-3;
        o.cliff = true;
        o.confirm_plain = false;
        o.writers_other = false;
        return o;
    }

    // Configuration preset without grain/writer tuning, robust
    // confirmation, cliff checks or seed input; limits search to 40 probes.
    inline learn_options learner_v4_options(learn_options o = {})
    {
        o = learner_v5_options(o);
        o.cliff = false;
        o.grains = false;
        o.writers = false;
        o.robust_confirm = false;
        o.cliff = false;
        o.seed_share = -1;
        o.seed_fast = false;
        o.max_probes = 40;
        return o;
    }

    // Configuration preset additionally disabling coarse scanning,
    // multi-scheme refinement, confirmation and ratio-based drift detection.
    inline learn_options learner_v3_options(learn_options o = {})
    {
        o = learner_v4_options(o);
        o.coarse = false;
        o.refine_all = false;
        o.confirm = false;
        o.watch_ratio = false;
        o.probe_min_mem_s = o.probe_min_s;
        o.uneven = false;
        o.max_probes = 32;
        return o;
    }

    // Keep one learner per loop identity in the caller. For each application
    // call: obtain next(n), execute that plan, then observe(plan,stats,n).
    //
    // Learn: estimate per-worker rates by class and cluster, then derive
    // a balanced LITTLE share from the summed class capacities.
    // Search: test shares, execution schemes, chunk sizes and active counts.
    // Enabled stages follow a fixed procedure guided by measured time per item.
    // The first call at each candidate is excluded from scoring. Ordinary
    // probes use the best timed call; eligible robust confirmation/cliff
    // probes use the median over longer measurements.
    // Exploit: reuse the selected configuration and monitor sustained drift
    // in time per item and the LITTLE/big rate ratio; relearn when configured
    // thresholds are exceeded for enough consecutive windows.
    //
    // Known core-bound kinds use a smaller search. Uneven work can enable
    // extra scheme/grain exploration; learn_options controls the stages and
    // measurement budgets. A supplied model seed is an additional candidate,
    // not an automatically accepted optimum.
    class loop_learner
    {
    public:
        enum class phase : std::uint8_t
        {
            learn,
            search,
            exploit
        };
        enum class stage : std::uint8_t
        {
            coarse,
            share,
            schemes,
            refine,
            confirm,
            grain,
            writers,
            reshare,
            cliff
        };
        struct point
        {
            double f = 0.5;
            scheme sch = scheme::block_rule;
            std::uint32_t g = 0;    // items per take (0 = the caller's chunk)
            std::uint8_t a[2] = {0, 0};    // cores per class (0 = all)
        };
        struct tried_point
        {
            double f = 0;
            scheme sch = scheme::block_rule;
            double tpi =
                0;    // time per item; minimum or median according to probe policy
            int stage = 0;    // the stage that tried it
            std::uint32_t g = 0;
            std::uint8_t a[2] = {0, 0};
        };

        loop_learner(std::vector<member> ms, learn_options o = {})
          : ms_(std::move(ms))
          , o_(o)
        {
            local_ = o_.kind != loop_kind::unknown && core_bound(o_.kind);
            if (o_.kind != loop_kind::unknown)
                o_.learn_calls = std::min(o_.learn_calls, 2);
            o_.learn_calls = std::max(1, o_.learn_calls);
            o_.probe_calls = std::max(1, o_.probe_calls);
            for (int c = 0; c != 2; ++c)
            {
                has_[c] = std::any_of(ms_.begin(), ms_.end(),
                    [c](member const& m) { return ci(m.cls) == c; });
                size_[c] = int(std::count_if(ms_.begin(), ms_.end(),
                    [c](member const& m) { return ci(m.cls) == c; }));
            }
            // Start from average cpu_capacity where available, otherwise one.
            // A known kind profile replaces this prior with its empirical ratios.
            kind_profile const kp = kind_base_profile(o_.kind);
            for (int c = 0; c != 2; ++c)
                for (int k = 0; k != max_clusters; ++k)
                {
                    double sum = 0;
                    int cnt = 0;
                    for (auto const& m : ms_)
                        if (ci(m.cls) == c && m.cluster == k && m.cpu >= 0 &&
                            std::size_t(m.cpu) < machine().facts.size())
                        {
                            sum += double(
                                machine().facts[std::size_t(m.cpu)].capacity);
                            ++cnt;
                        }
                    prior_[c][k] =
                        o_.capacity_prior && cnt && sum > 0 ? sum / cnt : 1.0;
                    if (kp.little_per_big > 0)
                        prior_[c][k] = (c == 0 ? 1.0 : kp.little_per_big) *
                            (k == 1 ? kp.c1_per_c0 : 1.0);
                }
        }

        phase current_phase() const
        {
            return phase_;
        }
        int calls() const
        {
            return calls_;
        }
        // calls spent before the first exploit call
        int learning_calls() const
        {
            return learned_after_;
        }
        // seconds spent before the first exploit call
        double learning_s() const
        {
            return learned_s_;
        }
        int relearns() const
        {
            return relearns_;
        }
        int relearns_by_ratio() const
        {
            return relearns_ratio_;
        }
        double best_share() const
        {
            return best_.f;
        }
        scheme best_scheme() const
        {
            return best_.sch;
        }
        // items per take of the chosen point (0 = the caller's chunk)
        std::uint32_t best_grain() const
        {
            return best_.g;
        }
        // cores of class c (0 big, 1 LITTLE) the chosen point uses (0 = all)
        int best_active(int c) const
        {
            return best_.a[c];
        }
        core_set chosen() const
        {
            return set_of(best_.f);
        }
        point best_point() const
        {
            return best_;
        }
        // the points tried (in order) since the last (re-)learn
        std::vector<tried_point> const& probes() const
        {
            return tried_;
        }
        loop_kind kind() const
        {
            return o_.kind;
        }
        learn_options const& options() const
        {
            return o_;
        }
        // did the confirm stage change the choice? (-1 = no confirm)
        int confirm_changed() const
        {
            return confirm_changed_;
        }
        // what the cliff check did: -1 not run, 0 kept the point,
        // 1 took a faster neighbour, 2 stepped away from a cliff
        int cliff_moved() const
        {
            return cliff_moved_;
        }
        // last measured per-core speed ratio LITTLE / big in exploit (0 = none)
        double ratio_now() const
        {
            return ratio_last_;
        }
        double ratio_ref() const
        {
            return ratio_ref_;
        }

        // Build a plan for a requested point using current rate estimates.
        // Other callers can request a share without advancing this learner.
        split_plan plan_at(point const& pt, std::uint32_t n) const
        {
            split_plan p = plan_for(pt);
            p.stripe = o_.stripe;
            p.steal[0] = p.steal[1] = true;
            finish_plan(p, pt, n);
            return p;
        }

        // Start in exploit using a supplied point and positive saved rates.
        // Configured drift monitoring remains active and can trigger relearning.
        void preload(point const& pt, double const rates[2][max_clusters])
        {
            for (int c = 0; c != 2; ++c)
                for (int k = 0; k != max_clusters; ++k)
                    if (rates[c][k] > 0)
                    {
                        rate_[c][k] = rates[c][k];
                        have_[c][k] = true;
                    }
            f_bal_ = balanced_share();
            tried_.clear();
            preloaded_ = true;
            enter_exploit(pt);
        }
        bool preloaded() const
        {
            return preloaded_;
        }

        // The plan for the next call of n items.
        split_plan next(std::uint32_t n) const
        {
            point const pt = phase_ == phase::learn ?
                point{-1.0, scheme::block_rule} :
                phase_ == phase::search ? cur_ :
                                          best_;
            split_plan p = plan_for(pt);
            p.stripe = o_.stripe;
            p.steal[0] = p.steal[1] = true;
            finish_plan(p, pt, n);
            return p;
        }

        // Learn from the call just made with plan p.
        void observe(split_plan const& p, call_stats const& s, std::uint32_t n)
        {
            ++calls_;
            if (phase_ != phase::exploit)
                spent_s_ += s.wall_s;
            // Per-worker rate estimate: group items / summed member intervals.
            double cr[2][max_clusters] = {};
            bool ok[2][max_clusters] = {};
            double cls_items[2] = {0, 0}, cls_busy[2] = {0, 0};
            for (int c = 0; c != 2; ++c)
                for (int k = 0; k != max_clusters; ++k)
                {
                    double items = 0, busy = 0;
                    for (std::size_t m = 0;
                         m != ms_.size() && m != s.items.size(); ++m)
                        if (ci(ms_[m].cls) == c && ms_[m].cluster == k)
                        {
                            items += s.items[m];
                            busy += s.busy_s[m];
                        }
                    cls_items[c] += items;
                    cls_busy[c] += busy;
                    if (items >= 1 && busy > 0)
                    {
                        cr[c][k] = items / busy;
                        ok[c][k] = true;
                    }
                }
            // Update rates only for both-class plans without active-count limits.
            // Single-class and reduced-worker runs can have different contention.
            // These conditions do not independently check the caller's sit-out mask.
            if (p.set == core_set::both && p.active[0] == 0 && p.active[1] == 0)
            {
                double const a = phase_ == phase::exploit ? 0.25 : 0.5;
                for (int c = 0; c != 2; ++c)
                    for (int k = 0; k != max_clusters; ++k)
                        if (ok[c][k])
                        {
                            rate_[c][k] = have_[c][k] ?
                                rate_[c][k] + a * (cr[c][k] - rate_[c][k]) :
                                cr[c][k];
                            have_[c][k] = true;
                        }
            }
            double const tpi = n ? s.wall_s / double(n) : 0;

            switch (phase_)
            {
            case phase::learn:
                if (++in_phase_ >= o_.learn_calls)
                {
                    f_bal_ = balanced_share();
                    if (o_.search && has_[0] && has_[1])
                        start_search();
                    else
                        enter_exploit({f_bal_, scheme::block_rule});
                }
                break;
            case phase::search:
                // Exclude the first call after changing a candidate from scoring;
                // it may include transient cache and data-placement costs.
                if (++in_phase_ > 1)
                {
                    probe_best_ = std::min(probe_best_, tpi);
                    probe_time_ += s.wall_s;
                    ++probe_n_;
                    if (long_probe())
                        probe_t_.push_back(tpi);
                    for (int c = 0; c != 2; ++c)
                    {
                        probe_ci_[c] += s.class_items[c];
                        probe_cd_[c] += s.done_s[c];
                    }
                }
                if (long_probe() ? probe_n_ >= o_.confirm_calls &&
                            probe_time_ >=
                                std::max(o_.confirm_min_s, probe_min()) :
                                   probe_n_ >= o_.probe_calls &&
                            probe_time_ >= probe_min())
                    end_probe();
                break;
            case phase::exploit:
                watch_drift(s.wall_s, n, cls_items, cls_busy);
                break;
            }
        }

        // per-core speed (items/s) of group (class c, cluster k)
        double rate(int c, int k) const
        {
            return have_[c][k] ? rate_[c][k] : prior_[c][k];
        }

        std::string describe() const
        {
            char buf[480];
            auto w = [&](int c, int k) {
                return rate(c, k) / std::max(1e-30, rate(0, 0));
            };
            char extra[96] = "";
            if (best_.g > 1 || best_.a[0] || best_.a[1])
                std::snprintf(extra, sizeof extra,
                    ", grain %u, writers big %d LITTLE %d",
                    unsigned(std::max(1u, best_.g)),
                    best_.a[0] ? int(best_.a[0]) : size_[0],
                    best_.a[1] ? int(best_.a[1]) : size_[1]);
            std::snprintf(buf, sizeof buf,
                "LITTLE share %.3f, %s%s (balanced %.3f%s, %zu points tried%s%s) = %s; per-core speed vs "
                "big-c0: big-c1 %.2f, LITTLE-c0 %.2f, LITTLE-c1 %.2f",
                best_.f, name(best_.sch), extra, f_bal_,
                o_.seed_share >= 0 ? (", seeded") : "", tried_.size(),
                confirm_changed_ == 1 ? ", confirm changed it" : "",
                cliff_moved_ == 1     ? ", cliff check took a neighbour" :
                    cliff_moved_ == 2 ? ", stepped away from a cliff" :
                                        "",
                name(set_of(best_.f)), w(0, 1), w(1, 0), w(1, 1));
            return buf;
        }

    private:
        static core_set set_of(double f)
        {
            return f <= 0 ? core_set::big :
                f >= 1    ? core_set::little :
                            core_set::both;
        }

        double probe_min() const
        {
            return local_ ? o_.probe_min_s : o_.probe_min_mem_s;
        }

        // Use longer, median-scored confirmation/cliff probes only when
        // robust_confirm is enabled and the kind is not core-bound.
        bool long_probe() const
        {
            return o_.robust_confirm && !local_ &&
                (stage_ == stage::confirm || stage_ == stage::cliff);
        }

        // grain, layout and steal flags of point pt (plan_for gave the weights)
        void finish_plan(split_plan& p, point const& pt, std::uint32_t n) const
        {
            std::vector<std::uint32_t> const first = make_first(ms_, p, n);
            // Cap requested grain to target at least two chunks per active member
            // when the class has enough work.
            if (pt.g > 1)
                for (int c = 0; c != 2; ++c)
                {
                    std::uint32_t items = 0, cores = 0;
                    std::vector<char> const on = active_mask(ms_, p);
                    for (std::size_t k = 0; k != ms_.size(); ++k)
                        if (ci(ms_[k].cls) == c && on[k])
                        {
                            items += first[k + 1] - first[k];
                            ++cores;
                        }
                    std::uint32_t const cap = cores ?
                        std::max<std::uint32_t>(1, items / (2 * cores)) :
                        1;
                    p.grain[c] = std::min(pt.g, cap);
                }
            switch (pt.sch)
            {
            case scheme::shared:
                p.lay = layout::shared;
                return;
            case scheme::striped:
                p.lay = layout::striped;
                return;
            case scheme::block_nosteal:
                p.steal[0] = p.steal[1] = false;
                return;
            case scheme::block_rule:
                break;
            }
            for (int c = 0; c != 2; ++c)
            {
                if (o_.steal >= 0)
                {
                    p.steal[c] = o_.steal == 1;
                    continue;
                }
                // predicted time of the class's share, from its cores' speeds
                double items = 0, speed = 0;
                bool known = true;
                std::vector<char> const on = active_mask(ms_, p);
                for (std::size_t k = 0; k != ms_.size(); ++k)
                {
                    if (ci(ms_[k].cls) != c || !on[k])
                        continue;
                    items += double(first[k + 1] - first[k]);
                    int const cl =
                        std::clamp(ms_[k].cluster, 0, max_clusters - 1);
                    known = known && have_[c][cl];
                    speed += rate(c, cl);
                }
                p.steal[c] =
                    !known || (speed > 0 && items / speed >= o_.steal_min_s);
            }
        }

        // Start with per-class/cluster rate weights. For pt.f < 0, retain
        // those balanced weights. Otherwise select classes from f and scale
        // LITTLE weights to target f among active members. Integer item and
        // stripe rounding can change the realized fraction.
        split_plan plan_for(point const& pt) const
        {
            double const f = pt.f;
            split_plan p;
            p.active[0] = pt.a[0];
            p.active[1] = pt.a[1];
            for (int c = 0; c != 2; ++c)
            {
                double mean = 0;
                int cnt = 0;
                for (int k = 0; k != max_clusters; ++k)
                {
                    p.w[c][k] = rate(c, k);
                    if (group_size(c, k))
                    {
                        mean += p.w[c][k];
                        ++cnt;
                    }
                }
                if (!o_.cluster_weights && cnt)
                    for (double& x : p.w[c])
                        x = mean / cnt;
            }
            if (phase_ == phase::learn)
            {
                // During learning, floor each weight at 5% of the maximum
                // to avoid starving a group before measuring it.
                double mx = 0;
                for (auto const& row : p.w)
                    for (double x : row)
                        mx = std::max(mx, x);
                for (auto& row : p.w)
                    for (double& x : row)
                        x = std::max(x, 0.05 * mx);
            }
            if (f < 0)
                return p;
            p.set = set_of(f);
            if (p.set == core_set::both)
            {
                std::vector<char> const on = active_mask(ms_, p);
                double sb = 0, sl = 0;
                for (std::size_t k = 0; k != ms_.size(); ++k)
                {
                    if (!on[k])
                        continue;
                    auto const& m = ms_[k];
                    double const x = p.w[ci(m.cls)][std::clamp(
                        m.cluster, 0, max_clusters - 1)];
                    (m.cls == core_class::big ? sb : sl) += x;
                }
                double const k = sl > 0 ? f * sb / ((1 - f) * sl) : 1.0;
                for (double& x : p.w[1])
                    x *= k;
            }
            return p;
        }

        double balanced_share() const
        {
            double sb = 0, sl = 0;
            for (auto const& m : ms_)
                (m.cls == core_class::big ? sb : sl) +=
                    rate(ci(m.cls), std::clamp(m.cluster, 0, max_clusters - 1));
            return sb + sl > 0 ? sl / (sb + sl) : 0.5;
        }

        // ---- search
        bool schemes_allowed() const
        {
            return o_.schemes && (!local_ || o_.uneven);
        }

        static bool same(point const& x, point const& y)
        {
            return std::fabs(x.f - y.f) < 1e-6 && x.sch == y.sch &&
                std::max(1u, x.g) == std::max(1u, y.g) && x.a[0] == y.a[0] &&
                x.a[1] == y.a[1];
        }
        static point as_point(tried_point const& t)
        {
            point p{t.f, t.sch, t.g};
            p.a[0] = t.a[0];
            p.a[1] = t.a[1];
            return p;
        }

        // best tried time per item for scheme s (and its share); inf if none
        double best_of(scheme s, double* f = nullptr) const
        {
            double t = std::numeric_limits<double>::infinity();
            for (auto const& x : tried_)
                if (x.sch == s && x.tpi < t && x.stage != int(stage::confirm) &&
                    x.stage != int(stage::cliff))
                {
                    t = x.tpi;
                    if (f)
                        *f = x.f;
                }
            return t;
        }

        // best tried point with the same scheme, grain and writers as `like`
        double best_like(point const& like, double* f = nullptr) const
        {
            double t = std::numeric_limits<double>::infinity();
            for (auto const& x : tried_)
            {
                point q = as_point(x);
                q.f = like.f;
                if (same(q, like) && x.tpi < t &&
                    x.stage != int(stage::confirm) &&
                    x.stage != int(stage::cliff))
                {
                    t = x.tpi;
                    if (f)
                        *f = x.f;
                }
            }
            return t;
        }

        void start_search()
        {
            phase_ = phase::search;
            tried_.clear();
            queue_.clear();
            refine_list_.clear();
            confirm_pts_.clear();
            confirm_t_.clear();
            confirm_changed_ = -1;
            cliff_moved_ = -1;
            best_ = {f_bal_, scheme::block_rule};
            t_best_ = std::numeric_limits<double>::infinity();
            climb_pt_ = point{0, scheme::block_rule};
            double const seed =
                o_.seed_share >= 0 ? std::clamp(o_.seed_share, 0.0, 1.0) : -1;
            if (local_)
            {
                stage_ = stage::share;
                step_ = 0.05;
                queue_ = {{f_bal_, scheme::block_rule}};
            }
            else if (o_.seed_fast && o_.one_pass && seed >= 0)
            {
                // Optional fast-seed path: search from the seed and test both endpoints.
                stage_ = stage::share;
                step_ = 0.1;
                queue_ = {{seed, scheme::block_rule}, {0.0, scheme::block_rule},
                    {1.0, scheme::block_rule}};
            }
            else if (o_.coarse)
            {
                stage_ = stage::coarse;
                step_ = 0.1;
                // Include a sufficiently distinct seed as an extra coarse candidate.
                // Retain the measured balanced candidate as well.
                queue_ = {{f_bal_, scheme::block_rule}};
                if (seed >= 0 && std::abs(seed - f_bal_) > 0.02)
                    queue_.push_back({seed, scheme::block_rule});
                for (double f : {0.0, 0.25, 0.5, 0.75, 1.0})
                    queue_.push_back({f, scheme::block_rule});
            }
            else
            {
                stage_ = stage::share;
                step_ = 0.1;
                queue_ = {{f_bal_, scheme::block_rule},
                    {0.0, scheme::block_rule}, {1.0, scheme::block_rule}};
            }
            next_probe();
        }

        void start_probe(point const& pt)
        {
            cur_ = pt;
            in_phase_ = 0;
            probe_n_ = 0;
            probe_time_ = 0;
            probe_best_ = std::numeric_limits<double>::infinity();
            probe_t_.clear();
            probe_ci_[0] = probe_ci_[1] = probe_cd_[0] = probe_cd_[1] = 0;
        }

        // the share at which both classes would finish together,
        // from the class finish times of the probe just made (0..1; <0 = unknown)
        double rebalanced_share() const
        {
            if (probe_cd_[0] <= 0 || probe_cd_[1] <= 0 || probe_ci_[0] <= 0 ||
                probe_ci_[1] <= 0)
                return -1;
            double const tb = probe_ci_[0] / probe_cd_[0],
                         tl = probe_ci_[1] / probe_cd_[1];
            return tl / (tb + tl);
        }

        // climb the share for points like climb_pt_ around their best; false when done
        bool climb()
        {
            double fb = best_.f;
            if (best_like(climb_pt_, &fb) ==
                std::numeric_limits<double>::infinity())
                fb = best_.f;
            while (step_ >= o_.min_step - 1e-9)
            {
                bool pushed = false;
                for (double f : {fb - step_, fb + step_})
                    if (f >= -1e-9 && f <= 1 + 1e-9)
                    {
                        point q = climb_pt_;
                        q.f = std::clamp(f, 0.0, 1.0);
                        if (!tried(q))
                        {
                            queue_.push_back(q);
                            pushed = true;
                        }
                    }
                if (pushed)
                    return true;
                step_ /= 2;
            }
            return false;
        }

        // Try chunk sizes using a shared or striped candidate configuration.
        void start_grain()
        {
            stage_ = stage::grain;
            grain_round_ = 0;
            bool const one_class = best_.f <= 0 || best_.f >= 1;
            grain_pt_ = best_;
            if (best_.sch != scheme::shared && best_.sch != scheme::striped)
                grain_pt_.sch = scheme::shared;
            if (grain_pt_.sch == scheme::striped && one_class)
                grain_pt_.sch = scheme::shared;
            grain_pt_.g = 0;
            for (std::uint32_t g : {0u, 4u, 16u})
            {
                point q = grain_pt_;
                q.g = g;
                queue_.push_back(q);
            }
        }

        // the grain with the best time for points like grain_pt_ (0 = chunk)
        std::uint32_t best_grain_tried(double* t_out = nullptr) const
        {
            double t = std::numeric_limits<double>::infinity();
            std::uint32_t g = 0;
            for (auto const& x : tried_)
            {
                point q = as_point(x);
                q.g = grain_pt_.g;
                if (same(q, grain_pt_) && x.tpi < t)
                {
                    t = x.tpi;
                    g = std::max(1u, x.g);
                }
            }
            if (t_out)
                *t_out = t;
            return g;
        }

        // Try reduced active-worker counts for each available class.
        void start_writers()
        {
            stage_ = stage::writers;
            writers_before_ = best_;
            rebalanced_.clear();
            for (int c = 0; c != 2; ++c)
            {
                bool const used = c == 0 ? best_.f < 1 : best_.f > 0;
                if (!used)
                {
                    // Reintroduce an unused class with a small initial share and
                    // fewer workers; measured finish rates can suggest a new share.
                    if (!o_.writers_other || !has_[c])
                        continue;
                    for (std::uint8_t a : o_.writer_counts)
                        if (a >= 1 && int(a) < size_[c])
                        {
                            point q = best_;
                            q.f = c == 1 ? o_.writers_other_f :
                                           1 - o_.writers_other_f;
                            q.a[c] = a;
                            queue_.push_back(q);
                        }
                    continue;
                }
                for (std::uint8_t a : o_.writer_counts)
                    if (a >= 1 && int(a) < size_[c])
                    {
                        point q = best_;
                        q.a[c] = a;
                        queue_.push_back(q);
                    }
            }
        }

        void next_probe()
        {
            for (;;)
            {
                if (stage_ == stage::confirm)
                {
                    if (confirm_t_.size() < confirm_pts_.size())
                    {
                        start_probe(confirm_pts_[confirm_t_.size()]);
                        return;
                    }
                    finish_confirm();
                    return;
                }
                if (stage_ == stage::cliff)
                {
                    if (cliff_t_.size() < cliff_pts_.size())
                    {
                        start_probe(cliff_pts_[cliff_t_.size()]);
                        return;
                    }
                    finish_cliff();
                    return;
                }
                if (int(tried_.size()) >= o_.max_probes)
                {
                    queue_.clear();
                    start_confirm();
                    continue;
                }
                while (!queue_.empty())
                {
                    point pt = queue_.front();
                    queue_.erase(queue_.begin());
                    pt.f = std::clamp(pt.f, 0.0, 1.0);
                    if (!tried(pt))
                    {
                        start_probe(pt);
                        return;
                    }
                }
                switch (stage_)
                {
                case stage::coarse:
                    stage_ = stage::share;    // climb from the best grid point
                    step_ = 0.1;
                    climb_pt_ = point{0, scheme::block_rule};
                    continue;
                case stage::share:
                    if (climb())
                        continue;
                    if (schemes_allowed())
                    {
                        stage_ = stage::schemes;
                        scheme_before_ = best_.sch;
                        bool const one_class = best_.f <= 0 || best_.f >= 1;
                        for (scheme s : {scheme::block_nosteal, scheme::shared,
                                 scheme::striped})
                            if (s != best_.sch &&
                                !(s == scheme::striped && one_class))
                                queue_.push_back({best_.f, s});
                        continue;
                    }
                    after_refine();
                    continue;
                case stage::schemes:
                    // which schemes get their own share climb?
                    refine_list_.clear();
                    if (o_.refine_all)
                    {
                        for (scheme s : {scheme::block_nosteal, scheme::shared,
                                 scheme::striped})
                            if (best_of(s) <= (1 + o_.competitive) * t_best_)
                                refine_list_.push_back(s);
                    }
                    else if (best_.sch != scheme_before_)
                        refine_list_.push_back(best_.sch);
                    stage_ = stage::refine;
                    if (!refine_list_.empty())
                    {
                        climb_pt_ = point{0, refine_list_.front()};
                        refine_list_.erase(refine_list_.begin());
                        step_ = 0.05;
                    }
                    else
                        step_ = 0;    // nothing to refine
                    continue;
                case stage::refine:
                    if (step_ > 0 && climb())
                        continue;
                    if (!refine_list_.empty())
                    {
                        climb_pt_ = point{0, refine_list_.front()};
                        refine_list_.erase(refine_list_.begin());
                        step_ = 0.05;
                        continue;
                    }
                    after_refine();
                    continue;
                case stage::grain:
                    if (grain_round_ == 0)
                    {
                        // If the best tested grain is at least four, try half and double it.
                        grain_round_ = 1;
                        std::uint32_t const g = best_grain_tried();
                        if (g >= 4)
                            for (std::uint32_t h : {g / 2, g * 2})
                            {
                                point q = grain_pt_;
                                q.g = h;
                                queue_.push_back(q);
                            }
                        continue;
                    }
                    after_grain();
                    continue;
                case stage::writers:
                {
                    bool const changed = best_.a[0] != writers_before_.a[0] ||
                        best_.a[1] != writers_before_.a[1];
                    if (changed && best_.f > 0 && best_.f < 1)
                    {
                        // fewer writers in a class moves the balance: climb again
                        stage_ = stage::reshare;
                        climb_pt_ = best_;
                        step_ = 0.05;
                        continue;
                    }
                    start_confirm();
                    continue;
                }
                case stage::reshare:
                    if (climb())
                        continue;
                    start_confirm();
                    continue;
                case stage::confirm:
                case stage::cliff:
                    break;
                }
            }
        }

        // after the scheme stage (or the share climb, if there is none)
        void after_refine()
        {
            bool const grains =
                o_.grains && (!local_ || o_.uneven) && o_.schemes;
            if (grains)
                start_grain();
            else
                after_grain();
        }
        void after_grain()
        {
            if (o_.writers && !local_)
                start_writers();
            else
                start_confirm();
        }

        // Remeasure up to two distinct finalists, optionally including
        // the best plain candidate when the leading candidate uses extra tuning.
        void start_confirm()
        {
            stage_ = stage::confirm;
            confirm_pts_.clear();
            confirm_t_.clear();
            if (!o_.confirm || tried_.size() < 2)
            {
                confirm_pts_.clear();
                return;    // next_probe -> finish_confirm -> cliff / exploit best_
            }
            std::vector<tried_point> s = tried_;
            std::stable_sort(s.begin(), s.end(),
                [](tried_point const& a, tried_point const& b) {
                    return a.tpi < b.tpi;
                });
            confirm_pts_.push_back(as_point(s[0]));
            // If enabled, compare a tuned winner against the best candidate
            // from the share/scheme search, before grain and writer tuning.
            auto plain = [](tried_point const& t) {
                return t.stage == int(stage::coarse) ||
                    t.stage == int(stage::share) ||
                    t.stage == int(stage::schemes) ||
                    t.stage == int(stage::refine);
            };
            if (o_.confirm_plain && !plain(s[0]))
                for (std::size_t i = 1; i != s.size(); ++i)
                    if (plain(s[i]) && !same(as_point(s[i]), confirm_pts_[0]))
                    {
                        confirm_pts_.push_back(as_point(s[i]));
                        break;
                    }
            for (std::size_t i = 1; i != s.size() && confirm_pts_.size() < 2;
                 ++i)
                if (!same(as_point(s[i]), confirm_pts_[0]))
                {
                    confirm_pts_.push_back(as_point(s[i]));
                    break;
                }
            if (confirm_pts_.size() < 2)
                confirm_pts_.clear();
        }

        void finish_confirm()
        {
            double t_pick = t_best_;
            if (confirm_t_.size() == 2 && confirm_pts_.size() == 2)
            {
                // Confirmation scores decide; the second candidate must improve
                // by more than 0.5% to replace the first.
                int const pick = confirm_t_[1] < confirm_t_[0] * 0.995 ? 1 : 0;
                point const was = best_;
                best_ = confirm_pts_[std::size_t(pick)];
                t_best_ = confirm_t_[std::size_t(pick)];
                t_pick = t_best_;
                confirm_changed_ = same(best_, was) ? 0 : 1;
            }
            if (o_.cliff && !local_)    // skip cliff checking for known core-bound kinds
                start_cliff(t_pick);
            else
                enter_exploit(best_);
        }

        // Measure neighboring shares with the configured probe policy.
        void start_cliff(double t_pick)
        {
            stage_ = stage::cliff;
            cliff_pts_.clear();
            cliff_t_.clear();
            cliff_t0_ = t_pick;
            cliff_moved_ = 0;
            bool const measured = o_.confirm && confirm_t_.size() == 2;
            if (!measured)
                cliff_pts_.push_back(
                    best_);    // measure the point itself the same way first
            for (double d : {-o_.cliff_step, o_.cliff_step})
            {
                point q = best_;
                q.f = best_.f + d;
                if (q.f < -1e-9 || q.f > 1 + 1e-9)
                    continue;
                q.f = std::clamp(q.f, 0.0, 1.0);
                cliff_pts_.push_back(q);
            }
            next_probe();
        }

        void finish_cliff()
        {
            std::size_t i0 = 0;
            double t0 = cliff_t0_;
            if (cliff_pts_.size() > cliff_t_.size())    // defensive fallback for incomplete probe results
            {
                enter_exploit(best_);
                return;
            }
            if (!(o_.confirm && confirm_t_.size() == 2))
            {
                t0 = cliff_t_[0];
                i0 = 1;
            }
            // neighbours: below and above the chosen share
            int lo = -1, hi = -1;
            for (std::size_t i = i0; i != cliff_pts_.size(); ++i)
                (cliff_pts_[i].f < best_.f ? lo : hi) = int(i);
            // 1. a neighbour that is faster now: take it
            int fastest = -1;
            double tf = t0 * 0.995;
            for (int i : {lo, hi})
                if (i >= 0 && cliff_t_[std::size_t(i)] < tf)
                {
                    tf = cliff_t_[std::size_t(i)];
                    fastest = i;
                }
            if (fastest >= 0)
            {
                best_ = cliff_pts_[std::size_t(fastest)];
                t_best_ = tf;
                cliff_moved_ = 1;
                enter_exploit(best_);
                return;
            }
            // 2. a cliff on one side and a flat other side: step away
            if (lo >= 0 && hi >= 0)
            {
                double const tl = cliff_t_[std::size_t(lo)],
                             th = cliff_t_[std::size_t(hi)];
                double const jump = 1 + o_.cliff_jump, keep = 1 + o_.cliff_keep;
                int away = -1;
                if (th > jump * t0 && tl <= keep * t0)
                    away = lo;
                else if (tl > jump * t0 && th <= keep * t0)
                    away = hi;
                if (away >= 0)
                {
                    best_ = cliff_pts_[std::size_t(away)];
                    t_best_ = cliff_t_[std::size_t(away)];
                    cliff_moved_ = 2;
                }
            }
            enter_exploit(best_);
        }

        void end_probe()
        {
            double const score = long_probe() && !probe_t_.empty() ?
                median_of(probe_t_) :
                probe_best_;
            if (stage_ == stage::confirm)
            {
                confirm_t_.push_back(score);
                tried_.push_back(record(cur_, score));
                next_probe();
                return;
            }
            if (stage_ == stage::cliff)
            {
                cliff_t_.push_back(score);
                tried_.push_back(record(cur_, score));
                next_probe();
                return;
            }
            tried_.push_back(record(cur_, score));
            // a new best must beat the old one by 0.5% (noise)
            if (score < t_best_ * 0.995)
            {
                best_ = cur_;
                t_best_ = score;
            }
            // Changing active-worker counts can shift the balance even when
            // wall time at the current share does not improve. For each such setting,
            // use measured class completion rates to propose another share.
            int const wkey = int(cur_.a[0]) * 256 + int(cur_.a[1]);
            if (stage_ == stage::writers && cur_.f > 0 && cur_.f < 1 &&
                (cur_.a[0] || cur_.a[1]) &&
                std::find(rebalanced_.begin(), rebalanced_.end(), wkey) ==
                    rebalanced_.end() &&
                (std::fabs(cur_.f - writers_before_.f) < 1e-9 ||
                    writers_before_.f <= 0 || writers_before_.f >= 1))
            {
                rebalanced_.push_back(wkey);
                double const f2 = rebalanced_share();
                if (f2 > 0 && f2 < 1 && std::fabs(f2 - cur_.f) > 0.02)
                {
                    point q = cur_;
                    q.f = std::round(f2 * 200) / 200;    // steps of 0.005
                    queue_.insert(queue_.begin(), q);
                }
            }
            next_probe();
        }

        tried_point record(point const& p, double t) const
        {
            tried_point x;
            x.f = p.f;
            x.sch = p.sch;
            x.tpi = t;
            x.stage = int(stage_);
            x.g = p.g;
            x.a[0] = p.a[0];
            x.a[1] = p.a[1];
            return x;
        }

        static double median_of(std::vector<double> v)
        {
            std::sort(v.begin(), v.end());
            std::size_t const n = v.size();
            return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
        }

        bool tried(point const& p) const
        {
            for (auto const& t : tried_)
                if (t.stage != int(stage::confirm) &&
                    t.stage != int(stage::cliff) && same(as_point(t), p))
                    return true;
            return false;
        }

        void enter_exploit(point const& pt)
        {
            phase_ = phase::exploit;
            best_ = pt;
            in_phase_ = 0;
            ema_ = ref_ = 0;
            win_t_ = 0;
            win_items_ = 0;
            win_calls_ = 0;
            win_ci_[0] = win_ci_[1] = win_cb_[0] = win_cb_[1] = 0;
            strikes_ = ratio_strikes_ = 0;
            refs_.clear();
            ratio_refs_.clear();
            ratio_ref_ = 0;
            if (!learned_after_)
            {
                learned_after_ = calls_;
                learned_s_ = spent_s_;
            }
        }

        // ---- drift
        void relearn(bool by_ratio)
        {
            ++relearns_;
            relearns_ratio_ += by_ratio;
            phase_ = phase::learn;
            in_phase_ = 0;
        }

        void watch_drift(double wall_s, std::uint32_t n,
            double const cls_items[2], double const cls_busy[2])
        {
            if (o_.relearn_drift <= 0)
                return;
            if (!o_.drift_by_time)
            {
                // moving average over calls; its value after 10
                // calls is the reference; checked from call 20 on
                double const tpi = n ? wall_s / double(n) : 0;
                ema_ = ema_ > 0 ? ema_ + 0.1 * (tpi - ema_) : tpi;
                if (++in_phase_ == 10)
                    ref_ = ema_;
                if (in_phase_ > 20 && ref_ > 0 &&
                    std::fabs(ema_ - ref_) > o_.relearn_drift * ref_)
                    relearn(false);
                return;
            }
            // windows of calls lasting >= drift_window_s (and >= 3 calls)
            win_t_ += wall_s;
            win_items_ += n;
            ++win_calls_;
            for (int c = 0; c != 2; ++c)
            {
                win_ci_[c] += cls_items[c];
                win_cb_[c] += cls_busy[c];
            }
            if (win_t_ < o_.drift_window_s || win_calls_ < 3)
                return;
            double const tpi = win_items_ > 0 ? win_t_ / win_items_ : 0;
            // per-core speed ratio LITTLE / big over the window (0 = not seen)
            double ratio = 0;
            if (win_ci_[0] > 0 && win_ci_[1] > 0 && win_cb_[0] > 0 &&
                win_cb_[1] > 0)
                ratio = (win_ci_[1] / win_cb_[1]) /
                    (win_ci_[0] / win_cb_[0]);    // busy is summed over members
            win_t_ = 0;
            win_items_ = 0;
            win_calls_ = 0;
            win_ci_[0] = win_ci_[1] = win_cb_[0] = win_cb_[1] = 0;
            ratio_last_ = ratio;
            if (refs_.size() < 3)
            {
                refs_.push_back(tpi);
                ratio_refs_.push_back(ratio);
                if (refs_.size() == 3)
                {
                    std::vector<double> r = refs_;
                    std::sort(r.begin(), r.end());
                    ref_ = r[1];    // median of the first three windows
                    r = ratio_refs_;
                    std::sort(r.begin(), r.end());
                    ratio_ref_ = r[1];
                }
                return;
            }
            bool const time_off =
                std::fabs(tpi - ref_) > o_.relearn_drift * ref_;
            bool const ratio_off = o_.watch_ratio && ratio > 0 &&
                ratio_ref_ > 0 &&
                std::fabs(ratio / ratio_ref_ - 1) > o_.ratio_drift;
            strikes_ = time_off ? strikes_ + 1 : 0;
            ratio_strikes_ = ratio_off ? ratio_strikes_ + 1 : 0;
            if (strikes_ >= o_.drift_windows)
                relearn(false);
            else if (ratio_strikes_ >= o_.drift_windows)
                relearn(true);
        }

        int group_size(int c, int k) const
        {
            int n = 0;
            for (auto const& m : ms_)
                n += ci(m.cls) == c && m.cluster == k;
            return n;
        }

        std::vector<member> ms_;
        learn_options o_;
        bool local_ = false;
        bool has_[2] = {false, false};
        int size_[2] = {0, 0};
        double prior_[2][max_clusters] = {};
        double rate_[2][max_clusters] =
            {};    // items/s per core, from calls on both classes
        bool have_[2][max_clusters] = {};
        phase phase_ = phase::learn;
        stage stage_ = stage::share;
        scheme scheme_before_ = scheme::block_rule;
        point climb_pt_{0, scheme::block_rule};
        int in_phase_ = 0, calls_ = 0, learned_after_ = 0, relearns_ = 0,
            relearns_ratio_ = 0;
        double spent_s_ = 0, learned_s_ = 0;
        double f_bal_ = 0.5, step_ = 0.1, t_best_ = 0;
        point best_{0.5, scheme::block_rule}, cur_{0.5, scheme::block_rule};
        double probe_best_ = 0, probe_time_ = 0;
        double probe_ci_[2] = {0, 0},
               probe_cd_[2] = {0, 0};    // class items, finish times
        int probe_n_ = 0;
        std::vector<double> probe_t_;    // per-call times of a long probe
        std::vector<point> queue_;
        std::vector<tried_point> tried_;
        std::vector<scheme> refine_list_;
        std::vector<point> confirm_pts_;
        std::vector<double> confirm_t_;
        int confirm_changed_ = -1;
        point grain_pt_{0, scheme::shared},
            writers_before_{0, scheme::block_rule};
        int grain_round_ = 0;
        std::vector<point> cliff_pts_;
        std::vector<double> cliff_t_;
        double cliff_t0_ = 0;
        int cliff_moved_ = -1;
        std::vector<int> rebalanced_;
        bool preloaded_ = false;
        // drift
        double ema_ = 0, ref_ = 0, win_t_ = 0, win_items_ = 0;
        double win_ci_[2] = {0, 0}, win_cb_[2] = {0, 0};
        int win_calls_ = 0, strikes_ = 0, ratio_strikes_ = 0;
        std::vector<double> refs_, ratio_refs_;
        double ratio_ref_ = 0, ratio_last_ = 0;
    };

}    // namespace chalpx
