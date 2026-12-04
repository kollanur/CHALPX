//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A hot team: persistent per-core tasks, so a loop call does not have to
// start a task on every core.
//
// Starting one HPX task per core for every loop call costs a few
// microseconds per core, more if an idle worker has gone to sleep. That is
// negligible for a 10 ms loop but significant for loops of a fraction of a
// millisecond. A hot team (as in OpenMP's OMP_WAIT_POLICY=active) starts one
// long-lived task per core and lets it spin, waiting for the next job.
// A loop call then only
//   1. writes the job (a function and which members take part),
//   2. increments an epoch counter that every member watches,
//   3. runs the caller's own member part, and
//   4. waits until the counter of pending members reaches zero.
// No task is created and no worker is woken. A member that has waited
// longer than spin_s without a job calls yield_fn() between checks (under
// HPX: let other tasks of that worker run), so a team never starves its
// worker for long.
//
// Member k's task is bound to member k's worker, and the job runs f(k)
// there, so the team changes how a call reaches the cores, not which core
// runs which item.
//
// The caller's own worker gets no task, because the caller does not yield
// its worker while it spins; the caller runs that member's part itself. The
// caller must therefore stay on the same worker: run() checks that and
// returns false otherwise (the caller then restarts the team or falls back
// to launching tasks). No HPX in this file; the caller supplies how to start
// a task on a worker and how to yield.

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

namespace chalpx {

    class hot_team
    {
    public:
        // start a long task that runs fn() on the worker of member k
        using post_fn =
            std::function<void(std::size_t k, std::function<void()> fn)>;

        hot_team() = default;
        hot_team(hot_team const&) = delete;
        hot_team& operator=(hot_team const&) = delete;
        ~hot_team()
        {
            stop();
        }

        // n members; caller = the member the caller itself is (or -1: the
        // caller is no member); caller_worker = an id of the caller's worker,
        // checked again at every run()
        void start(std::size_t n, int caller, long caller_worker, post_fn post,
            std::function<void()> yield_fn, double spin_s = 50e-6)
        {
            stop();
            n_ = n;
            caller_ = caller;
            caller_worker_ = caller_worker;
            yield_ = std::move(yield_fn);
            spin_s_ = spin_s;
            want_.reset(new flag[n ? n : 1]);
            stop_.store(false, std::memory_order_relaxed);
            exited_.store(0, std::memory_order_relaxed);
            posted_ = 0;
            std::uint64_t const e0 = epoch_.v.load(std::memory_order_relaxed);
            for (std::size_t k = 0; k != n; ++k)
            {
                if (int(k) == caller)
                    continue;
                ++posted_;
                post(k, [this, k, e0] { serve(k, e0); });
            }
            running_ = true;
        }

        bool running() const
        {
            return running_;
        }
        int caller() const
        {
            return caller_;
        }
        long caller_worker() const
        {
            return caller_worker_;
        }
        long jobs() const
        {
            return jobs_;
        }

        // Calls f(k) for every k in ids, each on member k's worker, and
        // returns when all are done. false (and nothing ran): the team is
        // not running, or the caller is not on the worker it started on.
        template <typename F>
        bool run(std::vector<std::size_t> const& ids, F&& f, long worker_now)
        {
            if (!running_ || worker_now != caller_worker_)
                return false;
            using Fn = std::remove_reference_t<F>;
            ctx_ =
                const_cast<void*>(static_cast<void const*>(std::addressof(f)));
            call_ = [](void* c, std::size_t k) { (*static_cast<Fn*>(c))(k); };
            // A member is asked for this job by writing the job's epoch into
            // its flag, and the counter of pending members is written before
            // any flag. Otherwise a member still looking at the previous epoch
            // could see its new flag, run, and decrement the counter before
            // the caller's store of it lands; the store would then overwrite
            // the decrement and the caller would wait forever.
            std::uint64_t const e_new =
                epoch_.v.load(std::memory_order_relaxed) + 1;
            bool self = false;
            int others = 0;
            for (std::size_t k : ids)
            {
                if (int(k) == caller_)
                    self = true;
                else if (k < n_)
                    ++others;
            }
            pending_.v.store(others, std::memory_order_relaxed);
            for (std::size_t k : ids)
                if (int(k) != caller_ && k < n_)
                    want_[k].v.store(e_new, std::memory_order_relaxed);
            epoch_.v.store(e_new, std::memory_order_release);
            ++jobs_;
            if (self)
                f(std::size_t(caller_));
            int spins = 0;
            while (pending_.v.load(std::memory_order_acquire) != 0)
                pause(spins++);
            return true;
        }

        // Ends every member's task (returns when all have left their loop).
        // The tasks themselves end right after; whoever posted them may wait
        // for them.
        void stop()
        {
            if (!running_)
                return;
            stop_.store(true, std::memory_order_relaxed);
            epoch_.v.store(epoch_.v.load(std::memory_order_relaxed) + 1,
                std::memory_order_release);
            int spins = 0;
            while (exited_.load(std::memory_order_acquire) != posted_)
                pause(spins++);
            running_ = false;
        }

    private:
        struct alignas(64) flag
        {
            std::atomic<std::uint64_t> v{
                0};    // the epoch of the job this member is asked for
        };
        struct alignas(64) counter_u
        {
            std::atomic<std::uint64_t> v{0};
        };
        struct alignas(64) counter_i
        {
            std::atomic<int> v{0};
        };

        static void pause(int spins)
        {
            if (spins < 256)
            {
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
                __builtin_ia32_pause();
#endif
            }
            else
                std::this_thread::yield();
        }

        static double now_s()
        {
            return std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

        void serve(std::size_t k, std::uint64_t seen)
        {
            double idle_since = now_s();
            int looks = 0;
            for (;;)
            {
                std::uint64_t const e =
                    epoch_.v.load(std::memory_order_acquire);
                if (e == seen)
                {
                    // spin first; after spin_s without a job, let the worker's
                    // other tasks run between looks
                    if ((++looks & 63) == 0 && now_s() - idle_since > spin_s_ &&
                        yield_)
                        yield_();
                    else
                    {
#if defined(__aarch64__)
                        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                    }
                    continue;
                }
                seen = e;
                if (stop_.load(std::memory_order_relaxed))
                    break;
                if (want_[k].v.load(std::memory_order_relaxed) ==
                    e)    // asked for this job
                {
                    call_(ctx_, k);
                    pending_.v.fetch_sub(1, std::memory_order_acq_rel);
                }
                idle_since = now_s();
                looks = 0;
            }
            exited_.fetch_add(1, std::memory_order_acq_rel);
        }

        std::size_t n_ = 0;
        int caller_ = -1;
        long caller_worker_ = -1;
        int posted_ = 0;
        bool running_ = false;
        long jobs_ = 0;
        double spin_s_ = 50e-6;
        std::function<void()> yield_;
        std::unique_ptr<flag[]> want_;
        void* ctx_ = nullptr;
        void (*call_)(void*, std::size_t) = nullptr;
        counter_u epoch_;
        counter_i pending_;
        std::atomic<bool> stop_{false};
        std::atomic<int> exited_{0};
    };

}    // namespace chalpx
