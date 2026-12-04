//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A parallel loop over one class of cores whose workers steal from each
// other in a chosen victim order. No HPX in this file; callers start one
// member per worker (see pools.hpp and team.hpp).
//
// HPX's own scheduler orders victims radially by worker number and starts
// at a rotating offset, so it cannot prefer victims in the same cluster.
// This file provides that ordering:
//   none           static split, no stealing
//   flat           try every class-mate in turn
//   cluster_first  class-mates in the same cluster first, then the others
//
// Each member owns a contiguous range of the loop and takes chunks from its
// front; thieves take chunks from the back, so the owner keeps the data it
// touched most recently. One 64-bit atomic holds both ends of a range (begin
// in the low 32 bits, end in the high 32), so owner and thief never take the
// same chunk.
//
// Steal modes:
//   one chunk   the thief takes one chunk from the back and runs it
//   steal half  the thief takes half of what the victim has left, installs it
//               as its own range and becomes its owner, so others can steal
//               from it in turn: fewer steals and fewer CAS operations
//
// Because a range can be refilled, a worker that finds no work waits until
// every item is done, tracked by a shared counter of remaining items. Each
// member subtracts what it ran once, when its own range runs empty, so the
// shared cache line is written once per member and refill instead of once
// per chunk. set_count_per_take(true) restores per-chunk counting for
// overhead comparisons.
//
// The split need not be even: reset(first) gives member k the items
// [first[k], first[k+1]), e.g. more items to the cluster with more bandwidth.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <string>
#include <vector>

namespace chalpx {

    enum class victim_mode
    {
        none,
        flat,
        cluster_first,
        rotate    // flat list, but each search starts one victim further on:
                  // what HPX 2's own scheduler does
    };

    inline char const* name(victim_mode m)
    {
        return m == victim_mode::none ? "none" :
            m == victim_mode::flat    ? "flat" :
            m == victim_mode::rotate  ? "rotate" :
                                        "cluster";
    }

    // The members `self` tries, in order. cluster[k] = cluster of member k.
    //   flat:          self+1, self+2, ... (wrapping), everyone but self
    //   cluster_first: the same walk, but first only members with my
    //                  cluster, then only members of other clusters
    //   none:          nobody
    inline std::vector<int> victim_order(
        int self, std::vector<int> const& cluster, victim_mode m)
    {
        std::vector<int> v;
        int const n = int(cluster.size());
        if (m == victim_mode::none)
            return v;
        for (int pass = 0; pass != (m == victim_mode::cluster_first ? 2 : 1);
             ++pass)
            for (int i = 1; i != n; ++i)
            {
                int const k = (self + i) % n;
                bool const same =
                    cluster[std::size_t(k)] == cluster[std::size_t(self)];
                if (m == victim_mode::flat || (pass == 0) == same)
                    v.push_back(k);
            }
        return v;
    }

    struct steal_stats
    {
        std::uint64_t own = 0;             // chunks from my own range
        std::uint64_t stolen_local = 0;    // chunks stolen inside my cluster
        std::uint64_t stolen_remote =
            0;                             // chunks stolen from another cluster
        std::uint64_t failed_looks = 0;    // victims that had nothing
        std::uint64_t shared_writes =
            0;    // writes to the shared counter of remaining items
    };

    class class_loop
    {
    public:
        // cluster[k] = cluster of member k
        class_loop(
            std::vector<int> cluster, victim_mode m, bool steal_half = false)
          : cluster_(std::move(cluster))
          , mode_(m)
          , half_(steal_half)
          , ranges_(new slot[cluster_.size()])
          , stats_(new padded_stats[cluster_.size()])
        {
            for (int k = 0; k != size(); ++k)
                victims_.push_back(victim_order(k, cluster_,
                    m == victim_mode::rotate ? victim_mode::flat : m));
        }

        int size() const
        {
            return int(cluster_.size());
        }

        // Give member k the items [k*n/m, (k+1)*n/m). Call before members
        // start; clears the statistics.
        void reset(std::uint32_t n)
        {
            std::uint64_t const m = std::uint64_t(size());
            std::vector<std::uint32_t> first(std::size_t(size()) + 1);
            for (int k = 0; k <= size(); ++k)
                first[std::size_t(k)] = std::uint32_t(n * std::uint64_t(k) / m);
            reset(first);
        }

        // Uneven split: member k gets [first[k], first[k+1]).
        // first.size() == size() + 1, first[0] == 0, non-decreasing.
        void reset(std::vector<std::uint32_t> const& first)
        {
            for (int k = 0; k != size(); ++k)
            {
                ranges_[k].be.store(
                    pack(first[std::size_t(k)], first[std::size_t(k) + 1]),
                    std::memory_order_relaxed);
                stats_[k].s = {};
            }
            left_.n.store(std::int64_t(first.back() - first.front()),
                std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }

        bool steal_half() const
        {
            return half_;
        }

        // true = subtract from the shared counter after
        // every take, false = once per empty range (default)
        void set_count_per_take(bool v)
        {
            per_take_ = v;
        }

        // "late" tail stealing: a thief takes one chunk from
        // the back of a victim only while the victim has at least this many
        // items left (0 = always). Small leftovers stay with their owner, so
        // its rows stay in its cache.
        void set_min_left(std::uint32_t v)
        {
            min_left_ = v;
        }

        // Member `self` works until no member has anything left.
        // body(begin, end) runs items [begin, end).
        template <typename Body>
        void work(int self, std::uint32_t chunk, Body&& body)
        {
            steal_stats& st = stats_[self].s;
            std::uint32_t b, e;
            std::int64_t ran = 0;    // items run, not yet subtracted from left_
            auto flush = [&] {
                if (ran)
                {
                    left_.n.fetch_sub(ran, std::memory_order_acq_rel);
                    ++st.shared_writes;
                    ran = 0;
                }
            };
            for (;;)
            {
                while (take_front(ranges_[self].be, chunk, b, e))
                {
                    body(b, e);
                    ++st.own;
                    if (half_)
                    {
                        ran += std::int64_t(e - b);
                        if (per_take_)
                            flush();
                    }
                }
                flush();    // my range is empty: what I ran counts now
                bool found = false;
                auto const& vs = victims_[std::size_t(self)];
                std::size_t const start =
                    mode_ == victim_mode::rotate && !vs.empty() ?
                    stats_[self].offset++ % vs.size() :
                    0;
                for (std::size_t i = 0; i != vs.size(); ++i)
                {
                    int const v = vs[(start + i) % vs.size()];
                    if (half_ && take_half(ranges_[v].be, chunk, b, e))
                    {
                        // my range is empty, so no thief can be changing it:
                        // make the loot my own and go back to the owner loop
                        ranges_[self].be.store(
                            pack(b, e), std::memory_order_release);
                        ++(cluster_[std::size_t(v)] ==
                                    cluster_[std::size_t(self)] ?
                                st.stolen_local :
                                st.stolen_remote);
                        found = true;
                        break;
                    }
                    if (!half_ &&
                        take_back(ranges_[v].be, chunk, b, e, min_left_))
                    {
                        body(b, e);
                        ++(cluster_[std::size_t(v)] ==
                                    cluster_[std::size_t(self)] ?
                                st.stolen_local :
                                st.stolen_remote);
                        found = true;
                        break;    // after a steal, start again at my nearest victim
                    }
                    ++st.failed_looks;
                }
                if (found)
                    continue;
                // one chunk: ranges only shrink, so nothing will appear later.
                // steal half: a thief may still hold re-shared items; wait
                // until every item is done, looking again now and then.
                if (!half_ || left_.n.load(std::memory_order_acquire) <= 0)
                    return;
                std::this_thread::yield();
            }
        }

        steal_stats const& stats(int k) const
        {
            return stats_[k].s;
        }
        steal_stats total() const
        {
            steal_stats t;
            for (int k = 0; k != size(); ++k)
            {
                t.own += stats_[k].s.own;
                t.stolen_local += stats_[k].s.stolen_local;
                t.stolen_remote += stats_[k].s.stolen_remote;
                t.failed_looks += stats_[k].s.failed_looks;
                t.shared_writes += stats_[k].s.shared_writes;
            }
            return t;
        }
        std::vector<int> const& victims(int k) const
        {
            return victims_[std::size_t(k)];
        }

    private:
        static std::uint64_t pack(std::uint32_t b, std::uint32_t e)
        {
            return std::uint64_t(b) | (std::uint64_t(e) << 32);
        }

        // owner: [b, b+chunk) from the front
        static bool take_front(std::atomic<std::uint64_t>& r,
            std::uint32_t chunk, std::uint32_t& b, std::uint32_t& e)
        {
            std::uint64_t cur = r.load(std::memory_order_relaxed);
            for (;;)
            {
                std::uint32_t const lo = std::uint32_t(cur),
                                    hi = std::uint32_t(cur >> 32);
                if (lo >= hi)
                    return false;
                std::uint32_t const mid = hi - lo > chunk ? lo + chunk : hi;
                if (r.compare_exchange_weak(
                        cur, pack(mid, hi), std::memory_order_acq_rel))
                {
                    b = lo;
                    e = mid;
                    return true;
                }
            }
        }

        // thief: [e-chunk, e) from the back
        static bool take_back(std::atomic<std::uint64_t>& r,
            std::uint32_t chunk, std::uint32_t& b, std::uint32_t& e,
            std::uint32_t min_left = 0)
        {
            std::uint64_t cur = r.load(std::memory_order_relaxed);
            for (;;)
            {
                std::uint32_t const lo = std::uint32_t(cur),
                                    hi = std::uint32_t(cur >> 32);
                if (lo >= hi || hi - lo < min_left)
                    return false;
                std::uint32_t const mid = hi - lo > chunk ? hi - chunk : lo;
                if (r.compare_exchange_weak(
                        cur, pack(lo, mid), std::memory_order_acq_rel))
                {
                    b = mid;
                    e = hi;
                    return true;
                }
            }
        }

        // thief, steal half: the back half of what is left (at least one
        // chunk, all of it if less than two chunks are left)
        static bool take_half(std::atomic<std::uint64_t>& r,
            std::uint32_t chunk, std::uint32_t& b, std::uint32_t& e)
        {
            std::uint64_t cur = r.load(std::memory_order_relaxed);
            for (;;)
            {
                std::uint32_t const lo = std::uint32_t(cur),
                                    hi = std::uint32_t(cur >> 32);
                if (lo >= hi)
                    return false;
                std::uint32_t const len = hi - lo;
                std::uint32_t const take =
                    len < 2 * chunk ? len : std::max(chunk, len / 2);
                std::uint32_t const mid = hi - take;
                if (r.compare_exchange_weak(
                        cur, pack(lo, mid), std::memory_order_acq_rel))
                {
                    b = mid;
                    e = hi;
                    return true;
                }
            }
        }

        // one cache line each, so members don't slow each other down
        struct alignas(64) slot
        {
            std::atomic<std::uint64_t> be{0};
        };
        struct alignas(64) padded_stats
        {
            steal_stats s;
            std::size_t offset =
                0;    // rotate mode: where the next search starts
        };

        std::vector<int> cluster_;
        victim_mode mode_;
        bool half_ = false;
        bool per_take_ = false;
        std::uint32_t min_left_ = 0;
        struct alignas(64) counter
        {
            std::atomic<std::int64_t> n{
                0};    // items not yet done (steal half)
        };
        counter left_;
        std::vector<std::vector<int>> victims_;
        std::unique_ptr<slot[]> ranges_;
        std::unique_ptr<padded_stats[]> stats_;
    };

}    // namespace chalpx
