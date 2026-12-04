//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// NPB IS (integer sort: ranking keys by bucket sort), ported from NPB-CPP's
// NPB-OMP/IS/is.cpp with USE_BUCKETS (MIT, GMAP/PUCRS; originally NASA
// NPB 3.4).
// The original's rank(), per OpenMP thread:
//   count keys per bucket (each thread its part of the keys)   npb-is-count
//   bucket_ptrs from the counts of all threads                  a statement
//   move each key into its bucket                               npb-is-scatter
//   per bucket: count each key value, prefix sums               npb-is-rank
// Here a "thread" of the original is an ITEM: a fixed block of keys, so the
// keys land in the same places whoever runs the block. The prefix sums over
// (blocks x buckets) are a statement, as the original's per-thread loops.
// One step = one rank() call (NPB's 10 iterations = 10 steps), with the
// official partial verification after every step and the full verification
// (the keys sorted) at the end.

#include "suites.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>

namespace suites {

    namespace {
        constexpr int IS_ITERS = 10;
        constexpr int TEST_N = 5;
        constexpr int IS_BLOCKS = 256;    // items of the key loops
    }

    struct is_keys
    {
        std::vector<int> k;
        std::uint32_t per = 0, n = 0;    // keys per block, keys
    };
    struct is_counts    // blocks x buckets (counts, then each block's start in each bucket)
    {
        std::vector<int> c;
        std::uint32_t nb = 0;    // buckets
    };
    struct is_buckets
    {
        std::vector<int> ptr;          // end of bucket j in key_buff2 (the original's bucket_ptrs)
        int shift = 0, per_bucket = 0;    // key >> shift = bucket; keys per bucket
    };
    struct is_ranks
    {
        std::vector<int> r;    // key_buff1: rank of each key value
    };

    struct is_state
    {
        char cls = 'B';
        int total_log2 = 25, max_key_log2 = 21, buckets_log2 = 10;
        int num_keys = 0, max_key = 0, num_buckets = 0;
        int test_index[TEST_N] = {}, test_rank[TEST_N] = {}, partial[TEST_N] = {};
        is_keys key_array, key_buff2;
        is_counts cnt;
        is_buckets bk;
        is_ranks kb1;
        int iteration = 1, passed = 0, steps = 0;
    };

    // ------------------------------------------------------------ loops
    [[gnu::noinline]] CHALPX_LOOP("npb-is-count") void is_count_items(
        is_keys const& keys, is_buckets const& bk, is_counts& cnt, std::uint32_t b, std::uint32_t e)
    {
        int const sh = bk.shift;
        for (std::uint32_t blk = b; blk != e; ++blk)
        {
            int* w = cnt.c.data() + std::size_t(blk) * cnt.nb;
            std::fill(w, w + cnt.nb, 0);
            std::uint32_t const i0 = blk * keys.per, i1 = std::min(keys.n, i0 + keys.per);
            int const* __restrict k = keys.k.data();
            for (std::uint32_t i = i0; i < i1; ++i)
                w[k[i] >> sh]++;
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-is-scatter") void is_scatter_items(
        is_keys const& keys, is_buckets const& bk, is_counts const& start, is_keys& out, std::uint32_t b, std::uint32_t e)
    {
        thread_local std::vector<int> ptr;
        int const sh = bk.shift;
        for (std::uint32_t blk = b; blk != e; ++blk)
        {
            int const* s = start.c.data() + std::size_t(blk) * start.nb;
            ptr.assign(s, s + start.nb);
            std::uint32_t const i0 = blk * keys.per, i1 = std::min(keys.n, i0 + keys.per);
            int const* __restrict k = keys.k.data();
            int* __restrict o = out.k.data();
            for (std::uint32_t i = i0; i < i1; ++i)
            {
                int const key = k[i];
                o[ptr[std::size_t(key >> sh)]++] = key;
            }
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-is-rank") void is_rank_items(
        is_keys const& kb2, is_buckets const& bk, is_ranks& kb1, std::uint32_t b, std::uint32_t e)
    {
        int* __restrict r = kb1.r.data();
        int const* __restrict k2 = kb2.k.data();
        for (std::uint32_t i = b; i != e; ++i)
        {
            int const k1 = int(i) * bk.per_bucket;
            int const k2e = k1 + bk.per_bucket;
            for (int k = k1; k < k2e; k++)
                r[k] = 0;
            int const m = i > 0 ? bk.ptr[i - 1] : 0;
            for (int k = m; k < bk.ptr[i]; k++)
                r[k2[k]]++;
            r[k1] += m;
            for (int k = k1 + 1; k < k2e; k++)
                r[k] += r[k - 1];
        }
    }

    // ------------------------------------------------------------ statements
    static void is_before(is_state& s)
    {
        int const it = s.iteration;
        s.key_array.k[std::size_t(it)] = it;
        s.key_array.k[std::size_t(it + IS_ITERS)] = s.max_key - it;
        for (int i = 0; i < TEST_N; i++)
            s.partial[i] = s.key_array.k[std::size_t(s.test_index[i])];
    }

    // the original's bucket_ptrs, per block: where block t's keys of bucket
    // j start = all keys of buckets < j, plus block < t's keys of bucket j
    static void is_offsets(is_state& s)
    {
        int const nb = s.num_buckets, nt = int(s.cnt.c.size() / std::size_t(nb));
        std::vector<int> total(std::size_t(nb), 0);
        for (int t = 0; t < nt; ++t)
            for (int j = 0; j < nb; ++j)
                total[std::size_t(j)] += s.cnt.c[std::size_t(t) * std::size_t(nb) + std::size_t(j)];
        int base = 0;
        for (int j = 0; j < nb; ++j)
        {
            int run = base;
            for (int t = 0; t < nt; ++t)
            {
                int& c = s.cnt.c[std::size_t(t) * std::size_t(nb) + std::size_t(j)];
                int const here = c;
                c = run;
                run += here;
            }
            base += total[std::size_t(j)];
            s.bk.ptr[std::size_t(j)] = base;
        }
    }

    static void is_partial_verify(is_state& s)
    {
        int const it = s.iteration;
        for (int i = 0; i < TEST_N; i++)
        {
            int const k = s.partial[i];
            if (0 < k && k <= s.num_keys - 1)
            {
                int const key_rank = s.kb1.r[std::size_t(k - 1)];
                int want = 0;
                switch (s.cls)
                {
                case 'S': want = i <= 2 ? s.test_rank[i] + it : s.test_rank[i] - it; break;
                case 'W': want = i < 2 ? s.test_rank[i] + (it - 2) : s.test_rank[i] - it; break;
                case 'A': want = i <= 2 ? s.test_rank[i] + (it - 1) : s.test_rank[i] - (it - 1); break;
                case 'B': want = (i == 1 || i == 2 || i == 4) ? s.test_rank[i] + it : s.test_rank[i] - it; break;
                default: want = i <= 2 ? s.test_rank[i] + it : s.test_rank[i] - it; break;    // C
                }
                if (key_rank == want)
                    s.passed++;
            }
        }
        ++s.steps;
        s.iteration = s.iteration % IS_ITERS + 1;    // 1..10, again (timing runs go on)
    }

    CHALPX_STEP("npb-is") void is_step(step_runner& R, is_state& s)
    {
        is_before(s);
        R.loop("npb-is-count", std::uint32_t(IS_BLOCKS), is_count_items, s.key_array, s.bk, s.cnt);
        is_offsets(s);
        R.loop("npb-is-scatter", std::uint32_t(IS_BLOCKS), is_scatter_items, s.key_array, s.bk, s.cnt, s.key_buff2);
        R.loop("npb-is-rank", std::uint32_t(s.num_buckets), is_rank_items, s.key_buff2, s.bk, s.kb1);
        is_partial_verify(s);
        R.end();
    }

    // ------------------------------------------------------------ setup (the original's)
    static void is_setup(is_state& s, char cls)
    {
        static int const S_i[] = {48427, 17148, 23627, 62548, 4431}, S_r[] = {0, 18, 346, 64917, 65463};
        static int const W_i[] = {357773, 934767, 875723, 898999, 404505}, W_r[] = {1249, 11698, 1039987, 1043896, 1048018};
        static int const A_i[] = {2112377, 662041, 5336171, 3642833, 4250760}, A_r[] = {104, 17523, 123928, 8288932, 8388264};
        static int const B_i[] = {41869, 812306, 5102857, 18232239, 26860214}, B_r[] = {33422937, 10244, 59149, 33135281, 99};
        static int const C_i[] = {44172927, 72999161, 74326391, 129606274, 21736814},
                         C_r[] = {61147, 882988, 266290, 133997595, 133525895};
        int const *ti = B_i, *tr = B_r;
        s.cls = cls;
        switch (cls)
        {
        case 'S': s.total_log2 = 16; s.max_key_log2 = 11; s.buckets_log2 = 9; ti = S_i; tr = S_r; break;
        case 'W': s.total_log2 = 20; s.max_key_log2 = 16; s.buckets_log2 = 10; ti = W_i; tr = W_r; break;
        case 'A': s.total_log2 = 23; s.max_key_log2 = 19; s.buckets_log2 = 10; ti = A_i; tr = A_r; break;
        case 'C': s.total_log2 = 27; s.max_key_log2 = 23; s.buckets_log2 = 10; ti = C_i; tr = C_r; break;
        default: s.cls = 'B'; s.total_log2 = 25; s.max_key_log2 = 21; s.buckets_log2 = 10; break;
        }
        for (int i = 0; i < TEST_N; ++i)
        {
            s.test_index[i] = ti[i];
            s.test_rank[i] = tr[i];
        }
        s.num_keys = 1 << s.total_log2;
        s.max_key = 1 << s.max_key_log2;
        s.num_buckets = 1 << s.buckets_log2;
        s.key_array.k.assign(std::size_t(s.num_keys), 0);
        s.key_array.n = std::uint32_t(s.num_keys);
        s.key_array.per = std::uint32_t((s.num_keys + IS_BLOCKS - 1) / IS_BLOCKS);
        s.key_buff2 = s.key_array;
        s.cnt.nb = std::uint32_t(s.num_buckets);
        s.cnt.c.assign(std::size_t(IS_BLOCKS) * std::size_t(s.num_buckets), 0);
        s.bk.shift = s.max_key_log2 - s.buckets_log2;
        s.bk.per_bucket = 1 << s.bk.shift;
        s.bk.ptr.assign(std::size_t(s.num_buckets), 0);
        s.kb1.r.assign(std::size_t(s.max_key), 0);
    }

    // create_seq: the original's sequence, generated serially (the
    // original's per-thread seeds give the same sequence)
    static void is_reset(is_state& s)
    {
        double seed = 314159265.00;
        double const a = 1220703125.00;
        int const k = s.max_key / 4;
        for (int i = 0; i < s.num_keys; i++)
        {
            double x = randlc(&seed, a);
            x += randlc(&seed, a);
            x += randlc(&seed, a);
            x += randlc(&seed, a);
            s.key_array.k[std::size_t(i)] = int(k * x);
        }
        s.iteration = 1;
        s.passed = 0;
        s.steps = 0;
    }

    // full_verify: put the keys in order with the ranks, check the order
    static bool is_full_verify(is_state& s)
    {
        std::vector<int> ranks = s.kb1.r;
        for (int j = 0; j < s.num_buckets; j++)
        {
            int const k1 = j > 0 ? s.bk.ptr[std::size_t(j - 1)] : 0;
            for (int i = k1; i < s.bk.ptr[std::size_t(j)]; i++)
            {
                int const k = --ranks[std::size_t(s.key_buff2.k[std::size_t(i)])];
                s.key_array.k[std::size_t(k)] = s.key_buff2.k[std::size_t(i)];
            }
        }
        long bad = 0;
        for (int i = 1; i < s.num_keys; i++)
            if (s.key_array.k[std::size_t(i - 1)] > s.key_array.k[std::size_t(i)])
                bad++;
        return bad == 0;
    }

    suite_program make_npb_is(char cls)
    {
        auto s = std::make_shared<is_state>();
        is_setup(*s, cls);
        suite_program P;
        P.name = "npb-is";
        P.what = std::string("NAS IS class ") + s->cls + ": integer sort (bucket sort ranking)";
        P.init = [s] { is_reset(*s); };
        P.step = [s](step_runner& R) {
            R.begin_step("npb-is");
            is_step(R, *s);
        };
        P.checksum = [s] {
            double c = 0;
            for (std::size_t k = 0; k < s->kb1.r.size(); k += 7)
                c += double(s->kb1.r[k]) * double(k % 13 + 1);
            return c + s->passed;
        };
        P.niter = IS_ITERS;
        P.verify = [s](bool& ok) {
            // NPB: 5 partial checks per iteration, plus the full check
            bool const full = is_full_verify(*s);
            int const passed = s->passed + (full ? 1 : 0);
            ok = passed == 5 * IS_ITERS + 1;
            char buf[200];
            std::snprintf(buf, sizeof buf, "%d of %d checks passed (partial %d, full sort %s)", passed,
                5 * IS_ITERS + 1, s->passed, full ? "ok" : "WRONG");
            return std::string(buf);
        };
        return P;
    }

}    // namespace suites
