//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Run a batch of loops (part of a time step, graph_batch from steps.hpp) on
// both core classes at once, and learn how to run it. No HPX in this file:
// the caller passes a launch function, as for split_runner.
//
// An item assigned to one class is run only by that class, and stealing
// stays inside the class. The graph only adds the order in which each core
// works through the loops:
//   * every loop has a plan (from its loop_learner: LITTLE share, scheme,
//     grain, writers), so it has a big part and a LITTLE part;
//   * every core scans the batch and works on the first part that is ready
//     (all loops it depends on are complete) and still has work for it. Big
//     cores scan in program order; LITTLE cores, by default, from the end,
//     so with two independent loops the classes start on different ones;
//   * a core with nothing to do in a loop (its class has no part, or the
//     plan leaves it out as a writer) moves on to the next ready loop, so
//     cores a plan leaves idle run other loops;
//   * a loop is complete when its last item is done; the loops waiting for
//     it then become ready.
//
// With one loop this is exactly split_runner; with two independent loops
// and shares (0, 1) each class runs one loop. graph_learner chooses the
// share of every loop in the graph (a loop that runs alongside others is
// often best on one class only) and falls back to running the loops one
// after the other whenever that is faster.

#pragma once

#include <chalpx/split.hpp>
#include <chalpx/steal.hpp>
#include <chalpx/steps.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace chalpx {

    // what a core does while it waits for a loop to become ready
    inline void relax(int spins)
    {
        if (spins < 64)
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

    struct graph_stats
    {
        double wall_s = 0;
        std::vector<double> start_s,
            done_s;    // per node: first item started, last item done
        std::vector<std::uint32_t>
            items[2];                 // per node: items given to each class
        double wait_s[2] = {0, 0};    // per class: core-seconds spent waiting
        double busy_s[2] = {0, 0};    // per class: core-seconds running items
        double class_done_s[2] = {
            0, 0};    // per class: when its last core was done
        int overlapped =
            0;    // nodes that started before an earlier node was done
    };

    class graph_runner
    {
    public:
        explicit graph_runner(std::vector<member> ms, steal_policy sp = {})
          : ms_(std::move(ms))
          , sp_(sp)
        {
            std::stable_sort(
                ms_.begin(), ms_.end(), [](member const& a, member const& b) {
                    return ci(a.cls) != ci(b.cls) ? ci(a.cls) < ci(b.cls) :
                                                    a.cluster < b.cluster;
                });
            for (int c = 0; c != 2; ++c)
            {
                lo_[c] = hi_[c] = 0;
                bool started = false;
                cl_[c].clear();
                for (std::size_t k = 0; k != ms_.size(); ++k)
                    if (ci(ms_[k].cls) == c)
                    {
                        if (!started)
                            lo_[c] = k;
                        started = true;
                        hi_[c] = k + 1;
                        cl_[c].push_back(ms_[k].cluster);
                    }
            }
        }

        std::vector<member> const& members() const
        {
            return ms_;
        }
        std::size_t count(core_class c) const
        {
            return hi_[ci(c)] - lo_[ci(c)];
        }

        // Run every node of b once. plans[j] = node j's plan (make_first,
        // active_mask, layout, grain as split_runner reads them). chunk[j]
        // = node j's chunk (items per take when the plan says 0).
        // little_reverse: LITTLE cores scan the nodes from the last.
        template <typename Launch>
        graph_stats run(graph_batch const& b,
            std::vector<split_plan> const& plans,
            std::vector<std::uint32_t> const& chunk, bool little_reverse,
            Launch&& launch)
        {
            std::size_t const N = b.nodes.size();
            graph_stats s;
            s.start_s.assign(N, 0);
            s.done_s.assign(N, 0);
            s.items[0].assign(N, 0);
            s.items[1].assign(N, 0);
            prepare(N);
            // ---- the parts of every node
            for (std::size_t j = 0; j != N; ++j)
            {
                node_state& x = *nodes_[j];
                graph_node const& g = b.nodes[j];
                split_plan const& p = plans[j];
                std::vector<std::uint32_t> const first =
                    make_first(ms_, p, g.n);
                x.on = active_mask(ms_, p);
                std::uint32_t const nb = first[hi_[0]];
                x.remaining.store(g.n, std::memory_order_relaxed);
                x.done.store(g.n == 0, std::memory_order_relaxed);
                x.started.store(false, std::memory_order_relaxed);
                x.t_start = 0;
                x.t_done = 0;
                x.preds = g.preds;
                for (int c = 0; c != 2; ++c)
                {
                    part_slice& pt = x.part[c];
                    pt.items = 0;
                    pt.base = c == 0 ? 0 : nb;
                    pt.loop = nullptr;
                    pt.dealt = false;
                    pt.g = p.grain[c] ? p.grain[c] :
                                        std::max<std::uint32_t>(1, chunk[j]);
                    if (hi_[c] == lo_[c])
                        continue;
                    pt.items = first[hi_[c]] - first[lo_[c]];
                    s.items[c][j] = pt.items;
                    if (!pt.items)
                        continue;
                    if (p.lay == layout::block)
                    {
                        pt.loop =
                            p.steal[c] ? x.stealing[c].get() : x.fixed[c].get();
                        pt.loop->reset(std::vector<std::uint32_t>(
                            first.begin() + std::ptrdiff_t(lo_[c]),
                            first.begin() + std::ptrdiff_t(hi_[c]) + 1));
                    }
                    else    // shared and striped: dealt from one counter (striped needs the
                    {    // whole loop on both classes at once, which a graph does not keep)
                        pt.dealt = true;
                        x.deal[c]->reset(pt.items);
                    }
                }
            }
            // start only the cores that have work in some node
            std::vector<std::size_t> ids;
            for (int c = 0; c != 2; ++c)
                for (std::size_t k = lo_[c]; k != hi_[c]; ++k)
                {
                    bool any = false;
                    for (std::size_t j = 0; j != N && !any; ++j)
                        any = nodes_[j]->part[c].items > 0 && nodes_[j]->on[k];
                    if (any)
                        ids.push_back(k);
                }
            for (std::size_t k = 0; k != ms_.size(); ++k)
                slots_[k] = slot{};
            double const t0 = clock_s();
            launch(ids,
                [&](std::size_t k) { member_loop(b, k, little_reverse, t0); });
            s.wall_s = clock_s() - t0;
            for (std::size_t j = 0; j != N; ++j)
            {
                s.start_s[j] = nodes_[j]->t_start;
                s.done_s[j] = nodes_[j]->t_done;
            }
            for (std::size_t j = 1; j != N; ++j)
            {
                double prev_done = 0;
                for (std::size_t i = 0; i != j; ++i)
                    prev_done = std::max(prev_done, s.done_s[i]);
                s.overlapped += s.start_s[j] < prev_done;
            }
            for (std::size_t k = 0; k != ms_.size(); ++k)
            {
                int const c = ci(ms_[k].cls);
                s.wait_s[c] += slots_[k].wait;
                s.busy_s[c] += slots_[k].busy;
                s.class_done_s[c] = std::max(s.class_done_s[c], slots_[k].end);
            }
            return s;
        }

    private:
        struct part_slice
        {
            std::uint32_t items = 0, base = 0, g = 1;
            class_loop* loop = nullptr;
            bool dealt = false;
        };
        struct node_state
        {
            alignas(64) std::atomic<std::uint32_t> remaining{0};
            alignas(64) std::atomic<bool> done{false};
            std::atomic<bool> started{false};
            double t_start = 0, t_done = 0;
            std::vector<int> preds;
            std::vector<char> on;
            part_slice part[2];
            std::unique_ptr<class_loop> stealing[2], fixed[2];
            std::unique_ptr<dealer> deal[2];
        };
        struct alignas(64) slot
        {
            double busy = 0, wait = 0, end = 0;
        };

        void prepare(std::size_t N)
        {
            while (nodes_.size() < N)
            {
                auto x = std::make_unique<node_state>();
                for (int c = 0; c != 2; ++c)
                {
                    if (cl_[c].empty())
                        continue;
                    x->stealing[c] = std::make_unique<class_loop>(
                        cl_[c], sp_.mode, sp_.half);
                    x->stealing[c]->set_count_per_take(sp_.count_per_take);
                    x->fixed[c] = std::make_unique<class_loop>(
                        cl_[c], victim_mode::none, false);
                    x->deal[c] = std::make_unique<dealer>();
                }
                nodes_.push_back(std::move(x));
            }
            if (!slots_ || slot_n_ < ms_.size())
            {
                slots_.reset(new slot[ms_.size() ? ms_.size() : 1]);
                slot_n_ = ms_.size();
            }
        }

        bool ready(node_state const& x) const
        {
            for (int p : x.preds)
                if (!nodes_[std::size_t(p)]->done.load(
                        std::memory_order_acquire))
                    return false;
            return true;
        }

        void member_loop(
            graph_batch const& b, std::size_t k, bool little_reverse, double t0)
        {
            int const c = ci(ms_[k].cls);
            int const self = int(k - lo_[c]);
            std::size_t const N = b.nodes.size();
            // nodes this core is finished with (nothing for it, or worked through)
            std::vector<char> finished(N, 0);
            std::size_t left = 0;
            for (std::size_t j = 0; j != N; ++j)
            {
                part_slice const& pt = nodes_[j]->part[c];
                bool const mine = pt.items > 0 && nodes_[j]->on[k];
                finished[j] = !mine;
                left += mine;
            }
            bool const rev = c == 1 && little_reverse;
            double busy = 0, wait = 0;
            double t_free =
                clock_s();    // since when this core has had nothing to do
            int spins = 0;
            while (left)
            {
                std::size_t pick = N;
                for (std::size_t q = 0; q != N; ++q)
                {
                    std::size_t const j = rev ? N - 1 - q : q;
                    if (!finished[j] && ready(*nodes_[j]))
                    {
                        pick = j;
                        break;
                    }
                }
                if (pick == N)
                {
                    relax(spins++);
                    continue;
                }
                spins = 0;
                node_state& x = *nodes_[pick];
                graph_node const& g = b.nodes[pick];
                part_slice& pt = x.part[c];
                double const t_in = clock_s();
                wait += t_in - t_free;
                if (!x.started.exchange(true, std::memory_order_acq_rel))
                    x.t_start = t_in - t0;
                // count the items this core ran and subtract them
                // ONCE, when the core has nothing more in this node (
                // subtracted after every take: one contended atomic per take
                // on a line all 20 cores write, which hurt small loops)
                std::uint32_t mine = 0;
                auto counted = [&](std::uint32_t lo, std::uint32_t hi) {
                    g.body(lo, hi);
                    mine += hi - lo;
                };
                if (pt.dealt)
                    x.deal[c]->work(
                        pt.g, [&](std::uint32_t lo, std::uint32_t hi) {
                            counted(pt.base + lo, pt.base + hi);
                        });
                else
                    pt.loop->work(self, pt.g, counted);
                if (mine &&
                    x.remaining.fetch_sub(mine, std::memory_order_acq_rel) ==
                        mine)
                {
                    x.t_done = clock_s() - t0;
                    x.done.store(true, std::memory_order_release);
                }
                t_free = clock_s();
                busy += t_free - t_in;
                finished[pick] = 1;
                --left;
            }
            // the call is over for this core when every node is done (a core
            // that leaves early would make the call look shorter than it is)
            slots_[k].busy = busy;
            slots_[k].end = clock_s() - t0;
            for (std::size_t j = 0; j != N; ++j)
                while (!nodes_[j]->done.load(std::memory_order_acquire))
                    relax(spins++);
            slots_[k].wait = wait;
        }

        std::vector<member> ms_;
        steal_policy sp_;
        std::size_t lo_[2] = {0, 0}, hi_[2] = {0, 0};
        std::vector<int> cl_[2];
        std::vector<std::unique_ptr<node_state>> nodes_;
        std::unique_ptr<slot[]> slots_;
        std::size_t slot_n_ = 0;
    };

    // ------------------------------------------------------------ learning
    // A graph point: run the batch one loop after the other ("seq", every loop
    // with its own best plan), or as a graph with LITTLE share f[j] per node
    // (the rest of each node's plan is its own learner's) and the LITTLE scan
    // order.
    struct graph_point
    {
        bool seq = false;
        bool reverse = true;
        std::vector<double> f;
        int fix =
            0;    // how many balance corrections led to this point (not saved)
    };

    inline std::string describe(graph_point const& p)
    {
        if (p.seq)
            return "one after the other";
        std::string s =
            p.reverse ? "graph, LITTLE from the end:" : "graph, same order:";
        char b[16];
        for (double x : p.f)
        {
            std::snprintf(b, sizeof b, " %.2f", x);
            s += b;
        }
        return s;
    }

    struct graph_learn_options
    {
        int probe_calls = 3;    // timed calls per point (after one untimed)
        double probe_min_s = 2e-3;    // and at least this much timed time
        int confirm_calls = 10;       // the final check of the best graph point
        double confirm_min_s = 20e-3;    // against "seq", by the median call
        int max_probes = 16;             //
        bool search = true;    // false: alone shares only (graph-alone)
        double relearn_drift =
            0.30;    // exploit: re-learn when the batch time moves this far
        int drift_windows = 3;
        double drift_window_s = 10e-3;
        bool model = true;    // the model point and balanced moves
        bool confirm_model =
            true;    // the confirm also measures the model point
    };

    // settings of graph learner v6 (40 points, best vs seq), for comparisons
    inline graph_learn_options graph_v6_options(graph_learn_options o = {})
    {
        o.max_probes = 40;
        o.confirm_model = false;
        return o;
    }

    // Learns the best graph point for one batch. Starts with
    //   seq, graph(alone shares, LITTLE from the end), graph(alone, same order)
    // and, if it knows how long each node takes on each class alone (tb, tl:
    // from the nodes' own learners), the MODEL point: the free nodes shared
    // out so that both classes have the same work, each node on the class
    // where it is relatively fastest (a compute loop on big, a stream loop on
    // LITTLE, one node split at the balance point). Then, for every node that
    // may run next to another one ("free" nodes), it tries share 0 and 1 (one
    // class only), then +-0.1 and +-0.05 around the best; a change is kept if
    // it is 0.5% faster. With the model, a move of one node is paired with a
    // move of the "balancer" (the node split at the balance point) that keeps
    // both classes' work equal, because a move of one node alone from a
    // balanced point only makes one class finish later. After every graph
    // point it also looks at when each class finished: if one finished
    // clearly later, the model is scaled by what was measured and the
    // balancer's share corrected (the next point tried). At the end the best
    // graph point and seq are measured again, longer, and the median decides.
    class graph_learner
    {
    public:
        struct tried
        {
            graph_point p;
            double t = 0;
            int stage = 0;    // 0 start, 1 search, 2 confirm
        };

        // tb[j], tl[j]: seconds node j takes on the big (LITTLE) class alone;
        // empty (or any <= 0): no model point, plain coordinate search
        graph_learner(std::vector<double> alone, std::vector<char> free,
            graph_learn_options o = {}, std::vector<double> tb = {},
            std::vector<double> tl = {})
          : alone_(std::move(alone))
          , free_(std::move(free))
          , o_(o)
          , tb_(std::move(tb))
          , tl_(std::move(tl))
        {
            model_ok_ = o_.model && tb_.size() == alone_.size() &&
                tl_.size() == alone_.size();
            for (std::size_t j = 0; model_ok_ && j != tb_.size(); ++j)
                model_ok_ = !free_[j] || (tb_[j] > 0 && tl_[j] > 0);
            if (model_ok_)
                model_ = model_shares(&balancer_);
            start();
        }

        // the model point's shares (empty: no model) and its balancer node (-1: none)
        std::vector<double> const& model() const
        {
            return model_;
        }
        int balancer() const
        {
            return balancer_;
        }

        bool done() const
        {
            return phase_ == 2;
        }
        graph_point next() const
        {
            return done() ? best_ : cur_;
        }
        graph_point const& best() const
        {
            return best_;
        }
        std::vector<tried> const& probes() const
        {
            return tried_;
        }
        int calls() const
        {
            return calls_;
        }
        int learning_calls() const
        {
            return learned_after_;
        }
        double learning_s() const
        {
            return learned_s_;
        }
        int relearns() const
        {
            return relearns_;
        }
        // the shares each node runs alone (what the graph search starts from)
        std::vector<double> const& alone() const
        {
            return alone_;
        }

        // the best point so far (in exploit: the chosen one). What
        // the plan file saves when a run ends before learning is done.
        graph_point const& best_so_far() const
        {
            return best_;
        }

        // start from a point a previous run had not confirmed yet
        // (it ended while learning): no search, only the confirm, with that
        // point, the model point and seq
        void preload_tentative(graph_point const& p)
        {
            tried_.clear();
            queue_.clear();
            best_graph_ = p;
            best_graph_t_ = 0;
            if (p.seq)
            {
                if (model_ok_)
                    best_graph_ = graph_at(model_, true);
                else
                    best_graph_ = graph_at(alone_, true);
            }
            start_confirm();
        }

        // start in exploit with a known point (from a plan file)
        void preload(graph_point const& p)
        {
            best_ = p;
            phase_ = 2;
            refs_.clear();
            win_t_ = 0;
            win_n_ = 0;
            strikes_ = 0;
        }

        // wall_s: the batch's time; big_s, little_s: when each class finished
        // its parts (graph runs; < 0: not known). The finish times let the
        // learner correct the balance of a point in one step.
        void observe(double wall_s, double big_s = -1, double little_s = -1)
        {
            ++calls_;
            if (phase_ != 2)
                spent_ += wall_s;
            if (phase_ == 2)
            {
                watch(wall_s);
                return;
            }
            if (++in_probe_ > 1)
            {
                ++probe_n_;
                probe_time_ += wall_s;
                if (wall_s < probe_best_)
                {
                    probe_cd_[0] = big_s;
                    probe_cd_[1] = little_s;
                }
                probe_best_ = std::min(probe_best_, wall_s);
                probe_t_.push_back(wall_s);
            }
            bool const confirm = phase_ == 1;
            int const need_n = confirm ? o_.confirm_calls : o_.probe_calls;
            double const need_t = confirm ? o_.confirm_min_s : o_.probe_min_s;
            if (probe_n_ >= need_n && probe_time_ >= need_t)
                end_probe();
        }

    private:
        static graph_point seq_point()
        {
            graph_point p;
            p.seq = true;
            return p;
        }
        graph_point graph_at(std::vector<double> f, bool rev) const
        {
            graph_point p;
            p.f = std::move(f);
            p.reverse = rev;
            return p;
        }
        static bool same(graph_point const& a, graph_point const& b)
        {
            if (a.seq || b.seq)
                return a.seq == b.seq;
            if (a.reverse != b.reverse || a.f.size() != b.f.size())
                return false;
            for (std::size_t i = 0; i != a.f.size(); ++i)
                if (std::fabs(a.f[i] - b.f[i]) > 1e-6)
                    return false;
            return true;
        }
        bool was_tried(graph_point const& p) const
        {
            for (auto const& t : tried_)
                if (t.stage != 2 && same(t.p, p))
                    return true;
            return false;
        }

        void start()
        {
            phase_ = 0;
            tried_.clear();
            queue_.clear();
            best_ = seq_point();
            t_best_ = std::numeric_limits<double>::infinity();
            best_graph_t_ = t_best_;
            step_i_ = 0;
            node_i_ = 0;
            queue_ = {
                seq_point(), graph_at(alone_, true), graph_at(alone_, false)};
            if (model_ok_ && o_.search)
                queue_.push_back(graph_at(model_, true));
            next_probe();
        }

        void begin_probe(graph_point const& p)
        {
            cur_ = p;
            in_probe_ = 0;
            probe_n_ = 0;
            probe_time_ = 0;
            probe_best_ = std::numeric_limits<double>::infinity();
            probe_t_.clear();
            probe_cd_[0] = probe_cd_[1] = -1;
        }

        static double median(std::vector<double> v)
        {
            if (v.empty())
                return std::numeric_limits<double>::infinity();
            std::sort(v.begin(), v.end());
            std::size_t const n = v.size();
            return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
        }

        void end_probe()
        {
            if (phase_ == 1)
            {
                double const t = median(probe_t_);
                tried_.push_back({cur_, t, 2});
                confirm_t_.push_back(t);
                if (confirm_t_.size() < confirm_.size())
                {
                    begin_probe(confirm_[confirm_t_.size()]);
                    return;
                }
                // the fastest by median; a tie (0.5%) keeps "seq" (the simpler
                // plan), which is always the last one confirmed
                std::size_t pick = 0;
                for (std::size_t i = 1; i != confirm_t_.size(); ++i)
                    if (confirm_t_[i] < confirm_t_[pick])
                        pick = i;
                std::size_t const sq = confirm_t_.size() - 1;
                if (confirm_t_[sq] * 0.995 <= confirm_t_[pick])
                    pick = sq;
                best_ = confirm_[pick];
                finish();
                return;
            }
            tried_.push_back(
                {cur_, probe_best_, phase_ == 0 && tried_.size() < 3 ? 0 : 1});
            if (probe_best_ < t_best_ * 0.995)
            {
                best_ = cur_;
                t_best_ = probe_best_;
            }
            if (!cur_.seq && probe_best_ < best_graph_t_ * 0.995)
            {
                best_graph_ = cur_;
                best_graph_t_ = probe_best_;
            }
            correct_balance();
            next_probe();
        }

        // After a graph point: if one class finished clearly later, scale the
        // model's work per class by what was measured and set the balancer's
        // share so that both would finish together; that point is tried next
        // (at most 3 corrections in a row).
        void correct_balance()
        {
            if (!model_ok_ || balancer_ < 0 || cur_.seq || cur_.fix >= 3 ||
                probe_cd_[0] <= 0 || probe_cd_[1] <= 0)
                return;
            double const tb = probe_cd_[0], tl = probe_cd_[1];
            if (std::fabs(tb - tl) < 0.02 * std::max(tb, tl))
                return;
            double B, L;
            loads(cur_.f, -1, B, L);
            if (B <= 0 || L <= 0)
                return;
            double const kb = tb / B,
                         kl = tl / L;    // measured / model, per class
            std::size_t const b = std::size_t(balancer_);
            double Br, Lr;
            loads(cur_.f, balancer_, Br, Lr);
            // kb (Br + (1 - x) tb_b) = kl (Lr + x tl_b)
            double const x =
                (kb * (Br + tb_[b]) - kl * Lr) / (kb * tb_[b] + kl * tl_[b]);
            graph_point q = cur_;
            q.f[b] = std::round(std::clamp(x, 0.0, 1.0) * 200) / 200;
            q.fix = cur_.fix + 1;
            if (std::fabs(q.f[b] - cur_.f[b]) < 0.004 || was_tried(q))
                return;
            queue_.insert(queue_.begin(), q);
        }

        // the next search point: node by node, step by step
        bool push_search()
        {
            if (!o_.search ||
                best_graph_t_ == std::numeric_limits<double>::infinity())
                return false;
            static constexpr double steps[] = {
                -1.0, 0.1, 0.05};    // -1: the two ends
            std::size_t const N = alone_.size();
            while (step_i_ < 3)
            {
                while (node_i_ < N)
                {
                    std::size_t const j = node_i_++;
                    if (!free_[j])
                        continue;
                    bool pushed = false;
                    std::vector<double> cand;
                    if (steps[step_i_] < 0)
                        cand = {0.0, 1.0};
                    else
                        cand = {best_graph_.f[j] - steps[step_i_],
                            best_graph_.f[j] + steps[step_i_]};
                    for (double f : cand)
                    {
                        if (f < -1e-9 || f > 1 + 1e-9)
                            continue;
                        graph_point q = best_graph_;
                        q.f[j] = std::clamp(f, 0.0, 1.0);
                        if (model_ok_ && balancer_ >= 0 && int(j) != balancer_)
                            rebalance(q.f);
                        if (!was_tried(q))
                        {
                            queue_.push_back(q);
                            pushed = true;
                        }
                    }
                    if (pushed)
                        return true;
                }
                node_i_ = 0;
                ++step_i_;
            }
            return false;
        }

        // the free nodes' work per class at shares f (seconds, the model)
        void loads(
            std::vector<double> const& f, int skip, double& B, double& L) const
        {
            B = L = 0;
            for (std::size_t j = 0; j != f.size(); ++j)
                if (free_[j] && int(j) != skip)
                {
                    B += (1 - f[j]) * tb_[j];
                    L += f[j] * tl_[j];
                }
        }

        // set the balancer's share so that both classes have the same work
        void rebalance(std::vector<double>& f) const
        {
            std::size_t const b = std::size_t(balancer_);
            double B, L;
            loads(f, balancer_, B, L);
            double const x = (B + tb_[b] - L) / (tb_[b] + tl_[b]);
            f[b] = std::round(std::clamp(x, 0.0, 1.0) * 200) /
                200;    // steps of 0.005
        }

        // Every free node starts on big; move them to LITTLE, the one whose
        // LITTLE time is smallest per big time saved first, until both
        // classes have the same work (the last one moved is split: the
        // balancer). Nodes that never run next to another keep their alone share.
        std::vector<double> model_shares(int* balancer) const
        {
            std::size_t const N = alone_.size();
            std::vector<double> f = alone_;
            std::vector<std::size_t> order;
            for (std::size_t j = 0; j != N; ++j)
                if (free_[j])
                {
                    f[j] = 0;
                    order.push_back(j);
                }
            std::stable_sort(
                order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                    return tl_[a] / tb_[a] < tl_[b] / tb_[b];
                });
            double B, L;
            loads(f, -1, B, L);
            *balancer = -1;
            for (std::size_t j : order)
            {
                if (B - tb_[j] >= L + tl_[j])
                {
                    f[j] = 1;
                    B -= tb_[j];
                    L += tl_[j];
                    continue;
                }
                double const x = (B - L) / (tb_[j] + tl_[j]);
                f[j] = std::round(std::clamp(x, 0.0, 1.0) * 200) / 200;
                *balancer = int(j);
                break;
            }
            if (*balancer < 0 && !order.empty())
                *balancer = int(order.back());
            return f;
        }

        void next_probe()
        {
            for (;;)
            {
                while (!queue_.empty())
                {
                    graph_point const p = queue_.front();
                    queue_.erase(queue_.begin());
                    if (!was_tried(p))
                    {
                        begin_probe(p);
                        return;
                    }
                }
                if (int(tried_.size()) < o_.max_probes && push_search())
                    continue;
                break;
            }
            // confirm: the best graph point (and, the model point)
            // against seq
            if (best_graph_t_ < std::numeric_limits<double>::infinity())
            {
                start_confirm();
                return;
            }
            finish();
        }

        void start_confirm()
        {
            phase_ = 1;
            confirm_ = {best_graph_};
            if (o_.confirm_model && model_ok_ && o_.search)
            {
                graph_point const m = graph_at(model_, true);
                if (!same(m, best_graph_))
                    confirm_.push_back(m);
            }
            confirm_.push_back(seq_point());
            confirm_t_.clear();
            begin_probe(confirm_[0]);
        }

        void finish()
        {
            phase_ = 2;
            if (!learned_after_)
            {
                learned_after_ = calls_;
                learned_s_ = spent_;
            }
            refs_.clear();
            win_t_ = 0;
            win_n_ = 0;
            strikes_ = 0;
        }

        // exploit: windows of >= 10 ms against the median of the first three
        void watch(double wall_s)
        {
            if (o_.relearn_drift <= 0)
                return;
            win_t_ += wall_s;
            ++win_n_;
            if (win_t_ < o_.drift_window_s || win_n_ < 3)
                return;
            double const t = win_t_ / win_n_;
            win_t_ = 0;
            win_n_ = 0;
            if (refs_.size() < 3)
            {
                refs_.push_back(t);
                if (refs_.size() == 3)
                    ref_ = median(refs_);
                return;
            }
            strikes_ = std::fabs(t - ref_) > o_.relearn_drift * ref_ ?
                strikes_ + 1 :
                0;
            if (strikes_ >= o_.drift_windows)
            {
                ++relearns_;
                start();
            }
        }

        std::vector<double> alone_;
        std::vector<char> free_;
        graph_learn_options o_;
        std::vector<double> tb_, tl_, model_;
        bool model_ok_ = false;
        int balancer_ = -1;
        int phase_ = 0;    // 0 search, 1 confirm, 2 exploit
        graph_point best_, cur_, best_graph_;
        double t_best_ = 0, best_graph_t_ = 0;
        std::vector<graph_point> queue_;
        std::vector<tried> tried_;
        std::vector<graph_point> confirm_;
        std::vector<double> confirm_t_;
        std::size_t step_i_ = 0, node_i_ = 0;
        int in_probe_ = 0, probe_n_ = 0, calls_ = 0, learned_after_ = 0,
            relearns_ = 0;
        double probe_time_ = 0, probe_best_ = 0, spent_ = 0, learned_s_ = 0;
        std::vector<double> probe_t_;
        double probe_cd_[2] = {-1, -1};
        double win_t_ = 0, ref_ = 0;
        int win_n_ = 0, strikes_ = 0;
        std::vector<double> refs_;
    };

    // Which nodes of a batch may run next to another one ("free")? Node j is
    // free if some other node is neither before nor after it in the graph.
    inline std::vector<char> free_nodes(graph_batch const& b)
    {
        std::size_t const N = b.nodes.size();
        std::vector<std::vector<char>> before(
            N, std::vector<char>(N, 0));    // before[j][i]: i before j
        for (std::size_t j = 0; j != N; ++j)
            for (int p : b.nodes[j].preds)
            {
                before[j][std::size_t(p)] = 1;
                for (std::size_t i = 0; i != N; ++i)
                    if (before[std::size_t(p)][i])
                        before[j][i] = 1;
            }
        std::vector<char> f(N, 0);
        for (std::size_t j = 0; j != N; ++j)
            for (std::size_t i = 0; i != N; ++i)
                if (i != j && !before[j][i] && !before[i][j])
                    f[j] = 1;
        return f;
    }

}    // namespace chalpx
