//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Sticky partitions and the quick (rate-based) learner.
//
// Two properties of search-based per-loop learning motivate this file:
//   * Searching is slow: a loop or batch is learned by trying many shares,
//     each for several calls, which can take hundreds of time steps.
//   * It ignores data placement: when every loop learns its own share and
//     cores steal, a core works on different rows in each loop and each
//     step, so its private cache contents are rarely reused. A static
//     schedule that gives each thread the same rows every time wins on
//     stencil codes for this reason.
//
// Both core classes still work, and stealing never crosses a class.
//
// Sticky partitions. All loops of one step with the same number of items
// form a group and share one plan, so item i goes to the same core in every
// loop of the step and in every step. No stealing (a stolen row is a row in
// the wrong cache). The plan changes only between steps and only while
// learning; after that it is fixed.
//
// Quick learner. Instead of searching for the share, measure it. Every call
// reports, for each group of cores (class x cluster), how many items its
// cores ran and how long they were busy: a rate in items per core-second.
// Giving every core items in proportion to its rate makes all cores finish
// together, which for a compute loop (whose rates do not depend on the
// split) is found in one step. For memory-bound loops the rates depend on
// the split, because the classes share memory bandwidth, so the update is
// damped and repeated until the weights settle. A short check then tries
// the share 0.08 either side and, for kinds that are not core-bound, each
// class alone; a point must be 1% faster to replace the balanced one.
// Because rates are measured per cluster, a cluster with a faster path to
// memory is used without extra search.
//
// Each program step is one round for a group: the plan is fixed during the
// round, the statistics of all the group's calls are summed, and the learner
// evaluates them at end_round. The round right after a plan change is not
// timed (the rows have just moved and their caches are cold), only the next.

#pragma once

#include <chalpx/kinds.hpp>
#include <chalpx/split.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace chalpx {

    struct quick_options
    {
        int max_balance = 8;     // balance updates at most
        double settle = 0.02;    // weights moving less than this: balanced
        double keep_old =
            0.3;    // damping: this much of the old weights is kept
        double step =
            0.08;    // the check: the LITTLE share this far either side
        bool ends =
            true;    // the check: each class alone (not for compute/latency)
        int timed = 2;    // timed rounds per checked point (after one untimed)
        double keep = 0.01;    // a checked point must be this much faster
        bool check = true;     // false: the balance point, no check (ablation)
        bool steal =
            false;    // false: sticky (no stealing); true: steal inside the class
        double relearn_drift =
            0.30;    // exploit: re-learn when a round's time moves this far ...
        int drift_rounds = 3;    // ... this many rounds in a row
        // optional extensions
        bool per_core =
            false;    // also learn a factor per core (members of one class x cluster differ)
        bool cusum =
            false;    // exploit: CUSUM on log(round time / reference) instead of the 30% rule
        double cusum_k = 0.025;    // slack: slowdowns under ~2.5% are ignored
        double cusum_h = 0.25;     // alarm when the sum passes this
        bool force =
            false;    // learn the balance for one core set only, no check (`only`)
        core_set only = core_set::both;
        bool share_trial =
            true;    // the check tries the share +-step (false: keep the balance point)
        bool try_steal =
            false;    // the check also tries the winner WITH stealing in the class: stick or steal
        // code versions (loops that registered more than
        // one): after the check, each version runs for 1 + `timed` rounds on
        // both classes at once; each class keeps the version with its best
        // measured rate (items per core-second), and its weights move by
        // the same factor
        int versions = 1;
        bool versions_two_phase =
            false;    // big's version first (both run it), then LITTLE's with big's fixed
        bool per_loop_steal =
            false;    // stick or steal decided per LOOP of the group (from the same trial)
        double loop_margin =
            0.01;    // a loop leaves the group's choice only when this much faster
        int version_rounds = 0;    // timed rounds per code version (0 = timed)
    };

    class quick_learner
    {
    public:
        enum class phase
        {
            balance,
            check,
            version,
            exploit
        };

        // ms: the members in the runner's order (call_stats index them so)
        quick_learner(std::vector<member> const& ms, quick_options o = {},
            loop_kind kind = loop_kind::unknown)
          : o_(o)
          , kind_(kind)
        {
            grp_.resize(ms.size());
            wk_.assign(ms.size(), 1.0);
            acc_items_k_.assign(ms.size(), 0.0);
            acc_busy_k_.assign(ms.size(), 0.0);
            for (std::size_t k = 0; k != ms.size(); ++k)
            {
                int const g = ci(ms[k].cls) * max_clusters +
                    std::clamp(ms[k].cluster, 0, max_clusters - 1);
                grp_[k] = g;
                ++cores_[g];
            }
            core_bound_ =
                kind == loop_kind::compute || kind == loop_kind::latency;
            // a first guess (the measured rates replace it after one round):
            // approximate per-core LITTLE/big speed by kind
            double const lw = kind == loop_kind::compute ? 0.4 :
                kind == loop_kind::latency               ? 0.7 :
                kind == loop_kind::unknown               ? 0.7 :
                                                           1.0;
            for (int g = 0; g != 2 * max_clusters; ++g)
                w_[g] = g < max_clusters ? 1.0 : lw;
            set_ = core_set::both;
            start_balance();
        }

        // the plan for this round
        split_plan const& plan() const
        {
            return plan_;
        }
        phase current_phase() const
        {
            return ph_;
        }
        bool learning() const
        {
            return ph_ != phase::exploit;
        }
        int rounds() const
        {
            return rounds_;
        }
        int learning_rounds() const
        {
            return learned_rounds_ ? learned_rounds_ : rounds_;
        }
        double learning_s() const
        {
            return learned_rounds_ ? learned_s_ : spent_;
        }
        int balance_updates() const
        {
            return updates_;
        }
        int relearns() const
        {
            return relearns_;
        }
        bool preloaded() const
        {
            return preloaded_;
        }
        double little_share() const
        {
            return share_of(plan_);
        }

        // warm start: start weights (per core, [class*max_clusters
        // + cluster]) from loops of the same kind that already learned.
        // Only before the first round.
        void set_start(double const* w)
        {
            if (rounds_ || preloaded_)
                return;
            for (int g = 0; g != 2 * max_clusters; ++g)
                if (w[g] > 0)
                    w_[g] = w[g];
            make_plan(w_, core_set::both);
            warm_started_ = true;
        }
        bool warm_started() const
        {
            return warm_started_;
        }
        // the learned per-core weights (exploit: what the plan uses)
        double const* weights() const
        {
            return w_;
        }
        core_set chosen_set() const
        {
            return set_;
        }

        // class specialisation: the plan with LITTLE share f
        // (0: big only, 1: LITTLE only), the cluster ratios as learned
        split_plan plan_at(double f) const
        {
            split_plan p = plan_;
            p.set = f <= 0.0005 ? core_set::big :
                f >= 0.9995     ? core_set::little :
                                  core_set::both;
            double w[2 * max_clusters];
            if (p.set == core_set::both)
                weights_at(f, w);
            else
                std::copy(w_, w_ + 2 * max_clusters, w);
            for (int c = 0; c != 2; ++c)
                for (int k = 0; k != max_clusters; ++k)
                    p.w[c][k] = w[c * max_clusters + k];
            return p;
        }
        // items per second of a whole class (all its cores), last measured;
        // 0 if never measured
        double class_rate(int c) const
        {
            double r = 0;
            for (int k = 0; k != max_clusters; ++k)
                r += cores_[c * max_clusters + k] *
                    std::max(0.0, rate_abs_[c * max_clusters + k]);
            return r;
        }

        // one call of loop `name` (per-loop times in the check)
        void observe(call_stats const& s, std::string const& name)
        {
            if (ph_ == phase::check && !cold_ && o_.per_loop_steal)
            {
                auto& v = loop_t_[name];
                if (v.size() < 2 * cand_.size() + 2)
                    v.resize(2 * cand_.size() + 2, 0.0);
                v[2 * ci_] += s.wall_s;
                v[2 * ci_ + 1] += 1;
            }
            observe(s);
        }
        // stick or steal for this loop (per_loop_steal), else the group's
        bool steal_for(std::string const& name) const
        {
            auto it = steal_loop_.find(name);
            return it == steal_loop_.end() ? steal_ : it->second;
        }

        // one call of this round
        void observe(call_stats const& s)
        {
            acc_wall_ += s.wall_s;
            ++acc_calls_;
            for (std::size_t k = 0; k != s.items.size() && k != grp_.size();
                 ++k)
            {
                acc_items_[grp_[k]] += double(s.items[k]);
                acc_busy_[grp_[k]] += s.busy_s[k];
                acc_items_k_[k] += double(s.items[k]);
                acc_busy_k_[k] += s.busy_s[k];
            }
        }

        // the round is over
        void end_round()
        {
            if (!acc_calls_)
                return;
            ++rounds_;
            double const wall = acc_wall_;
            if (ph_ != phase::exploit)
                spent_ += wall;
            double items[2 * max_clusters], busy[2 * max_clusters];
            for (int g = 0; g != 2 * max_clusters; ++g)
            {
                items[g] = acc_items_[g];
                busy[g] = acc_busy_[g];
                acc_items_[g] = acc_busy_[g] = 0;
            }
            std::vector<double> items_k = acc_items_k_, busy_k = acc_busy_k_;
            std::fill(acc_items_k_.begin(), acc_items_k_.end(), 0.0);
            std::fill(acc_busy_k_.begin(), acc_busy_k_.end(), 0.0);
            acc_wall_ = 0;
            acc_calls_ = 0;
            bool const cold = cold_;
            cold_ = false;
            // the rates as measured (used by the graph learner's model)
            for (int g = 0; g != 2 * max_clusters; ++g)
                if (!cold && items[g] > 0 && busy[g] > 0)
                    rate_abs_[g] = items[g] / busy[g];
                else if (rate_abs_[g] <= 0 && items[g] > 0 && busy[g] > 0)
                    rate_abs_[g] = items[g] / busy[g];
            switch (ph_)
            {
            case phase::balance:
                if (o_.per_core && !(cold && updates_ > 0))
                    update_core_factors(items, busy, items_k, busy_k);
                balance_round(cold, wall, items, busy);
                break;
            case phase::check:
                check_round(cold, wall);
                break;
            case phase::version:
                version_round(cold, items, busy);
                break;
            case phase::exploit:
                watch(wall);
                break;
            }
        }

        // start in exploit with a plan from a plan file
        void preload(split_plan const& p)
        {
            plan_ = p;
            steal_ = o_.try_steal ? p.steal[0] : o_.steal;
            ver_[0] = p.ver[0];
            ver_[1] = p.ver[1];
            ver_done_ = true;
            plan_.steal[0] = plan_.steal[1] = steal_;
            for (int c = 0; c != 2; ++c)
                for (int k = 0; k != max_clusters; ++k)
                    w_[c * max_clusters + k] = p.w[c][k];
            set_ = p.set;
            preloaded_ = true;
            enter_exploit();
        }

        std::string describe() const
        {
            char b[240];
            std::snprintf(b, sizeof b,
                "%s, LITTLE share %.3f, %s, %d rounds learning (%d balance updates, %d checked)%s",
                set_ == core_set::both    ? "both classes" :
                    set_ == core_set::big ? "big only" :
                                            "LITTLE only",
                share_of(plan_), steal_ ? "steal in class" : "sticky",
                learning_rounds(), updates_, int(cand_.size()),
                preloaded_        ? " [from plan file]" :
                    warm_started_ ? " [warm start from its kind]" :
                                    "");
            std::string r = b;
            if (relearns_)
                r += ", " + std::to_string(relearns_) + " relearns";
            if (o_.versions > 1)
                r += ", versions big v" + std::to_string(ver_[0]) +
                    " LITTLE v" + std::to_string(ver_[1]);
            if (!steal_loop_.empty())
            {
                r += ", per loop:";
                for (auto const& [n, st] : steal_loop_)
                    r += " " + n + (st ? "=steal" : "=stick");
            }
            if (o_.per_core)
            {
                double lo = 9, hi = 0;
                for (double x : wk_)
                {
                    lo = std::min(lo, x);
                    hi = std::max(hi, x);
                }
                char c[80];
                std::snprintf(c, sizeof c, ", core factors %.2f..%.2f", lo, hi);
                r += c;
            }
            return r;
        }

        // the LITTLE share of the items a plan gives (members as at construction)
        double share_of(split_plan const& p) const
        {
            if (p.set == core_set::big)
                return 0;
            if (p.set == core_set::little)
                return 1;
            double B = 0, L = 0;
            for (int k = 0; k != max_clusters; ++k)
            {
                B += cores_[k] * std::max(0.0, p.w[0][k]);
                L += cores_[max_clusters + k] * std::max(0.0, p.w[1][k]);
            }
            return B + L > 0 ? L / (B + L) : 0;
        }

    private:
        void make_plan(double const* w, core_set set)
        {
            plan_ = split_plan{};
            plan_.set = set;
            plan_.lay = layout::block;
            plan_.steal[0] = plan_.steal[1] = steal_;
            for (int c = 0; c != 2; ++c)
                for (int k = 0; k != max_clusters; ++k)
                    plan_.w[c][k] = w[c * max_clusters + k];
            if (o_.per_core)
                plan_.wk = wk_;
            plan_.ver[0] = std::uint8_t(ver_[0]);
            plan_.ver[1] = std::uint8_t(ver_[1]);
            cold_ = true;
        }

        // each core's rate relative to its group's, damped
        // like the group weights (a slow core, e.g. one shared with another
        // process, gets fewer items; its group-mates more)
        void update_core_factors(double const* items, double const* busy,
            std::vector<double> const& items_k,
            std::vector<double> const& busy_k)
        {
            for (std::size_t k = 0; k != wk_.size(); ++k)
            {
                int const g = grp_[k];
                // tiny rounds (a few microseconds per core) say more about noise than speed
                if (items[g] <= 0 || busy[g] <= 0 || items_k[k] <= 0 ||
                    busy_k[k] < 20e-6)
                    continue;
                // items per core-second: this core, and its group (class x cluster)
                double const gr = items[g] / busy[g];
                double const f =
                    std::clamp((items_k[k] / busy_k[k]) / gr, 0.5, 2.0);
                wk_[k] = o_.keep_old * wk_[k] + (1 - o_.keep_old) * f;
            }
            // keep each group's mean factor at 1
            double sum[2 * max_clusters] = {}, cnt[2 * max_clusters] = {};
            for (std::size_t k = 0; k != wk_.size(); ++k)
            {
                sum[grp_[k]] += wk_[k];
                cnt[grp_[k]] += 1;
            }
            for (std::size_t k = 0; k != wk_.size(); ++k)
                if (sum[grp_[k]] > 0)
                    wk_[k] *= cnt[grp_[k]] / sum[grp_[k]];
        }

        void start_balance()
        {
            ph_ = phase::balance;
            updates_ = 0;
            set_ = o_.force ? o_.only : core_set::both;
            steal_ = o_.steal;
            steal_tried_ = false;
            steal_loop_.clear();
            loop_t_.clear();
            make_plan(w_, set_);
        }

        // weights with the LITTLE class scaled so its share is f
        void weights_at(double f, double* out) const
        {
            double B = 0, L = 0;
            for (int k = 0; k != max_clusters; ++k)
            {
                B += cores_[k] * w_[k];
                L += cores_[max_clusters + k] * w_[max_clusters + k];
            }
            double const a = (L > 0 && f < 1) ? f * B / ((1 - f) * L) : 1.0;
            for (int g = 0; g != 2 * max_clusters; ++g)
                out[g] = g < max_clusters ? w_[g] : w_[g] * a;
        }

        void balance_round(
            bool cold, double wall, double const* items, double const* busy)
        {
            (void) wall;
            if (cold && updates_ > 0)
                return;    // the rows just moved: wait one round
            // new weights: per-core rates of the groups that ran (normalised
            // like the old weights: the same total over all cores)
            double rate[2 * max_clusters];
            double sum_old = 0, sum_new = 0;
            bool any = false;
            for (int g = 0; g != 2 * max_clusters; ++g)
            {
                rate[g] =
                    (items[g] > 0 && busy[g] > 0) ? items[g] / busy[g] : -1;
                if (rate[g] > 0 && cores_[g] > 0)
                {
                    sum_old += cores_[g] * w_[g];
                    sum_new += cores_[g] * rate[g];
                    any = true;
                }
            }
            if (!any)
            {
                begin_check();
                return;
            }
            core_set const keep_set = set_;
            double moved = 0;
            for (int g = 0; g != 2 * max_clusters; ++g)
            {
                if (rate[g] <= 0 || cores_[g] == 0)
                    continue;
                double const r = rate[g] * sum_old /
                    sum_new;    // same total as the old weights
                double const nw = o_.keep_old * w_[g] + (1 - o_.keep_old) * r;
                moved = std::max(
                    moved, std::fabs(nw - w_[g]) / std::max(w_[g], 1e-12));
                w_[g] = nw;
            }
            ++updates_;
            if (moved < o_.settle || updates_ >= o_.max_balance)
            {
                begin_check();
                return;
            }
            make_plan(w_, keep_set);
        }

        void begin_check()
        {
            base_f_ = share_of_w();
            cand_.clear();
            cand_t_.clear();
            int nb = 0, nl = 0;
            for (int k = 0; k != max_clusters; ++k)
            {
                nb += cores_[k];
                nl += cores_[max_clusters + k];
            }
            if (o_.force)
            {
                set_ = o_.only;
                make_plan(w_, set_);
                finish_check();
                return;
            }
            if (o_.check && nb > 0 &&
                nl > 0)    // nothing to check with one class only
            {
                cand_.push_back({base_f_, core_set::both, steal_});
                if (o_.share_trial)
                    for (double d : {-o_.step, o_.step})
                    {
                        double const f = base_f_ + d;
                        if (f > 0.02 && f < 0.98)
                            cand_.push_back({f, core_set::both, steal_});
                    }
                if (o_.ends && !core_bound_)
                {
                    cand_.push_back({0, core_set::big, steal_});
                    cand_.push_back({1, core_set::little, steal_});
                }
            }
            if (cand_.empty() && o_.try_steal)
                cand_.push_back({base_f_, core_set::both, steal_});
            if (cand_.size() <= 1 && !o_.try_steal)
            {
                set_ = core_set::both;
                make_plan(w_, set_);
                finish_check();
                return;
            }
            ph_ = phase::check;
            ci_ = 0;
            extended_ = false;
            start_candidate();
        }

        double share_of_w() const
        {
            double B = 0, L = 0;
            for (int k = 0; k != max_clusters; ++k)
            {
                B += cores_[k] * w_[k];
                L += cores_[max_clusters + k] * w_[max_clusters + k];
            }
            return B + L > 0 ? L / (B + L) : 0;
        }

        void start_candidate()
        {
            cand const& c = cand_[ci_];
            double w[2 * max_clusters];
            if (c.set == core_set::both)
                weights_at(c.f, w);
            else
                std::copy(w_, w_ + 2 * max_clusters, w);
            steal_ = c.steal;
            make_plan(w, c.set);
            timed_n_ = 0;
            timed_best_ = std::numeric_limits<double>::infinity();
        }

        void check_round(bool cold, double wall)
        {
            if (cold)
                return;
            timed_best_ = std::min(timed_best_, wall);
            if (++timed_n_ < o_.timed)
                return;
            cand_t_.push_back(timed_best_);
            ++ci_;
            if (ci_ < cand_.size())
            {
                start_candidate();
                return;
            }
            // all tried: the best; if it is a neighbour of the balance point,
            // one more step the same way (once)
            std::size_t pick = 0;
            for (std::size_t i = 1; i != cand_t_.size(); ++i)
                if (cand_t_[i] < cand_t_[pick] &&
                    cand_t_[i] < cand_t_[0] * (1 - o_.keep))
                    pick = i;
            if (!extended_ && pick != 0 && cand_[pick].set == core_set::both)
            {
                double const f = base_f_ + 2 * (cand_[pick].f - base_f_);
                extended_ = true;
                if (f > 0.02 && f < 0.98)
                {
                    cand_.push_back({f, core_set::both, cand_[pick].steal});
                    start_candidate();
                    return;
                }
            }
            // stick or steal? The winner once more, with
            // stealing in the class (or without, if it stole)
            if (o_.try_steal && !steal_tried_)
            {
                steal_tried_ = true;
                pre_steal_pick_ = pick;
                cand const w = cand_[pick];
                cand_.push_back({w.f, w.set, !w.steal});
                start_candidate();
                return;
            }
            cand const& c = cand_[pick];
            double w[2 * max_clusters];
            if (c.set == core_set::both)
                weights_at(c.f, w);
            else
                std::copy(w_, w_ + 2 * max_clusters, w);
            std::copy(w, w + 2 * max_clusters, w_);
            set_ = c.set;
            steal_ = c.steal;
            // per loop, from the last two candidates (the
            // winner before the trial and the same plan with stealing
            // flipped); only when the group's winner is one of them
            steal_loop_.clear();
            if (o_.per_loop_steal && steal_tried_ &&
                pre_steal_pick_ < cand_.size())
            {
                std::size_t const a = pre_steal_pick_, b = cand_.size() - 1;
                if (pick == a || pick == b)
                    for (auto const& [name, v] : loop_t_)
                    {
                        if (v.size() <= 2 * b + 1 || v[2 * a + 1] <= 0 ||
                            v[2 * b + 1] <= 0)
                            continue;
                        double const ta = v[2 * a] / v[2 * a + 1],
                                     tb = v[2 * b] / v[2 * b + 1];
                        bool const sa = cand_[a].steal, sb = cand_[b].steal;
                        // the faster one, by more than `keep`; else the group's choice
                        if (ta < tb * (1 - o_.loop_margin))
                            steal_loop_[name] = sa;
                        else if (tb < ta * (1 - o_.loop_margin))
                            steal_loop_[name] = sb;
                    }
            }
            loop_t_.clear();
            make_plan(w_, set_);
            finish_check();
        }

        void finish_check()
        {
            if (o_.versions <= 1 || ver_done_)
            {
                enter_exploit();
                return;
            }
            ph_ = phase::version;
            vi_ = 0;
            stage_ = 0;
            ver_rate_.assign(std::size_t(o_.versions) * 2, 0.0);
            start_version();
        }
        void start_version2()
        {
            ver_[0] = big_best_;
            ver_[1] = vi_;
            make_plan(w_, set_);
            timed_n_ = 0;
            vi_items_[0] = vi_items_[1] = vi_busy_[0] = vi_busy_[1] = 0;
        }
        void start_version()
        {
            ver_[0] = ver_[1] = vi_;
            make_plan(w_, set_);
            timed_n_ = 0;
            vi_items_[0] = vi_items_[1] = vi_busy_[0] = vi_busy_[1] = 0;
        }
        void version_round(bool cold, double const* items, double const* busy)
        {
            if (cold)
                return;
            for (int g = 0; g != 2 * max_clusters; ++g)
            {
                vi_items_[g / max_clusters] += items[g];
                vi_busy_[g / max_clusters] += busy[g];
            }
            if (++timed_n_ <
                (o_.version_rounds > 0 ? o_.version_rounds : o_.timed))
                return;
            for (int c = 0; c != 2; ++c)
                ver_rate_[std::size_t(vi_) * 2 + std::size_t(c)] =
                    vi_busy_[c] > 0 ? vi_items_[c] / vi_busy_[c] : 0;
            if (o_.versions_two_phase)
            {
                // phase 1: both classes run version vi; phase 2: big runs its
                // best, LITTLE tries the others
                if (stage_ == 0)
                {
                    if (++vi_ < o_.versions)
                    {
                        start_version();
                        return;
                    }
                    int bb = 0;
                    for (int v = 1; v < o_.versions; ++v)
                        if (ver_rate_[std::size_t(v) * 2] >
                            ver_rate_[std::size_t(bb) * 2] * (1 + o_.keep))
                            bb = v;
                    big_best_ = bb;
                    r0_[0] = ver_rate_[0];
                    r0_[1] = ver_rate_[1];
                    lit_rate_.assign(std::size_t(o_.versions), 0.0);
                    lit_rate_[std::size_t(bb)] =
                        ver_rate_[std::size_t(bb) * 2 + 1];
                    stage_ = 1;
                    vi_ = bb == 0 ? 1 : 0;
                    start_version2();
                    return;
                }
                lit_rate_[std::size_t(vi_)] =
                    vi_busy_[1] > 0 ? vi_items_[1] / vi_busy_[1] : 0;
                do
                    ++vi_;
                while (vi_ == big_best_);
                if (vi_ < o_.versions)
                {
                    start_version2();
                    return;
                }
                int lb = 0;
                for (int v = 1; v < o_.versions; ++v)
                    if (lit_rate_[std::size_t(v)] >
                        lit_rate_[std::size_t(lb)] * (1 + o_.keep))
                        lb = v;
                double const rb[2] = {ver_rate_[std::size_t(big_best_) * 2],
                    lit_rate_[std::size_t(lb)]};
                for (int c = 0; c != 2; ++c)
                    if (r0_[c] > 0 && rb[c] > 0)
                        for (int k = 0; k != max_clusters; ++k)
                            w_[c * max_clusters + k] *= rb[c] / r0_[c];
                ver_[0] = big_best_;
                ver_[1] = lb;
                ver_done_ = true;
                make_plan(w_, set_);
                enter_exploit();
                return;
            }
            if (++vi_ < o_.versions)
            {
                start_version();
                return;
            }
            for (int c = 0; c != 2; ++c)
            {
                int best = 0;
                for (int v = 1; v < o_.versions; ++v)
                    if (ver_rate_[std::size_t(v) * 2 + std::size_t(c)] >
                        ver_rate_[std::size_t(best) * 2 + std::size_t(c)] *
                            (1 + o_.keep))
                        best = v;
                double const
                    r0 = ver_rate_[std::size_t(c)],
                    rb = ver_rate_[std::size_t(best) * 2 + std::size_t(c)];
                if (r0 > 0 && rb > 0)
                    for (int k = 0; k != max_clusters; ++k)
                        w_[c * max_clusters + k] *= rb / r0;
                ver_[c] = best;
            }
            ver_done_ = true;
            make_plan(w_, set_);
            enter_exploit();
        }

    public:
        // the cores changed under us (a core sat out or came
        // back): the round times move for a known reason, so CUSUM starts a
        // new reference instead of re-learning
        void disturbed()
        {
            if (ph_ != phase::exploit)
                return;
            refs_.clear();
            cusum_s_ = 0;
            strikes_ = 0;
        }

    private:
        void enter_exploit()
        {
            ph_ = phase::exploit;
            if (!learned_rounds_)
            {
                learned_rounds_ = rounds_;
                learned_s_ = spent_;
            }
            refs_.clear();
            strikes_ = 0;
            cusum_s_ = 0;
        }

        void watch(double wall)
        {
            if (o_.cusum)
            {
                // CUSUM with its noise measured: 8 reference rounds give the
                // median and the spread (MAD) of this group's round time; the
                // slack is one spread (at least 2.5%), the alarm 8 spreads (at
                // least 0.25). Rounds over 30% slower count as 30%.
                if (refs_.size() < 8)
                {
                    refs_.push_back(wall);
                    if (refs_.size() == 8)
                    {
                        std::vector<double> v = refs_;
                        std::sort(v.begin(), v.end());
                        ref_ = 0.5 * (v[3] + v[4]);
                        std::vector<double> d;
                        for (double x : refs_)
                            d.push_back(
                                std::fabs(std::log(std::max(x, 1e-12) / ref_)));
                        std::sort(d.begin(), d.end());
                        double const sigma = 1.4826 * 0.5 * (d[3] + d[4]);
                        ck_ = std::max(o_.cusum_k, sigma);
                        ch_ = std::max(o_.cusum_h, 8 * sigma);
                    }
                    return;
                }
                double const z =
                    std::min(std::log(std::max(wall, 1e-12) / ref_), 0.3);
                cusum_s_ = std::max(0.0, cusum_s_ + z - ck_);
                if (cusum_s_ > ch_)
                {
                    ++relearns_;
                    cusum_s_ = 0;
                    start_balance();
                }
                return;
            }
            if (o_.relearn_drift <= 0 && !o_.cusum)
                return;
            if (refs_.size() < 3)
            {
                refs_.push_back(wall);
                if (refs_.size() == 3)
                {
                    std::vector<double> v = refs_;
                    std::sort(v.begin(), v.end());
                    ref_ = v[1];
                }
                return;
            }
            strikes_ = std::fabs(wall - ref_) > o_.relearn_drift * ref_ ?
                strikes_ + 1 :
                0;
            if (strikes_ >= o_.drift_rounds)
            {
                ++relearns_;
                start_balance();
            }
        }

        struct cand
        {
            double f;
            core_set set;
            bool steal = false;
        };

        quick_options o_;
        loop_kind kind_;
        bool core_bound_ = false;
        std::vector<int> grp_;
        int cores_[2 * max_clusters] = {};
        double w_[2 * max_clusters] = {};
        double rate_abs_[2 * max_clusters] = {};
        bool warm_started_ = false;
        core_set set_ = core_set::both;
        split_plan plan_;
        phase ph_ = phase::balance;
        bool cold_ = true, preloaded_ = false, extended_ = false;
        double acc_items_[2 * max_clusters] = {},
                              acc_busy_[2 * max_clusters] = {};
        double acc_wall_ = 0;
        int acc_calls_ = 0;
        int rounds_ = 0, updates_ = 0, learned_rounds_ = 0, relearns_ = 0;
        double spent_ = 0, learned_s_ = 0;
        double base_f_ = 0;
        std::vector<cand> cand_;
        std::vector<double> cand_t_;
        std::size_t ci_ = 0;
        int timed_n_ = 0;
        double timed_best_ = 0;
        std::vector<double> refs_;
        double ref_ = 0;
        int strikes_ = 0;
        // state of the optional extensions
        std::vector<double> wk_, acc_items_k_, acc_busy_k_;
        double cusum_s_ = 0, ck_ = 0.025, ch_ = 0.25;
        bool steal_ = false, steal_tried_ = false;
        int ver_[2] = {0, 0}, vi_ = 0;
        bool ver_done_ = false;
        std::vector<double> ver_rate_;
        double vi_items_[2] = {0, 0}, vi_busy_[2] = {0, 0};
        int stage_ = 0, big_best_ = 0;
        double r0_[2] = {0, 0};
        std::vector<double> lit_rate_;
        std::size_t pre_steal_pick_ = std::size_t(-1);
        std::map<std::string, std::vector<double>> loop_t_;
        std::map<std::string, bool> steal_loop_;
    };

}    // namespace chalpx
