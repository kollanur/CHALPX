//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// NPB EP (embarrassingly parallel: Gaussian pairs), ported from NPB-CPP's
// NPB-OMP/EP/ep.cpp (MIT, GMAP/PUCRS; originally NASA NPB 3.4).
// The original is ONE OpenMP loop over NN batches of 2^16 pairs, with a
// reduction of sx, sy and the ten counts q[l]. Here: an item is one batch
// and writes its own sx, sy and q; a statement adds them in batch order.
// One step = NN/16 batches, so a run of 16 steps is one EP run (NPB's
// timed section), and the step is long enough to time (EP has no
// iterations of its own).

#include "suites.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

namespace suites {

    namespace {
        constexpr int MK = 16;
        constexpr int NK = 1 << MK;
        constexpr int NQ = 10;
        constexpr double EP_A = 1220703125.0;
        constexpr double EP_S = 271828183.0;
        constexpr int EP_STEPS = 16;
    }

    struct ep_parts
    {
        std::vector<double> sx, sy, q;    // per batch item; q has NQ per item
    };
    struct ep_params
    {
        double an = 0;
        int k0 = 0;    // first batch (0-based) of this step
    };

    struct ep_state
    {
        char cls = 'B';
        int m = 30, nn = 0, per_step = 0, step_no = 0;
        double sx_ref = 0, sy_ref = 0;
        ep_params prm;
        ep_parts parts;
        double sx = 0, sy = 0, q[NQ] = {};
    };

    // one batch per item: 2^16 pairs from its own place in the sequence
    [[gnu::noinline]] CHALPX_LOOP("npb-ep-batch") void ep_batch_items(
        ep_params const& prm, ep_parts& out, std::uint32_t b, std::uint32_t e)
    {
        thread_local std::vector<double> x(2 * NK + 1);
        for (std::uint32_t it = b; it != e; ++it)
        {
            int const k = prm.k0 + int(it) + 1;    // the original's k = 1 .. np
            int kk = k - 1;                         // k_offset = -1
            double t1 = EP_S, t2 = prm.an, t3, t4;
            for (int i = 1; i <= 100; i++)
            {
                int const ik = kk / 2;
                if ((2 * ik) != kk)
                    t3 = randlc(&t1, t2);
                if (ik == 0)
                    break;
                t3 = randlc(&t2, t2);
                kk = ik;
            }
            vranlc(2 * NK, &t1, EP_A, x.data());
            double sx = 0, sy = 0, qq[NQ] = {};
            for (int i = 0; i < NK; i++)
            {
                double const x1 = 2.0 * x[2 * i] - 1.0;
                double const x2 = 2.0 * x[2 * i + 1] - 1.0;
                t1 = x1 * x1 + x2 * x2;
                if (t1 <= 1.0)
                {
                    t2 = std::sqrt(-2.0 * std::log(t1) / t1);
                    t3 = (x1 * t2);
                    t4 = (x2 * t2);
                    int const l = int(std::max(std::fabs(t3), std::fabs(t4)));
                    qq[l] += 1.0;
                    sx = sx + t3;
                    sy = sy + t4;
                }
            }
            out.sx[it] = sx;
            out.sy[it] = sy;
            for (int l = 0; l < NQ; ++l)
                out.q[std::size_t(it) * NQ + std::size_t(l)] = qq[l];
        }
    }

    static void ep_add(ep_state& s)
    {
        for (int i = 0; i < s.per_step; ++i)
        {
            s.sx += s.parts.sx[std::size_t(i)];
            s.sy += s.parts.sy[std::size_t(i)];
            for (int l = 0; l < NQ; ++l)
                s.q[l] += s.parts.q[std::size_t(i) * NQ + std::size_t(l)];
        }
    }

    static void ep_reset(ep_state& s)
    {
        s.sx = s.sy = 0;
        for (double& x : s.q)
            x = 0;
        s.prm.k0 = 0;
        s.step_no = 0;
    }

    static void ep_next(ep_state& s)
    {
        ++s.step_no;
        s.prm.k0 += s.per_step;
        if (s.prm.k0 >= s.nn)    // a whole EP run done: go on with the next one
        {
            s.prm.k0 = 0;
            if (s.step_no > EP_STEPS)
            {
                s.sx = s.sy = 0;
                for (double& x : s.q)
                    x = 0;
                s.step_no = 0;
            }
        }
    }

    CHALPX_STEP("npb-ep") void ep_step(step_runner& R, ep_state& s)
    {
        R.loop("npb-ep-batch", std::uint32_t(s.per_step), ep_batch_items, s.prm, s.parts);
        ep_add(s);
        ep_next(s);
        R.end();
    }

    suite_program make_npb_ep(char cls)
    {
        auto s = std::make_shared<ep_state>();
        s->cls = cls;
        switch (cls)
        {
        case 'S': s->m = 24; s->sx_ref = -3.247834652034740e+3; s->sy_ref = -6.958407078382297e+3; break;
        case 'W': s->m = 25; s->sx_ref = -2.863319731645753e+3; s->sy_ref = -6.320053679109499e+3; break;
        case 'A': s->m = 28; s->sx_ref = -4.295875165629892e+3; s->sy_ref = -1.580732573678431e+4; break;
        case 'C': s->m = 32; s->sx_ref = 4.764367927995374e+4; s->sy_ref = -8.084072988043731e+4; break;
        default: s->cls = 'B'; s->m = 30; s->sx_ref = 4.033815542441498e+4; s->sy_ref = -2.660669192809235e+4; break;
        }
        s->nn = 1 << (s->m - MK);
        s->per_step = std::max(1, s->nn / EP_STEPS);
        s->parts.sx.assign(std::size_t(s->per_step), 0);
        s->parts.sy.assign(std::size_t(s->per_step), 0);
        s->parts.q.assign(std::size_t(s->per_step) * NQ, 0);
        // an = A^(2^(MK+1)), as the original computes it
        double t1 = EP_A;
        for (int i = 0; i < MK + 1; i++)
            (void)randlc(&t1, t1);
        s->prm.an = t1;
        suite_program P;
        P.name = "npb-ep";
        P.what = std::string("NAS EP class ") + s->cls + ": Gaussian pairs, 1/16 of the batches per step";
        P.init = [s] { ep_reset(*s); };
        P.step = [s](step_runner& R) {
            R.begin_step("npb-ep");
            ep_step(R, *s);
        };
        P.checksum = [s] {
            double c = s->sx + 2 * s->sy;
            for (int l = 0; l < NQ; ++l)
                c += s->q[l] * (l + 1);
            return c;
        };
        P.niter = EP_STEPS;
        P.verify = [s](bool& ok) {
            double const ex = std::fabs((s->sx - s->sx_ref) / s->sx_ref);
            double const ey = std::fabs((s->sy - s->sy_ref) / s->sy_ref);
            ok = ex <= 1.0e-8 && ey <= 1.0e-8;
            char buf[200];
            std::snprintf(buf, sizeof buf, "sx %.15e sy %.15e (errors %.2e %.2e)", s->sx, s->sy, ex, ey);
            return std::string(buf);
        };
        return P;
    }

}    // namespace suites
