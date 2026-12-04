//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// NPB's random number generator (NPB-CPP common/c_randdp.cpp, the
// "double precision" version: exact on any IEEE double machine) and the list
// of NAS programs.

#include "suites.hpp"

namespace suites {

    namespace {
        constexpr double r23 = 1.1920928955078125e-07;    // 0.5^23
        constexpr double r46 = r23 * r23;
        constexpr double t23 = 8.388608e+06;              // 2^23
        constexpr double t46 = t23 * t23;
    }

    double randlc(double* x, double a)
    {
        double t1, t2, t3, t4, a1, a2, x1, x2, z;
        t1 = r23 * a;
        a1 = (int)t1;
        a2 = a - t23 * a1;
        t1 = r23 * (*x);
        x1 = (int)t1;
        x2 = (*x) - t23 * x1;
        t1 = a1 * x2 + a2 * x1;
        t2 = (int)(r23 * t1);
        z = t1 - t23 * t2;
        t3 = t23 * z + a2 * x2;
        t4 = (int)(r46 * t3);
        (*x) = t3 - t46 * t4;
        return (r46 * (*x));
    }

    void vranlc(int n, double* x_seed, double a, double* y)
    {
        double x, t1, t2, t3, t4, a1, a2, x1, x2, z;
        t1 = r23 * a;
        a1 = (int)t1;
        a2 = a - t23 * a1;
        x = *x_seed;
        for (int i = 0; i < n; i++)
        {
            t1 = r23 * x;
            x1 = (int)t1;
            x2 = x - t23 * x1;
            t1 = a1 * x2 + a2 * x1;
            t2 = (int)(r23 * t1);
            z = t1 - t23 * t2;
            t3 = t23 * z + a2 * x2;
            t4 = (int)(r46 * t3);
            x = t3 - t46 * t4;
            y[i] = r46 * x;
        }
        *x_seed = x;
    }

    suite_program make_npb_cg(char cls);
    suite_program make_npb_ep(char cls);
    suite_program make_npb_is(char cls);
    suite_program make_npb_mg(char cls);
    suite_program make_npb_ft(char cls);

    std::vector<suite_program> make_npb(char cls)
    {
        std::vector<suite_program> v{
            make_npb_cg(cls), make_npb_ep(cls), make_npb_is(cls), make_npb_mg(cls), make_npb_ft(cls)};
        v[0].steps = {"npb-cg-start", "npb-cg-iter", "npb-cg-finish"};
        v[1].steps = {"npb-ep"};
        v[2].steps = {"npb-is"};
        v[3].steps = {"npb-mg-down", "npb-mg-bottom", "npb-mg-up", "npb-mg-top"};
        v[4].steps = {"npb-ft-forward", "npb-ft-iter"};
        return v;
    }

}    // namespace suites
