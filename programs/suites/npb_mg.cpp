//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// NPB MG (multigrid V-cycle on a 3-D periodic grid), ported from NPB-CPP's
// NPB-OMP/MG/mg.cpp (MIT, GMAP/PUCRS; originally NASA NPB 3.4).
// Every OpenMP loop of the original is a loop over planes (i3), and so is
// each CHALPX_LOOP here: resid, psinv, rprj3, interp, zero3, the two halves
// of comm3 (periodic boundaries) and norm2u3 (partials per plane). The
// grids of the levels are separate arrays (the original keeps them in one
// array at offsets ir[k]); the arithmetic is the original's.
// One step = mg3P (one V-cycle) + resid on the finest grid, NPB's loop body;
// after NIT steps from init() the residual norm is checked against NPB's.
// The V-cycle visits every level, so the same loop runs at sizes from 2 to
// 512 planes: CHALPX learns per (loop, size).
// Not ported: the original's interp/rprj3 branch for grids of 3 points,
// which a power-of-two NPB class never reaches.

#include "suites.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace suites {

    struct mg_arr    // one level's grid, n3 x n2 x n1 with the boundary
    {
        std::vector<double> d;
        int n1 = 0, n2 = 0, n3 = 0;
        double& at(int i3, int i2, int i1)
        {
            return d[(std::size_t(i3) * std::size_t(n2) + std::size_t(i2)) * std::size_t(n1) + std::size_t(i1)];
        }
        double at(int i3, int i2, int i1) const
        {
            return d[(std::size_t(i3) * std::size_t(n2) + std::size_t(i2)) * std::size_t(n1) + std::size_t(i1)];
        }
    };
    struct mg_coef
    {
        double v[4] = {0, 0, 0, 0};
    };
    struct mg_parts
    {
        std::vector<double> s, mx;    // per plane: sum of squares, largest |r|
    };

    struct mg_state
    {
        char cls = 'B';
        int nx = 256, nit = 20, lt = 8, lb = 1;
        double ref = 0;
        mg_coef a, c;
        std::vector<mg_arr> u, r;    // per level 1..lt (index 0 unused)
        mg_arr v;
        mg_parts np;
        int k = 0;    // the level the current step function works on
        double rnm2 = 0, rnmu = 0;
        int it = 0;
    };

    // ------------------------------------------------------------ loops
    [[gnu::noinline]] CHALPX_LOOP("npb-mg-comm3a") void mg_comm3a_items(mg_arr& u, std::uint32_t b, std::uint32_t e)
    {
        int const n1 = u.n1, n2 = u.n2;
        for (int i3 = int(b) + 1; i3 != int(e) + 1; ++i3)
        {
            for (int i2 = 1; i2 < n2 - 1; i2++)
            {
                u.at(i3, i2, 0) = u.at(i3, i2, n1 - 2);
                u.at(i3, i2, n1 - 1) = u.at(i3, i2, 1);
            }
            for (int i1 = 0; i1 < n1; i1++)
            {
                u.at(i3, 0, i1) = u.at(i3, n2 - 2, i1);
                u.at(i3, n2 - 1, i1) = u.at(i3, 1, i1);
            }
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-mg-comm3b") void mg_comm3b_items(mg_arr& u, std::uint32_t b, std::uint32_t e)
    {
        int const n1 = u.n1, n3 = u.n3;
        for (int i2 = int(b); i2 != int(e); ++i2)
            for (int i1 = 0; i1 < n1; i1++)
            {
                u.at(0, i2, i1) = u.at(n3 - 2, i2, i1);
                u.at(n3 - 1, i2, i1) = u.at(1, i2, i1);
            }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-mg-zero3") void mg_zero3_items(mg_arr& z, std::uint32_t b, std::uint32_t e)
    {
        std::size_t const plane = std::size_t(z.n1) * std::size_t(z.n2);
        std::fill(z.d.begin() + std::ptrdiff_t(b * plane), z.d.begin() + std::ptrdiff_t(e * plane), 0.0);
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-mg-resid") void mg_resid_items(
        mg_arr const& u, mg_arr const& v, mg_coef const& a, mg_arr& r, std::uint32_t b, std::uint32_t e)
    {
        int const n1 = u.n1, n2 = u.n2;
        thread_local std::vector<double> u1, u2;
        u1.resize(std::size_t(n1));
        u2.resize(std::size_t(n1));
        double const a0 = a.v[0], a2 = a.v[2], a3 = a.v[3];
        for (int i3 = int(b) + 1; i3 != int(e) + 1; ++i3)
            for (int i2 = 1; i2 < n2 - 1; i2++)
            {
                for (int i1 = 0; i1 < n1; i1++)
                {
                    u1[std::size_t(i1)] = u.at(i3, i2 - 1, i1) + u.at(i3, i2 + 1, i1) + u.at(i3 - 1, i2, i1) + u.at(i3 + 1, i2, i1);
                    u2[std::size_t(i1)] = u.at(i3 - 1, i2 - 1, i1) + u.at(i3 - 1, i2 + 1, i1) + u.at(i3 + 1, i2 - 1, i1) +
                        u.at(i3 + 1, i2 + 1, i1);
                }
                for (int i1 = 1; i1 < n1 - 1; i1++)
                    r.at(i3, i2, i1) = v.at(i3, i2, i1) - a0 * u.at(i3, i2, i1) -
                        a2 * (u2[std::size_t(i1)] + u1[std::size_t(i1 - 1)] + u1[std::size_t(i1 + 1)]) -
                        a3 * (u2[std::size_t(i1 - 1)] + u2[std::size_t(i1 + 1)]);
            }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-mg-psinv") void mg_psinv_items(
        mg_arr const& r, mg_coef const& c, mg_arr& u, std::uint32_t b, std::uint32_t e)
    {
        int const n1 = r.n1, n2 = r.n2;
        thread_local std::vector<double> r1, r2;
        r1.resize(std::size_t(n1));
        r2.resize(std::size_t(n1));
        double const c0 = c.v[0], c1 = c.v[1], c2 = c.v[2];
        for (int i3 = int(b) + 1; i3 != int(e) + 1; ++i3)
            for (int i2 = 1; i2 < n2 - 1; i2++)
            {
                for (int i1 = 0; i1 < n1; i1++)
                {
                    r1[std::size_t(i1)] = r.at(i3, i2 - 1, i1) + r.at(i3, i2 + 1, i1) + r.at(i3 - 1, i2, i1) + r.at(i3 + 1, i2, i1);
                    r2[std::size_t(i1)] = r.at(i3 - 1, i2 - 1, i1) + r.at(i3 - 1, i2 + 1, i1) + r.at(i3 + 1, i2 - 1, i1) +
                        r.at(i3 + 1, i2 + 1, i1);
                }
                for (int i1 = 1; i1 < n1 - 1; i1++)
                    u.at(i3, i2, i1) = u.at(i3, i2, i1) + c0 * r.at(i3, i2, i1) +
                        c1 * (r.at(i3, i2, i1 - 1) + r.at(i3, i2, i1 + 1) + r1[std::size_t(i1)]) +
                        c2 * (r2[std::size_t(i1)] + r1[std::size_t(i1 - 1)] + r1[std::size_t(i1 + 1)]);
            }
    }

    // fine grid r -> coarse grid s (d1 = d2 = d3 = 1: grids of 2^k + 2 points)
    [[gnu::noinline]] CHALPX_LOOP("npb-mg-rprj3") void mg_rprj3_items(
        mg_arr const& r, mg_arr& s, std::uint32_t b, std::uint32_t e)
    {
        int const m1j = s.n1, m2j = s.n2;
        int const d1 = 1, d2 = 1, d3 = 1;
        thread_local std::vector<double> x1, y1;
        x1.resize(std::size_t(r.n1) + 2);
        y1.resize(std::size_t(r.n1) + 2);
        for (int j3 = int(b) + 1; j3 != int(e) + 1; ++j3)
        {
            int const i3 = 2 * j3 - d3;
            for (int j2 = 1; j2 < m2j - 1; j2++)
            {
                int const i2 = 2 * j2 - d2;
                for (int j1 = 1; j1 < m1j; j1++)
                {
                    int const i1 = 2 * j1 - d1;
                    x1[std::size_t(i1)] = r.at(i3 + 1, i2, i1) + r.at(i3 + 1, i2 + 2, i1) + r.at(i3, i2 + 1, i1) + r.at(i3 + 2, i2 + 1, i1);
                    y1[std::size_t(i1)] = r.at(i3, i2, i1) + r.at(i3 + 2, i2, i1) + r.at(i3, i2 + 2, i1) + r.at(i3 + 2, i2 + 2, i1);
                }
                for (int j1 = 1; j1 < m1j - 1; j1++)
                {
                    int const i1 = 2 * j1 - d1;
                    double const y2 =
                        r.at(i3, i2, i1 + 1) + r.at(i3 + 2, i2, i1 + 1) + r.at(i3, i2 + 2, i1 + 1) + r.at(i3 + 2, i2 + 2, i1 + 1);
                    double const x2 = r.at(i3 + 1, i2, i1 + 1) + r.at(i3 + 1, i2 + 2, i1 + 1) + r.at(i3, i2 + 1, i1 + 1) +
                        r.at(i3 + 2, i2 + 1, i1 + 1);
                    s.at(j3, j2, j1) = 0.5 * r.at(i3 + 1, i2 + 1, i1 + 1) +
                        0.25 * (r.at(i3 + 1, i2 + 1, i1) + r.at(i3 + 1, i2 + 1, i1 + 2) + x2) +
                        0.125 * (x1[std::size_t(i1)] + x1[std::size_t(i1 + 2)] + y2) +
                        0.0625 * (y1[std::size_t(i1)] + y1[std::size_t(i1 + 2)]);
                }
            }
        }
    }

    // coarse grid z -> fine grid u, added (n != 3: the general branch)
    [[gnu::noinline]] CHALPX_LOOP("npb-mg-interp") void mg_interp_items(
        mg_arr const& z, mg_arr& u, std::uint32_t b, std::uint32_t e)
    {
        int const mm1 = z.n1, mm2 = z.n2;
        thread_local std::vector<double> z1, z2, z3;
        z1.resize(std::size_t(mm1));
        z2.resize(std::size_t(mm1));
        z3.resize(std::size_t(mm1));
        for (int i3 = int(b); i3 != int(e); ++i3)
            for (int i2 = 0; i2 < mm2 - 1; i2++)
            {
                for (int i1 = 0; i1 < mm1; i1++)
                {
                    z1[std::size_t(i1)] = z.at(i3, i2 + 1, i1) + z.at(i3, i2, i1);
                    z2[std::size_t(i1)] = z.at(i3 + 1, i2, i1) + z.at(i3, i2, i1);
                    z3[std::size_t(i1)] = z.at(i3 + 1, i2 + 1, i1) + z.at(i3 + 1, i2, i1) + z1[std::size_t(i1)];
                }
                for (int i1 = 0; i1 < mm1 - 1; i1++)
                {
                    u.at(2 * i3, 2 * i2, 2 * i1) = u.at(2 * i3, 2 * i2, 2 * i1) + z.at(i3, i2, i1);
                    u.at(2 * i3, 2 * i2, 2 * i1 + 1) =
                        u.at(2 * i3, 2 * i2, 2 * i1 + 1) + 0.5 * (z.at(i3, i2, i1 + 1) + z.at(i3, i2, i1));
                }
                for (int i1 = 0; i1 < mm1 - 1; i1++)
                {
                    u.at(2 * i3, 2 * i2 + 1, 2 * i1) = u.at(2 * i3, 2 * i2 + 1, 2 * i1) + 0.5 * z1[std::size_t(i1)];
                    u.at(2 * i3, 2 * i2 + 1, 2 * i1 + 1) =
                        u.at(2 * i3, 2 * i2 + 1, 2 * i1 + 1) + 0.25 * (z1[std::size_t(i1)] + z1[std::size_t(i1 + 1)]);
                }
                for (int i1 = 0; i1 < mm1 - 1; i1++)
                {
                    u.at(2 * i3 + 1, 2 * i2, 2 * i1) = u.at(2 * i3 + 1, 2 * i2, 2 * i1) + 0.5 * z2[std::size_t(i1)];
                    u.at(2 * i3 + 1, 2 * i2, 2 * i1 + 1) =
                        u.at(2 * i3 + 1, 2 * i2, 2 * i1 + 1) + 0.25 * (z2[std::size_t(i1)] + z2[std::size_t(i1 + 1)]);
                }
                for (int i1 = 0; i1 < mm1 - 1; i1++)
                {
                    u.at(2 * i3 + 1, 2 * i2 + 1, 2 * i1) = u.at(2 * i3 + 1, 2 * i2 + 1, 2 * i1) + 0.25 * z3[std::size_t(i1)];
                    u.at(2 * i3 + 1, 2 * i2 + 1, 2 * i1 + 1) =
                        u.at(2 * i3 + 1, 2 * i2 + 1, 2 * i1 + 1) + 0.125 * (z3[std::size_t(i1)] + z3[std::size_t(i1 + 1)]);
                }
            }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-mg-norm") void mg_norm_items(
        mg_arr const& r, mg_parts& p, std::uint32_t b, std::uint32_t e)
    {
        for (int i3 = int(b) + 1; i3 != int(e) + 1; ++i3)
        {
            double s = 0, mx = 0;
            for (int i2 = 1; i2 < r.n2 - 1; i2++)
                for (int i1 = 1; i1 < r.n1 - 1; i1++)
                {
                    double const x = r.at(i3, i2, i1);
                    s = s + x * x;
                    double const a = std::fabs(x);
                    if (a > mx)
                        mx = a;
                }
            p.s[std::size_t(i3 - 1)] = s;
            p.mx[std::size_t(i3 - 1)] = mx;
        }
    }

    static std::uint32_t inner(mg_arr const& a)
    {
        return std::uint32_t(a.n3 - 2);
    }

    // ------------------------------------------------------------ steps
    // The level's grids are bound to local references first: the plugin
    // reads a data argument only as a variable or a member of one (an
    // element of a std::vector is neither). Two references of the same type
    // "may alias"; the runtime checks the addresses and drops the edge when
    // they are different grids.
    // down one level: r[k] -> r[k-1]
    CHALPX_STEP("npb-mg-down") void mg_down(step_runner& R, mg_state& s)
    {
        mg_arr& rk = s.r[std::size_t(s.k)];
        mg_arr& rc = s.r[std::size_t(s.k - 1)];
        R.loop("npb-mg-rprj3", inner(rc), mg_rprj3_items, rk, rc);
        R.loop("npb-mg-comm3a", inner(rc), mg_comm3a_items, rc);
        R.loop("npb-mg-comm3b", std::uint32_t(rc.n2), mg_comm3b_items, rc);
        R.end();
    }

    // the coarsest level: u = 0, smooth
    CHALPX_STEP("npb-mg-bottom") void mg_bottom(step_runner& R, mg_state& s)
    {
        mg_arr& uk = s.u[std::size_t(s.k)];
        mg_arr& rk = s.r[std::size_t(s.k)];
        R.loop("npb-mg-zero3", std::uint32_t(uk.n3), mg_zero3_items, uk);
        R.loop("npb-mg-psinv", inner(rk), mg_psinv_items, rk, s.c, uk);
        R.loop("npb-mg-comm3a", inner(uk), mg_comm3a_items, uk);
        R.loop("npb-mg-comm3b", std::uint32_t(uk.n2), mg_comm3b_items, uk);
        R.end();
    }

    // up one level (not the finest): u[k] = interp(u[k-1]), r[k] -= A u[k], smooth
    CHALPX_STEP("npb-mg-up") void mg_up(step_runner& R, mg_state& s)
    {
        mg_arr& uk = s.u[std::size_t(s.k)];
        mg_arr& uc = s.u[std::size_t(s.k - 1)];
        mg_arr& rk = s.r[std::size_t(s.k)];
        R.loop("npb-mg-zero3", std::uint32_t(uk.n3), mg_zero3_items, uk);
        R.loop("npb-mg-interp", std::uint32_t(uc.n3 - 1), mg_interp_items, uc, uk);
        R.loop("npb-mg-resid", inner(rk), mg_resid_items, uk, rk, s.a, rk);
        R.loop("npb-mg-comm3a", inner(rk), mg_comm3a_items, rk);
        R.loop("npb-mg-comm3b", std::uint32_t(rk.n2), mg_comm3b_items, rk);
        R.loop("npb-mg-psinv", inner(rk), mg_psinv_items, rk, s.c, uk);
        R.loop("npb-mg-comm3a", inner(uk), mg_comm3a_items, uk);
        R.loop("npb-mg-comm3b", std::uint32_t(uk.n2), mg_comm3b_items, uk);
        R.end();
    }

    // the finest level, then NPB's resid after mg3P
    CHALPX_STEP("npb-mg-top") void mg_top(step_runner& R, mg_state& s)
    {
        mg_arr& ut = s.u[std::size_t(s.lt)];
        mg_arr& uc = s.u[std::size_t(s.lt - 1)];
        mg_arr& rt = s.r[std::size_t(s.lt)];
        R.loop("npb-mg-interp", std::uint32_t(uc.n3 - 1), mg_interp_items, uc, ut);
        R.loop("npb-mg-resid", inner(rt), mg_resid_items, ut, s.v, s.a, rt);
        R.loop("npb-mg-comm3a", inner(rt), mg_comm3a_items, rt);
        R.loop("npb-mg-comm3b", std::uint32_t(rt.n2), mg_comm3b_items, rt);
        R.loop("npb-mg-psinv", inner(rt), mg_psinv_items, rt, s.c, ut);
        R.loop("npb-mg-comm3a", inner(ut), mg_comm3a_items, ut);
        R.loop("npb-mg-comm3b", std::uint32_t(ut.n2), mg_comm3b_items, ut);
        // NPB: resid(u, v, r) after mg3P
        R.loop("npb-mg-resid", inner(rt), mg_resid_items, ut, s.v, s.a, rt);
        R.loop("npb-mg-comm3a", inner(rt), mg_comm3a_items, rt);
        R.loop("npb-mg-comm3b", std::uint32_t(rt.n2), mg_comm3b_items, rt);
        R.end();
    }

    // one NPB iteration: mg3P, then resid
    static void mg_iteration(step_runner& R, mg_state& s)
    {
        for (s.k = s.lt; s.k >= s.lb + 1; --s.k)
        {
            R.begin_step("npb-mg-down");
            mg_down(R, s);
        }
        s.k = s.lb;
        R.begin_step("npb-mg-bottom");
        mg_bottom(R, s);
        for (s.k = s.lb + 1; s.k <= s.lt - 1; ++s.k)
        {
            R.begin_step("npb-mg-up");
            mg_up(R, s);
        }
        R.begin_step("npb-mg-top");
        mg_top(R, s);
        ++s.it;
    }

    // ------------------------------------------------------------ setup (the original's, serial)
    static double mg_power(double a, int n)
    {
        double power = 1.0, aj = a;
        int nj = n;
        while (nj != 0)
        {
            if ((nj % 2) == 1)
                (void)randlc(&power, aj);
            (void)randlc(&aj, aj);
            nj = nj / 2;
        }
        return power;
    }

    constexpr int MM = 10;

    static void bubble(double ten[][MM], int j1[][MM], int j2[][MM], int j3[][MM], int m, int ind)
    {
        for (int i = 0; i < m - 1; i++)
        {
            bool const swap = ind == 1 ? ten[ind][i] > ten[ind][i + 1] : ten[ind][i] < ten[ind][i + 1];
            if (!swap)
                return;
            std::swap(ten[ind][i + 1], ten[ind][i]);
            std::swap(j1[ind][i + 1], j1[ind][i]);
            std::swap(j2[ind][i + 1], j2[ind][i]);
            std::swap(j3[ind][i + 1], j3[ind][i]);
        }
    }

    static void comm3_serial(mg_arr& z)
    {
        mg_comm3a_items(z, 0, inner(z));
        mg_comm3b_items(z, 0, std::uint32_t(z.n2));
    }

    // zran3: +1 at the ten largest, -1 at the ten smallest of a random field
    static void zran3(mg_arr& z, int nx, int ny)
    {
        int const n1 = z.n1, n2 = z.n2, n3 = z.n3;
        double const A = std::pow(5.0, 13.0), X = 314159265.0;
        double const a1 = mg_power(A, nx), a2 = mg_power(A, nx * ny);
        std::fill(z.d.begin(), z.d.end(), 0.0);
        // a single grid (is1 = is2 = is3 = 2, ie = 1 + n): i = 0
        int const is1 = 2, is2 = 2, is3 = 2, ie1 = n1 - 1, ie2 = n2 - 1, ie3 = n3 - 1;
        int const i0x = is1 - 2 + nx * (is2 - 2 + ny * (is3 - 2));
        double const ai = mg_power(A, i0x);
        int const d1 = ie1 - is1 + 1, e2 = ie2 - is2 + 2, e3 = ie3 - is3 + 2;
        double x0 = X;
        (void)randlc(&x0, ai);
        for (int i3 = 1; i3 < e3; i3++)
        {
            double x1 = x0;
            for (int i2 = 1; i2 < e2; i2++)
            {
                double xx = x1;
                vranlc(d1, &xx, A, &z.at(i3, i2, 1));
                (void)randlc(&x1, a1);
            }
            (void)randlc(&x0, a2);
        }
        double ten[2][MM];
        int j1[2][MM], j2[2][MM], j3[2][MM], jg[2][MM][4];
        for (int i = 0; i < MM; i++)
        {
            ten[1][i] = 0.0;
            j1[1][i] = j2[1][i] = j3[1][i] = 0;
            ten[0][i] = 1.0;
            j1[0][i] = j2[0][i] = j3[0][i] = 0;
        }
        for (int i3 = 1; i3 < n3 - 1; i3++)
            for (int i2 = 1; i2 < n2 - 1; i2++)
                for (int i1 = 1; i1 < n1 - 1; i1++)
                {
                    double const x = z.at(i3, i2, i1);
                    if (x > ten[1][0])
                    {
                        ten[1][0] = x;
                        j1[1][0] = i1;
                        j2[1][0] = i2;
                        j3[1][0] = i3;
                        bubble(ten, j1, j2, j3, MM, 1);
                    }
                    if (x < ten[0][0])
                    {
                        ten[0][0] = x;
                        j1[0][0] = i1;
                        j2[0][0] = i2;
                        j3[0][0] = i3;
                        bubble(ten, j1, j2, j3, MM, 0);
                    }
                }
        int i1 = MM - 1, i0 = MM - 1;
        for (int i = MM - 1; i >= 0; i--)
        {
            if (0.0 < ten[1][i1])
            {
                jg[1][i][0] = 0;
                jg[1][i][1] = is1 - 2 + j1[1][i1];
                jg[1][i][2] = is2 - 2 + j2[1][i1];
                jg[1][i][3] = is3 - 2 + j3[1][i1];
                i1 = i1 - 1;
            }
            else
                jg[1][i][0] = jg[1][i][1] = jg[1][i][2] = jg[1][i][3] = 0;
            if (1.0 > ten[0][i0])
            {
                jg[0][i][0] = 0;
                jg[0][i][1] = is1 - 2 + j1[0][i0];
                jg[0][i][2] = is2 - 2 + j2[0][i0];
                jg[0][i][3] = is3 - 2 + j3[0][i0];
                i0 = i0 - 1;
            }
            else
                jg[0][i][0] = jg[0][i][1] = jg[0][i][2] = jg[0][i][3] = 0;
        }
        std::fill(z.d.begin(), z.d.end(), 0.0);
        for (int i = MM - 1; i >= 0; i--)
            z.at(jg[0][i][3], jg[0][i][2], jg[0][i][1]) = -1.0;
        for (int i = MM - 1; i >= 0; i--)
            z.at(jg[1][i][3], jg[1][i][2], jg[1][i][1]) = +1.0;
        comm3_serial(z);
    }

    static void mg_setup(mg_state& s, char cls)
    {
        s.cls = cls;
        switch (cls)
        {
        case 'S': s.nx = 32; s.nit = 4; s.ref = 0.5307707005734e-04; break;
        case 'W': s.nx = 128; s.nit = 4; s.ref = 0.6467329375339e-05; break;
        case 'A': s.nx = 256; s.nit = 4; s.ref = 0.2433365309069e-05; break;
        case 'C': s.nx = 512; s.nit = 20; s.ref = 0.5706732285740e-06; break;
        default: s.cls = 'B'; s.nx = 256; s.nit = 20; s.ref = 0.1800564401355e-05; break;
        }
        s.lt = 0;
        while ((1 << s.lt) < s.nx)
            ++s.lt;
        s.lb = 1;
        s.a.v[0] = -8.0 / 3.0;
        s.a.v[1] = 0.0;
        s.a.v[2] = 1.0 / 6.0;
        s.a.v[3] = 1.0 / 12.0;
        if (s.cls == 'A' || s.cls == 'S' || s.cls == 'W')
        {
            s.c.v[0] = -3.0 / 8.0;
            s.c.v[1] = +1.0 / 32.0;
            s.c.v[2] = -1.0 / 64.0;
        }
        else
        {
            s.c.v[0] = -3.0 / 17.0;
            s.c.v[1] = +1.0 / 33.0;
            s.c.v[2] = -1.0 / 61.0;
        }
        s.c.v[3] = 0.0;
        s.u.assign(std::size_t(s.lt) + 1, mg_arr{});
        s.r.assign(std::size_t(s.lt) + 1, mg_arr{});
        for (int k = 1; k <= s.lt; ++k)
        {
            int const m = 2 + (s.nx >> (s.lt - k));
            for (mg_arr* g : {&s.u[std::size_t(k)], &s.r[std::size_t(k)]})
            {
                g->n1 = g->n2 = g->n3 = m;
                g->d.assign(std::size_t(m) * std::size_t(m) * std::size_t(m), 0.0);
            }
        }
        s.v = s.u[std::size_t(s.lt)];
        s.np.s.assign(std::size_t(s.nx), 0);
        s.np.mx.assign(std::size_t(s.nx), 0);
    }

    // the state at the start of NPB's timed section: u = 0, v = zran3, and
    // r = v - A u (the timed section's first resid, done here once, serially)
    static void mg_reset(mg_state& s)
    {
        for (int k = 1; k <= s.lt; ++k)
        {
            std::fill(s.u[std::size_t(k)].d.begin(), s.u[std::size_t(k)].d.end(), 0.0);
            std::fill(s.r[std::size_t(k)].d.begin(), s.r[std::size_t(k)].d.end(), 0.0);
        }
        zran3(s.v, s.nx, s.nx);
        mg_arr& u = s.u[std::size_t(s.lt)];
        mg_arr& r = s.r[std::size_t(s.lt)];
        mg_resid_items(u, s.v, s.a, r, 0, inner(r));
        comm3_serial(r);
        s.it = 0;
    }

    static void mg_finish_norm(mg_state& s)
    {
        double sum = 0, mx = 0;
        for (std::size_t i = 0; i != s.np.s.size(); ++i)
        {
            sum += s.np.s[i];
            mx = std::max(mx, s.np.mx[i]);
        }
        double const dn = 1.0 * s.nx * s.nx * s.nx;
        s.rnm2 = std::sqrt(sum / dn);
        s.rnmu = mx;
    }

    suite_program make_npb_mg(char cls)
    {
        auto s = std::make_shared<mg_state>();
        mg_setup(*s, cls);
        suite_program P;
        P.name = "npb-mg";
        P.what = std::string("NAS MG class ") + s->cls + ": multigrid V-cycles on a " + std::to_string(s->nx) + "^3 grid";
        P.init = [s] { mg_reset(*s); };
        P.step = [s](step_runner& R) { mg_iteration(R, *s); };
        P.checksum = [s] {
            double c = 0;
            mg_arr const& u = s->u[std::size_t(s->lt)];
            for (std::size_t i = 0; i < u.d.size(); i += 97)
                c += u.d[i] * double(i % 11 + 1);
            mg_arr const& r = s->r[std::size_t(s->lt)];
            for (std::size_t i = 0; i < r.d.size(); i += 89)
                c += r.d[i] * double(i % 5 + 1);
            return c;
        };
        P.niter = s->nit;
        P.verify = [s](bool& ok) {
            mg_arr const& r = s->r[std::size_t(s->lt)];
            mg_norm_items(r, s->np, 0, inner(r));
            mg_finish_norm(*s);
            double const err = std::fabs(s->rnm2 - s->ref) / s->ref;
            ok = err <= 1.0e-8;
            char buf[200];
            std::snprintf(buf, sizeof buf, "L2 norm %.13e (reference %.13e, error %.2e)", s->rnm2, s->ref, err);
            return std::string(buf);
        };
        return P;
    }

}    // namespace suites
