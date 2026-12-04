//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// PolyBench/C 4.2.1 (OSU licence, see suites/LICENSE-PolyBench): ten kernels
// as CHALPX programs. init_array and the kernel arithmetic are PolyBench's,
// statement for statement; the parallel loop of each nest is the one an
// OpenMP port puts `#pragma omp parallel for` on (the outer loop, or the
// output dimension where the original accumulates across rows).
//   pb-gemm      C = alpha A B + beta C             rows of C               (1 loop)
//   pb-2mm       D = alpha A B C + beta D           rows of tmp, rows of D  (2 loops)
//   pb-atax      y = A^T (A x)                      rows (tmp), columns (y) (2 loops)
//   pb-bicg      s = A^T r, q = A p                 columns (s), rows (q)   (2 loops)
//   pb-mvt       x1 += A y1, x2 += A^T y2           rows, rows              (2 loops)
//   pb-gesummv   y = alpha A x + beta B x           rows                    (1 loop)
//   pb-syr2k     C = alpha A B^T + alpha B A^T + beta C (lower triangle: rows grow) (1 loop)
//   pb-jacobi-2d 5-point stencil, A -> B -> A       rows                    (2 loops, one time step per step)
//   pb-heat-3d   7-point stencil, A -> B -> A       planes                  (2 loops, one time step per step)
//   pb-fdtd-2d   ey, ex, hz updates                 rows                    (3 loops + a statement, one time step per step)
// Every sum over the inner index keeps PolyBench's order (for atax and bicg
// the column loop runs i in increasing order for each j, exactly the order
// the original adds into y[j] / s[j]), so a parallel run gives the serial
// result bit for bit.
// One step of the linear-algebra kernels is one whole kernel run; so that a
// step can be repeated, the kernels that update in place (gemm, 2mm, syr2k,
// mvt) start from a kept copy of the initial C / D / x1 / x2 (C = C0 * beta;
// C += ...). One step of a stencil is one time step (the t loop of the
// original); a run of TSTEPS steps from init() is one PolyBench run.

#include "suites.hpp"

#include <algorithm>
#include <cstdio>
#include <memory>

namespace suites {

    struct pb_mat    // row-major rows x cols (a vector has cols = 1); per = rows per item
    {
        std::vector<double> v;
        int rows = 0, cols = 0, per = 1;
        double& at(int i, int j) { return v[std::size_t(i) * std::size_t(cols) + std::size_t(j)]; }
        double at(int i, int j) const { return v[std::size_t(i) * std::size_t(cols) + std::size_t(j)]; }
        double& operator[](int i) { return v[std::size_t(i)]; }
        double operator[](int i) const { return v[std::size_t(i)]; }
    };
    struct pb_scal
    {
        double alpha = 1.5, beta = 1.2;
    };

    static void pb_alloc(pb_mat& m, int rows, int cols)
    {
        m.v.assign(std::size_t(rows) * std::size_t(cols), 0.0);
        m.rows = rows;
        m.cols = cols;
        m.per = std::max(1, rows / 256);
    }
    static std::uint32_t pb_items(int n, int per) { return std::uint32_t((n + per - 1) / per); }
    // rows [lo, hi) of items [b, e) of a loop over n rows
    struct pb_rows
    {
        int lo, hi;
    };
    static inline pb_rows rows_of(std::uint32_t b, std::uint32_t e, int per, int n)
    {
        return {int(b) * per, std::min(int(e) * per, n)};
    }
    static double pb_sum(pb_mat const& m)
    {
        double c = 0;
        for (std::size_t i = 0; i != m.v.size(); ++i)
            c += m.v[i] * double(i % 13 + 1);
        return c;
    }

    struct pb_size
    {
        int s = 3;    // 0 MINI, 1 SMALL, 2 MEDIUM, 3 LARGE, 4 EXTRALARGE
    };
    static int pick(pb_size z, int a, int b, int c, int d, int e)
    {
        int const v[5] = {a, b, c, d, e};
        return v[z.s];
    }

    // ================================================================ gemm
    struct gemm_state
    {
        int ni = 0, nj = 0, nk = 0;
        pb_scal sc;
        pb_mat A, B, C0, C;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-gemm-rows") void gemm_rows(
        pb_scal const& sc, pb_mat const& A, pb_mat const& B, pb_mat const& C0, pb_mat& C, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, C.per, C.rows);
        int const nj = C.cols, nk = A.cols;
        for (int i = r.lo; i < r.hi; i++)
        {
            for (int j = 0; j < nj; j++)
                C.at(i, j) = C0.at(i, j) * sc.beta;    // C[i][j] *= beta
            for (int k = 0; k < nk; k++)
                for (int j = 0; j < nj; j++)
                    C.at(i, j) += sc.alpha * A.at(i, k) * B.at(k, j);
        }
    }
    CHALPX_STEP("pb-gemm") void gemm_step(step_runner& R, gemm_state& s)
    {
        R.loop("pb-gemm-rows", pb_items(s.ni, s.C.per), gemm_rows, s.sc, s.A, s.B, s.C0, s.C);
        R.end();
    }
    static suite_program make_gemm(pb_size z)
    {
        auto s = std::make_shared<gemm_state>();
        s->ni = pick(z, 20, 60, 200, 1000, 2000);
        s->nj = pick(z, 25, 70, 220, 1100, 2300);
        s->nk = pick(z, 30, 80, 240, 1200, 2600);
        int const ni = s->ni, nj = s->nj, nk = s->nk;
        pb_alloc(s->A, ni, nk);
        pb_alloc(s->B, nk, nj);
        pb_alloc(s->C0, ni, nj);
        pb_alloc(s->C, ni, nj);
        for (int i = 0; i < ni; i++)
            for (int j = 0; j < nj; j++)
                s->C0.at(i, j) = (double)((i * j + 1) % ni) / ni;
        for (int i = 0; i < ni; i++)
            for (int j = 0; j < nk; j++)
                s->A.at(i, j) = (double)(i * (j + 1) % nk) / nk;
        for (int i = 0; i < nk; i++)
            for (int j = 0; j < nj; j++)
                s->B.at(i, j) = (double)(i * (j + 2) % nj) / nj;
        suite_program P;
        P.name = "pb-gemm";
        P.what = "PolyBench gemm " + std::to_string(ni) + "x" + std::to_string(nj) + "x" + std::to_string(nk) + ": one kernel run per step";
        P.init = [s] { s->C.v = s->C0.v; };
        P.step = [s](step_runner& R) {
            R.begin_step("pb-gemm");
            gemm_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->C); };
        return P;
    }

    // ================================================================ 2mm
    struct mm2_state
    {
        int ni = 0, nj = 0, nk = 0, nl = 0;
        pb_scal sc;
        pb_mat A, B, C, D0, D, tmp;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-2mm-tmp") void mm2_tmp(
        pb_scal const& sc, pb_mat const& A, pb_mat const& B, pb_mat& tmp, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, tmp.per, tmp.rows);
        int const nj = tmp.cols, nk = A.cols;
        for (int i = r.lo; i < r.hi; i++)
            for (int j = 0; j < nj; j++)
            {
                tmp.at(i, j) = 0.0;
                for (int k = 0; k < nk; ++k)
                    tmp.at(i, j) += sc.alpha * A.at(i, k) * B.at(k, j);
            }
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-2mm-d") void mm2_d(
        pb_scal const& sc, pb_mat const& tmp, pb_mat const& C, pb_mat const& D0, pb_mat& D, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, D.per, D.rows);
        int const nl = D.cols, nj = tmp.cols;
        for (int i = r.lo; i < r.hi; i++)
            for (int j = 0; j < nl; j++)
            {
                D.at(i, j) = D0.at(i, j) * sc.beta;
                for (int k = 0; k < nj; ++k)
                    D.at(i, j) += tmp.at(i, k) * C.at(k, j);
            }
    }
    CHALPX_STEP("pb-2mm") void mm2_step(step_runner& R, mm2_state& s)
    {
        R.loop("pb-2mm-tmp", pb_items(s.ni, s.tmp.per), mm2_tmp, s.sc, s.A, s.B, s.tmp);
        R.loop("pb-2mm-d", pb_items(s.ni, s.D.per), mm2_d, s.sc, s.tmp, s.C, s.D0, s.D);
        R.end();
    }
    static suite_program make_2mm(pb_size z)
    {
        auto s = std::make_shared<mm2_state>();
        s->ni = pick(z, 16, 40, 180, 800, 1600);
        s->nj = pick(z, 18, 50, 190, 900, 1800);
        s->nk = pick(z, 22, 70, 210, 1100, 2200);
        s->nl = pick(z, 24, 80, 220, 1200, 2400);
        int const ni = s->ni, nj = s->nj, nk = s->nk, nl = s->nl;
        pb_alloc(s->A, ni, nk);
        pb_alloc(s->B, nk, nj);
        pb_alloc(s->C, nj, nl);
        pb_alloc(s->D0, ni, nl);
        pb_alloc(s->D, ni, nl);
        pb_alloc(s->tmp, ni, nj);
        for (int i = 0; i < ni; i++)
            for (int j = 0; j < nk; j++)
                s->A.at(i, j) = (double)((i * j + 1) % ni) / ni;
        for (int i = 0; i < nk; i++)
            for (int j = 0; j < nj; j++)
                s->B.at(i, j) = (double)(i * (j + 1) % nj) / nj;
        for (int i = 0; i < nj; i++)
            for (int j = 0; j < nl; j++)
                s->C.at(i, j) = (double)((i * (j + 3) + 1) % nl) / nl;
        for (int i = 0; i < ni; i++)
            for (int j = 0; j < nl; j++)
                s->D0.at(i, j) = (double)(i * (j + 2) % nk) / nk;
        suite_program P;
        P.name = "pb-2mm";
        P.what = "PolyBench 2mm " + std::to_string(ni) + "x" + std::to_string(nj) + "x" + std::to_string(nk) + "x" + std::to_string(nl) + ": one kernel run per step";
        P.init = [s] { s->D.v = s->D0.v; };
        P.step = [s](step_runner& R) {
            R.begin_step("pb-2mm");
            mm2_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->D); };
        return P;
    }

    // ================================================================ atax
    struct atax_state
    {
        int m = 0, n = 0;
        pb_mat A, x, y, tmp;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-atax-tmp") void atax_tmp(
        pb_mat const& A, pb_mat const& x, pb_mat& tmp, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, tmp.per, tmp.rows);
        int const n = A.cols;
        for (int i = r.lo; i < r.hi; i++)
        {
            tmp[i] = 0.0;
            for (int j = 0; j < n; j++)
                tmp[i] = tmp[i] + A.at(i, j) * x[j];
        }
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-atax-y") void atax_y(
        pb_mat const& A, pb_mat const& tmp, pb_mat& y, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, y.per, y.rows);
        int const m = A.rows;
        for (int j = r.lo; j < r.hi; j++)
            y[j] = 0;
        for (int i = 0; i < m; i++)
            for (int j = r.lo; j < r.hi; j++)
                y[j] = y[j] + A.at(i, j) * tmp[i];
    }
    CHALPX_STEP("pb-atax") void atax_step(step_runner& R, atax_state& s)
    {
        R.loop("pb-atax-tmp", pb_items(s.m, s.tmp.per), atax_tmp, s.A, s.x, s.tmp);
        R.loop("pb-atax-y", pb_items(s.n, s.y.per), atax_y, s.A, s.tmp, s.y);
        R.end();
    }
    static suite_program make_atax(pb_size z)
    {
        auto s = std::make_shared<atax_state>();
        s->m = pick(z, 38, 116, 390, 1900, 1800);
        s->n = pick(z, 42, 124, 410, 2100, 2200);
        int const m = s->m, n = s->n;
        pb_alloc(s->A, m, n);
        pb_alloc(s->x, n, 1);
        pb_alloc(s->y, n, 1);
        pb_alloc(s->tmp, m, 1);
        double const fn = (double)n;
        for (int i = 0; i < n; i++)
            s->x[i] = 1 + (i / fn);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                s->A.at(i, j) = (double)((i + j) % n) / (5 * m);
        suite_program P;
        P.name = "pb-atax";
        P.what = "PolyBench atax " + std::to_string(m) + "x" + std::to_string(n) + ": one kernel run per step";
        P.init = [] {};
        P.step = [s](step_runner& R) {
            R.begin_step("pb-atax");
            atax_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->y) + pb_sum(s->tmp); };
        return P;
    }

    // ================================================================ bicg
    struct bicg_state
    {
        int m = 0, n = 0;
        pb_mat A, s_, q, p, r;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-bicg-s") void bicg_s(
        pb_mat const& A, pb_mat const& r, pb_mat& s, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const c = rows_of(b, e, s.per, s.rows);
        int const n = A.rows;
        for (int j = c.lo; j < c.hi; j++)
            s[j] = 0;
        for (int i = 0; i < n; i++)
            for (int j = c.lo; j < c.hi; j++)
                s[j] = s[j] + r[i] * A.at(i, j);
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-bicg-q") void bicg_q(
        pb_mat const& A, pb_mat const& p, pb_mat& q, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const rr = rows_of(b, e, q.per, q.rows);
        int const m = A.cols;
        for (int i = rr.lo; i < rr.hi; i++)
        {
            q[i] = 0.0;
            for (int j = 0; j < m; j++)
                q[i] = q[i] + A.at(i, j) * p[j];
        }
    }
    CHALPX_STEP("pb-bicg") void bicg_step(step_runner& R, bicg_state& s)
    {
        R.loop("pb-bicg-s", pb_items(s.m, s.s_.per), bicg_s, s.A, s.r, s.s_);
        R.loop("pb-bicg-q", pb_items(s.n, s.q.per), bicg_q, s.A, s.p, s.q);
        R.end();
    }
    static suite_program make_bicg(pb_size z)
    {
        auto s = std::make_shared<bicg_state>();
        s->m = pick(z, 38, 116, 390, 1900, 1800);
        s->n = pick(z, 42, 124, 410, 2100, 2200);
        int const m = s->m, n = s->n;
        pb_alloc(s->A, n, m);
        pb_alloc(s->s_, m, 1);
        pb_alloc(s->q, n, 1);
        pb_alloc(s->p, m, 1);
        pb_alloc(s->r, n, 1);
        for (int i = 0; i < m; i++)
            s->p[i] = (double)(i % m) / m;
        for (int i = 0; i < n; i++)
        {
            s->r[i] = (double)(i % n) / n;
            for (int j = 0; j < m; j++)
                s->A.at(i, j) = (double)(i * (j + 1) % n) / n;
        }
        suite_program P;
        P.name = "pb-bicg";
        P.what = "PolyBench bicg " + std::to_string(m) + "x" + std::to_string(n) + ": one kernel run per step (two independent loops)";
        P.init = [] {};
        P.step = [s](step_runner& R) {
            R.begin_step("pb-bicg");
            bicg_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->s_) + 2 * pb_sum(s->q); };
        return P;
    }

    // ================================================================ mvt
    struct mvt_state
    {
        int n = 0;
        pb_mat A, x1_0, x2_0, x1, x2, y_1, y_2;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-mvt-x1") void mvt_x1(
        pb_mat const& A, pb_mat const& y_1, pb_mat const& x1_0, pb_mat& x1, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, x1.per, x1.rows);
        int const n = A.cols;
        for (int i = r.lo; i < r.hi; i++)
        {
            x1[i] = x1_0[i];
            for (int j = 0; j < n; j++)
                x1[i] = x1[i] + A.at(i, j) * y_1[j];
        }
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-mvt-x2") void mvt_x2(
        pb_mat const& A, pb_mat const& y_2, pb_mat const& x2_0, pb_mat& x2, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, x2.per, x2.rows);
        int const n = A.cols;
        for (int i = r.lo; i < r.hi; i++)
        {
            x2[i] = x2_0[i];
            for (int j = 0; j < n; j++)
                x2[i] = x2[i] + A.at(j, i) * y_2[j];
        }
    }
    CHALPX_STEP("pb-mvt") void mvt_step(step_runner& R, mvt_state& s)
    {
        R.loop("pb-mvt-x1", pb_items(s.n, s.x1.per), mvt_x1, s.A, s.y_1, s.x1_0, s.x1);
        R.loop("pb-mvt-x2", pb_items(s.n, s.x2.per), mvt_x2, s.A, s.y_2, s.x2_0, s.x2);
        R.end();
    }
    static suite_program make_mvt(pb_size z)
    {
        auto s = std::make_shared<mvt_state>();
        s->n = pick(z, 40, 120, 400, 2000, 4000);
        int const n = s->n;
        pb_alloc(s->A, n, n);
        for (pb_mat* v : {&s->x1_0, &s->x2_0, &s->x1, &s->x2, &s->y_1, &s->y_2})
            pb_alloc(*v, n, 1);
        for (int i = 0; i < n; i++)
        {
            s->x1_0[i] = (double)(i % n) / n;
            s->x2_0[i] = (double)((i + 1) % n) / n;
            s->y_1[i] = (double)((i + 3) % n) / n;
            s->y_2[i] = (double)((i + 4) % n) / n;
            for (int j = 0; j < n; j++)
                s->A.at(i, j) = (double)(i * j % n) / n;
        }
        suite_program P;
        P.name = "pb-mvt";
        P.what = "PolyBench mvt " + std::to_string(n) + ": one kernel run per step (row and column walks)";
        P.init = [] {};
        P.step = [s](step_runner& R) {
            R.begin_step("pb-mvt");
            mvt_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->x1) + 2 * pb_sum(s->x2); };
        return P;
    }

    // ================================================================ gesummv
    struct gesummv_state
    {
        int n = 0;
        pb_scal sc;
        pb_mat A, B, x, y, tmp;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-gesummv-rows") void gesummv_rows(pb_scal const& sc, pb_mat const& A, pb_mat const& B,
        pb_mat const& x, pb_mat& tmp, pb_mat& y, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, y.per, y.rows);
        int const n = A.cols;
        for (int i = r.lo; i < r.hi; i++)
        {
            tmp[i] = 0.0;
            y[i] = 0.0;
            for (int j = 0; j < n; j++)
            {
                tmp[i] = A.at(i, j) * x[j] + tmp[i];
                y[i] = B.at(i, j) * x[j] + y[i];
            }
            y[i] = sc.alpha * tmp[i] + sc.beta * y[i];
        }
    }
    CHALPX_STEP("pb-gesummv") void gesummv_step(step_runner& R, gesummv_state& s)
    {
        R.loop("pb-gesummv-rows", pb_items(s.n, s.y.per), gesummv_rows, s.sc, s.A, s.B, s.x, s.tmp, s.y);
        R.end();
    }
    static suite_program make_gesummv(pb_size z)
    {
        auto s = std::make_shared<gesummv_state>();
        s->n = pick(z, 30, 90, 250, 1300, 2800);
        int const n = s->n;
        pb_alloc(s->A, n, n);
        pb_alloc(s->B, n, n);
        pb_alloc(s->x, n, 1);
        pb_alloc(s->y, n, 1);
        pb_alloc(s->tmp, n, 1);
        for (int i = 0; i < n; i++)
        {
            s->x[i] = (double)(i % n) / n;
            for (int j = 0; j < n; j++)
            {
                s->A.at(i, j) = (double)((i * j + 1) % n) / n;
                s->B.at(i, j) = (double)((i * j + 2) % n) / n;
            }
        }
        suite_program P;
        P.name = "pb-gesummv";
        P.what = "PolyBench gesummv " + std::to_string(n) + ": one kernel run per step";
        P.init = [] {};
        P.step = [s](step_runner& R) {
            R.begin_step("pb-gesummv");
            gesummv_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->y); };
        return P;
    }

    // ================================================================ syr2k
    struct syr2k_state
    {
        int n = 0, m = 0;
        pb_scal sc;
        pb_mat A, B, C0, C;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-syr2k-rows") void syr2k_rows(
        pb_scal const& sc, pb_mat const& A, pb_mat const& B, pb_mat const& C0, pb_mat& C, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, C.per, C.rows);
        int const m = A.cols;
        for (int i = r.lo; i < r.hi; i++)
        {
            for (int j = 0; j <= i; j++)
                C.at(i, j) = C0.at(i, j) * sc.beta;
            for (int k = 0; k < m; k++)
                for (int j = 0; j <= i; j++)
                    C.at(i, j) += A.at(j, k) * sc.alpha * B.at(i, k) + B.at(j, k) * sc.alpha * A.at(i, k);
        }
    }
    CHALPX_STEP("pb-syr2k") void syr2k_step(step_runner& R, syr2k_state& s)
    {
        R.loop("pb-syr2k-rows", pb_items(s.n, s.C.per), syr2k_rows, s.sc, s.A, s.B, s.C0, s.C);
        R.end();
    }
    static suite_program make_syr2k(pb_size z)
    {
        auto s = std::make_shared<syr2k_state>();
        s->m = pick(z, 20, 60, 200, 1000, 2000);
        s->n = pick(z, 30, 80, 240, 1200, 2600);
        int const n = s->n, m = s->m;
        pb_alloc(s->A, n, m);
        pb_alloc(s->B, n, m);
        pb_alloc(s->C0, n, n);
        pb_alloc(s->C, n, n);
        s->C.per = std::max(1, n / 512);    // triangular rows: smaller items
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
            {
                s->A.at(i, j) = (double)((i * j + 1) % n) / n;
                s->B.at(i, j) = (double)((i * j + 2) % m) / m;
            }
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                s->C0.at(i, j) = (double)((i * j + 3) % n) / m;
        suite_program P;
        P.name = "pb-syr2k";
        P.what = "PolyBench syr2k " + std::to_string(n) + "x" + std::to_string(m) + ": one kernel run per step (triangular: row i costs i+1)";
        P.init = [s] { s->C.v = s->C0.v; };
        P.step = [s](step_runner& R) {
            R.begin_step("pb-syr2k");
            syr2k_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->C); };
        return P;
    }

    // jacobi and heat-3d have 3 code versions (0 the plain
    // loop, 1 unroll 2 + prefetch, 2 unroll 4); l10c-cv picks one per core
    // class online from measured rates
    static chalpx::register_versions const versions_jab("pb-jacobi-ab", 3), versions_jba("pb-jacobi-ba", 3),
        versions_hab("pb-heat-ab", 3), versions_hba("pb-heat-ba", 3);

    // ================================================================ jacobi-2d
    struct jacobi_state
    {
        int n = 0, tsteps = 0;
        pb_mat A0, B0, A, B;
    };
    // rows 1 .. n-2 of dst from src (item it covers rows 1 + it*per ...)
    static inline void jacobi_rows(pb_mat const& src, pb_mat& dst, std::uint32_t b, std::uint32_t e)
    {
        int const n = dst.cols;
        int const lo = 1 + int(b) * dst.per, hi = std::min(1 + int(e) * dst.per, n - 1);
        // a code version per core class (same arithmetic, so
        // the same results bit for bit). Measured alone on one core of a
        // GB10: big is fastest with unroll 2 + prefetch 2 rows ahead (1.20x),
        // LITTLE with unroll 4 and no prefetch (1.07x); big's version on
        // LITTLE is 1.17x slower.
        int const v = chalpx::class_versions ? (chalpx::this_class == 1 ? 2 : 1) : chalpx::this_version;
        if (v == 1)
        {
            for (int i = lo; i < hi; i++)
            {
                if (i + 3 < n)
                    for (int j = 0; j < n; j += 8)
                        __builtin_prefetch(src.v.data() + std::size_t(i + 3) * std::size_t(n) + std::size_t(j), 0, 1);
#pragma clang loop unroll_count(2)
                for (int j = 1; j < n - 1; j++)
                    dst.at(i, j) = 0.2 * (src.at(i, j) + src.at(i, j - 1) + src.at(i, 1 + j) + src.at(1 + i, j) + src.at(i - 1, j));
            }
            return;
        }
        if (v == 2)
        {
            for (int i = lo; i < hi; i++)
#pragma clang loop unroll_count(4)
                for (int j = 1; j < n - 1; j++)
                    dst.at(i, j) = 0.2 * (src.at(i, j) + src.at(i, j - 1) + src.at(i, 1 + j) + src.at(1 + i, j) + src.at(i - 1, j));
            return;
        }
        for (int i = lo; i < hi; i++)
            for (int j = 1; j < n - 1; j++)
                dst.at(i, j) = 0.2 * (src.at(i, j) + src.at(i, j - 1) + src.at(i, 1 + j) + src.at(1 + i, j) + src.at(i - 1, j));
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-jacobi-ab") void jacobi_ab(pb_mat const& A, pb_mat& B, std::uint32_t b, std::uint32_t e)
    {
        jacobi_rows(A, B, b, e);
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-jacobi-ba") void jacobi_ba(pb_mat const& B, pb_mat& A, std::uint32_t b, std::uint32_t e)
    {
        jacobi_rows(B, A, b, e);
    }
    CHALPX_STEP("pb-jacobi-2d") void jacobi_step(step_runner& R, jacobi_state& s)
    {
        R.loop("pb-jacobi-ab", pb_items(s.n - 2, s.B.per), jacobi_ab, s.A, s.B);
        R.loop("pb-jacobi-ba", pb_items(s.n - 2, s.A.per), jacobi_ba, s.B, s.A);
        R.end();
    }
    static suite_program make_jacobi(pb_size z)
    {
        auto s = std::make_shared<jacobi_state>();
        s->n = pick(z, 30, 90, 250, 1300, 2800);
        s->tsteps = pick(z, 20, 40, 100, 500, 1000);
        int const n = s->n;
        for (pb_mat* v : {&s->A0, &s->B0, &s->A, &s->B})
            pb_alloc(*v, n, n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                s->A0.at(i, j) = ((double)i * (j + 2) + 2) / n;
                s->B0.at(i, j) = ((double)i * (j + 3) + 3) / n;
            }
        suite_program P;
        P.name = "pb-jacobi-2d";
        P.what = "PolyBench jacobi-2d " + std::to_string(n) + ": one time step per step (" + std::to_string(s->tsteps) + " in a run)";
        P.init = [s] {
            s->A.v = s->A0.v;
            s->B.v = s->B0.v;
        };
        P.step = [s](step_runner& R) {
            R.begin_step("pb-jacobi-2d");
            jacobi_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->A); };
        P.niter = s->tsteps;
        return P;
    }

    // ================================================================ heat-3d
    struct heat_state
    {
        int n = 0, tsteps = 0;
        pb_mat A0, A, B;    // n*n rows of n: at(i*n + j, k)
    };
    static inline void heat_planes(pb_mat const& S, pb_mat& D, int n, std::uint32_t b, std::uint32_t e)
    {
        int const lo = 1 + int(b), hi = std::min(1 + int(e), n - 1);
        auto s = [&](int i, int j, int k) { return S.at(i * n + j, k); };
        // a code version per core class, as in jacobi
        int const v = chalpx::class_versions ? (chalpx::this_class == 1 ? 2 : 1) : chalpx::this_version;
        if (v == 1)
        {
            for (int i = lo; i < hi; i++)
                for (int j = 1; j < n - 1; j++)
                {
                    if (i + 2 < n)
                        for (int k = 0; k < n; k += 8)
                            __builtin_prefetch(S.v.data() + std::size_t((i + 2) * n + j) * std::size_t(S.cols) + std::size_t(k), 0, 1);
#pragma clang loop unroll_count(2)
                    for (int k = 1; k < n - 1; k++)
                    D.at(i * n + j, k) = 0.125 * (s(i + 1, j, k) - 2.0 * s(i, j, k) + s(i - 1, j, k))
                                       + 0.125 * (s(i, j + 1, k) - 2.0 * s(i, j, k) + s(i, j - 1, k))
                                       + 0.125 * (s(i, j, k + 1) - 2.0 * s(i, j, k) + s(i, j, k - 1))
                                       + s(i, j, k);
                }
            return;
        }
        if (v == 2)
        {
            for (int i = lo; i < hi; i++)
                for (int j = 1; j < n - 1; j++)
#pragma clang loop unroll_count(4)
                    for (int k = 1; k < n - 1; k++)
                    D.at(i * n + j, k) = 0.125 * (s(i + 1, j, k) - 2.0 * s(i, j, k) + s(i - 1, j, k))
                                       + 0.125 * (s(i, j + 1, k) - 2.0 * s(i, j, k) + s(i, j - 1, k))
                                       + 0.125 * (s(i, j, k + 1) - 2.0 * s(i, j, k) + s(i, j, k - 1))
                                       + s(i, j, k);
            return;
        }
        for (int i = lo; i < hi; i++)
            for (int j = 1; j < n - 1; j++)
                for (int k = 1; k < n - 1; k++)
                    D.at(i * n + j, k) = 0.125 * (s(i + 1, j, k) - 2.0 * s(i, j, k) + s(i - 1, j, k))
                                       + 0.125 * (s(i, j + 1, k) - 2.0 * s(i, j, k) + s(i, j - 1, k))
                                       + 0.125 * (s(i, j, k + 1) - 2.0 * s(i, j, k) + s(i, j, k - 1))
                                       + s(i, j, k);
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-heat-ab") void heat_ab(pb_mat const& A, pb_mat& B, std::uint32_t b, std::uint32_t e)
    {
        heat_planes(A, B, B.cols, b, e);
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-heat-ba") void heat_ba(pb_mat const& B, pb_mat& A, std::uint32_t b, std::uint32_t e)
    {
        heat_planes(B, A, A.cols, b, e);
    }
    CHALPX_STEP("pb-heat-3d") void heat_step(step_runner& R, heat_state& s)
    {
        R.loop("pb-heat-ab", std::uint32_t(s.n - 2), heat_ab, s.A, s.B);
        R.loop("pb-heat-ba", std::uint32_t(s.n - 2), heat_ba, s.B, s.A);
        R.end();
    }
    static suite_program make_heat(pb_size z)
    {
        auto s = std::make_shared<heat_state>();
        s->n = pick(z, 10, 20, 40, 120, 200);
        s->tsteps = pick(z, 20, 40, 100, 500, 1000);
        int const n = s->n;
        for (pb_mat* v : {&s->A0, &s->A, &s->B})
            pb_alloc(*v, n * n, n);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < n; k++)
                    s->A0.at(i * n + j, k) = (double)(i + j + (n - k)) * 10 / (n);
        suite_program P;
        P.name = "pb-heat-3d";
        P.what = "PolyBench heat-3d " + std::to_string(n) + "^3: one time step per step (" + std::to_string(s->tsteps) + " in a run)";
        P.init = [s] {
            s->A.v = s->A0.v;
            s->B.v = s->A0.v;    // A[i][j][k] = B[i][j][k] = ...
        };
        P.step = [s](step_runner& R) {
            R.begin_step("pb-heat-3d");
            heat_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->A); };
        P.niter = s->tsteps;
        return P;
    }

    // ================================================================ fdtd-2d
    struct fdtd_state
    {
        int tmax = 0, nx = 0, ny = 0, t = 0;
        std::vector<double> fict;
        pb_mat ex0, ey0, hz0, ex, ey, hz;
    };
    [[gnu::noinline]] CHALPX_LOOP("pb-fdtd-ey") void fdtd_ey(pb_mat const& hz, pb_mat& ey, std::uint32_t b, std::uint32_t e)
    {
        int const nx = ey.rows, ny = ey.cols;
        int const lo = 1 + int(b) * ey.per, hi = std::min(1 + int(e) * ey.per, nx);
        for (int i = lo; i < hi; i++)
            for (int j = 0; j < ny; j++)
                ey.at(i, j) = ey.at(i, j) - 0.5 * (hz.at(i, j) - hz.at(i - 1, j));
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-fdtd-ex") void fdtd_ex(pb_mat const& hz, pb_mat& ex, std::uint32_t b, std::uint32_t e)
    {
        pb_rows const r = rows_of(b, e, ex.per, ex.rows);
        int const ny = ex.cols;
        for (int i = r.lo; i < r.hi; i++)
            for (int j = 1; j < ny; j++)
                ex.at(i, j) = ex.at(i, j) - 0.5 * (hz.at(i, j) - hz.at(i, j - 1));
    }
    [[gnu::noinline]] CHALPX_LOOP("pb-fdtd-hz") void fdtd_hz(
        pb_mat const& ex, pb_mat const& ey, pb_mat& hz, std::uint32_t b, std::uint32_t e)
    {
        int const nx = hz.rows, ny = hz.cols;
        pb_rows const r = rows_of(b, e, hz.per, nx - 1);
        for (int i = r.lo; i < r.hi; i++)
            for (int j = 0; j < ny - 1; j++)
                hz.at(i, j) = hz.at(i, j) - 0.7 * (ex.at(i, j + 1) - ex.at(i, j) + ey.at(i + 1, j) - ey.at(i, j));
    }
    CHALPX_STEP("pb-fdtd-2d") void fdtd_step(step_runner& R, fdtd_state& s)
    {
        for (int j = 0; j < s.ny; j++)    // ey[0][j] = _fict_[t]
            s.ey.at(0, j) = s.fict[std::size_t(s.t % s.tmax)];
        R.loop("pb-fdtd-ey", pb_items(s.nx - 1, s.ey.per), fdtd_ey, s.hz, s.ey);
        R.loop("pb-fdtd-ex", pb_items(s.nx, s.ex.per), fdtd_ex, s.hz, s.ex);
        R.loop("pb-fdtd-hz", pb_items(s.nx - 1, s.hz.per), fdtd_hz, s.ex, s.ey, s.hz);
        ++s.t;
        R.end();
    }
    static suite_program make_fdtd(pb_size z)
    {
        auto s = std::make_shared<fdtd_state>();
        s->tmax = pick(z, 20, 40, 100, 500, 1000);
        s->nx = pick(z, 20, 60, 200, 1000, 2000);
        s->ny = pick(z, 30, 80, 240, 1200, 2600);
        int const nx = s->nx, ny = s->ny;
        s->fict.resize(std::size_t(s->tmax));
        for (int i = 0; i < s->tmax; i++)
            s->fict[std::size_t(i)] = (double)i;
        for (pb_mat* v : {&s->ex0, &s->ey0, &s->hz0, &s->ex, &s->ey, &s->hz})
            pb_alloc(*v, nx, ny);
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++)
            {
                s->ex0.at(i, j) = ((double)i * (j + 1)) / nx;
                s->ey0.at(i, j) = ((double)i * (j + 2)) / ny;
                s->hz0.at(i, j) = ((double)i * (j + 3)) / nx;
            }
        suite_program P;
        P.name = "pb-fdtd-2d";
        P.what = "PolyBench fdtd-2d " + std::to_string(nx) + "x" + std::to_string(ny) + ": one time step per step (" + std::to_string(s->tmax) + " in a run)";
        P.init = [s] {
            s->ex.v = s->ex0.v;
            s->ey.v = s->ey0.v;
            s->hz.v = s->hz0.v;
            s->t = 0;
        };
        P.step = [s](step_runner& R) {
            R.begin_step("pb-fdtd-2d");
            fdtd_step(R, *s);
        };
        P.checksum = [s] { return pb_sum(s->ex) + 2 * pb_sum(s->ey) + 3 * pb_sum(s->hz); };
        P.niter = s->tmax;
        return P;
    }

    std::vector<suite_program> make_poly(std::string const& size)
    {
        pb_size z;
        if (size == "MINI" || size == "mini")
            z.s = 0;
        else if (size == "SMALL" || size == "small")
            z.s = 1;
        else if (size == "MEDIUM" || size == "medium")
            z.s = 2;
        else if (size == "EXTRALARGE" || size == "extralarge" || size == "XL" || size == "xl")
            z.s = 4;
        else
            z.s = 3;
        std::vector<suite_program> v{make_gemm(z), make_2mm(z), make_atax(z), make_bicg(z), make_mvt(z),
            make_gesummv(z), make_syr2k(z), make_jacobi(z), make_heat(z), make_fdtd(z)};
        for (auto& p : v)
            p.steps = {p.name};
        return v;
    }

}    // namespace suites
