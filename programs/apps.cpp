//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The item functions and time steps of the three whole programs
// (see apps.hpp), marked so the CHALPX plugin finds them. Plain C++, no HPX.

#include "apps.hpp"

#include <chalpx/sites.hpp>
#include <chalpx/steps.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

namespace apps {

// =================================================================== cg
// q = A p over the rows of items [b, e)
[[gnu::noinline]] CHALPX_LOOP("cg-spmv") void cg_spmv_items(
    csr const& A, vec const& p, vec& q, std::uint32_t b, std::uint32_t e)
{
    std::uint32_t const* __restrict rp = A.rowp.data();
    std::uint32_t const* __restrict cl = A.col.data();
    double const* __restrict va = A.val.data();
    double const* __restrict x = p.v.data();
    double* __restrict y = q.v.data();
    for (std::size_t r = std::size_t(b) * A.per; r != std::size_t(e) * A.per; ++r)
    {
        double s = 0;
        for (std::uint32_t j = rp[r]; j != rp[r + 1]; ++j)
            s += va[j] * x[cl[j]];
        y[r] = s;
    }
}

// part[i] = sum of x * y over item i's entries
[[gnu::noinline]] CHALPX_LOOP("cg-dot") void dot_items(
    vec const& x, vec const& y, vec& part, std::uint32_t b, std::uint32_t e)
{
    double const* __restrict a = x.v.data();
    double const* __restrict c = y.v.data();
    std::size_t const per = x.per;
    for (std::uint32_t i = b; i != e; ++i)
    {
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        std::size_t const r0 = std::size_t(i) * per;
        std::size_t r = r0;
        for (; r + 4 <= r0 + per; r += 4)
        {
            s0 += a[r] * c[r];
            s1 += a[r + 1] * c[r + 1];
            s2 += a[r + 2] * c[r + 2];
            s3 += a[r + 3] * c[r + 3];
        }
        for (; r != r0 + per; ++r)
            s0 += a[r] * c[r];
        part.v[i] = (s0 + s1) + (s2 + s3);
    }
}

// y += a x
[[gnu::noinline]] CHALPX_LOOP("cg-axpy") void axpy_items(
    vec& y, vec const& x, double const& a, std::uint32_t b, std::uint32_t e)
{
    double* __restrict yy = y.v.data();
    double const* __restrict xx = x.v.data();
    double const s = a;
    for (std::size_t r = std::size_t(b) * y.per; r != std::size_t(e) * y.per; ++r)
        yy[r] += s * xx[r];
}

// p = r + beta p
[[gnu::noinline]] CHALPX_LOOP("cg-xpay") void xpay_items(
    vec& p, vec const& r, double const& beta, std::uint32_t b, std::uint32_t e)
{
    double* __restrict pp = p.v.data();
    double const* __restrict rr = r.v.data();
    double const s = beta;
    for (std::size_t i = std::size_t(b) * p.per; i != std::size_t(e) * p.per; ++i)
        pp[i] = rr[i] + s * pp[i];
}

// One CG iteration. The statements read the partial sums, so the plugin
// says: the dot product before each statement must be done (flush).
// CG converges in a few hundred iterations; after that rr underflows and
// alpha would become 0/0. A timing run takes thousands of steps, so the
// solve starts again (from x = 0) once rr has fallen by 1e-24. A statement
// before the first loop call: nothing to wait for.
void cg_restart(cg_state& s)
{
    std::size_t const n = s.x.v.size();
    for (std::size_t i = 0; i != n; ++i)
    {
        s.x.v[i] = 0.0;
        s.r.v[i] = 1.0 + double(i % 7) * 0.125;    // b, and r = b - A 0
        s.p.v[i] = s.r.v[i];
    }
    double rr = 0;
    for (std::size_t i = 0; i != n; ++i)
        rr += s.r.v[i] * s.r.v[i];
    s.rr = rr;
    s.rr0 = rr;
}

CHALPX_STEP("cg") void cg_step(step_runner& R, cg_state& s)
{
    if (!(s.rr > 1e-24 * s.rr0))
        cg_restart(s);
    R.loop("cg-spmv", s.items, cg_spmv_items, s.A, s.p, s.q);
    R.loop("cg-dot", s.items, dot_items, s.p, s.q, s.pq);
    s.alpha = s.rr / sum_of(s.pq);
    s.malpha = -s.alpha;
    R.loop("cg-axpy", s.items, axpy_items, s.x, s.p, s.alpha);
    R.loop("cg-axpy", s.items, axpy_items, s.r, s.q, s.malpha);
    R.loop("cg-dot", s.items, dot_items, s.r, s.r, s.rrp);
    s.rr_new = sum_of(s.rrp);
    s.beta = s.rr > 0 ? s.rr_new / s.rr : 0.0;
    s.rr = s.rr_new;
    R.loop("cg-xpay", s.items, xpay_items, s.p, s.r, s.beta);
    R.end();
}

// =================================================================== mp
// Tn = T + 0.1 * (5-point Laplacian of T), rows [b, e) of the interior
[[gnu::noinline]] CHALPX_LOOP("mp-diffuse") void diffuse_items(
    grid const& T, grid& Tn, std::uint32_t b, std::uint32_t e)
{
    std::size_t const W = std::size_t(T.N) + 2;
    double const* __restrict in = T.v.data();
    double* __restrict out = Tn.v.data();
    for (std::size_t r = std::size_t(b) + 1; r != std::size_t(e) + 1; ++r)
    {
        double const* up = in + (r - 1) * W;
        double const* mid = in + r * W;
        double const* dn = in + (r + 1) * W;
        double* o = out + r * W;
        for (std::size_t j = 1; j != W - 1; ++j)
            o[j] = mid[j] + 0.1 * (up[j] + dn[j] + mid[j - 1] + mid[j + 1] - 4.0 * mid[j]);
    }
}

// a small reaction per cell, k.iters Euler steps, its rate depends on T
[[gnu::noinline]] CHALPX_LOOP("mp-react") void react_items(
    grid const& T, grid const& C, chem const& k, grid& Cn, std::uint32_t b, std::uint32_t e)
{
    std::size_t const W = std::size_t(T.N) + 2;
    double const* __restrict t = T.v.data();
    double const* __restrict c = C.v.data();
    double* __restrict o = Cn.v.data();
    double const dt = k.dt;
    for (std::size_t r = std::size_t(b) + 1; r != std::size_t(e) + 1; ++r)
        for (std::size_t j = 1; j != W - 1; ++j)
        {
            double const tt = t[r * W + j];
            double const rate = 0.5 + 0.4 * tt / (1.0 + tt * tt);
            double x = c[r * W + j];
            for (int it = 0; it != k.iters; ++it)
                x = x + dt * (rate * (1.0 - x) - x * x / (1.0 + x));
            o[r * W + j] = x;
        }
}

// particles move down the temperature gradient and pick up heat
[[gnu::noinline]] CHALPX_LOOP("mp-advect") void advect_items(
    grid const& T, particles& P, std::uint32_t b, std::uint32_t e)
{
    std::size_t const W = std::size_t(T.N) + 2;
    double const lim = double(T.N);
    double const* __restrict t = T.v.data();
    for (std::size_t i = std::size_t(b) * P.per; i != std::size_t(e) * P.per; ++i)
    {
        double x = P.x[i], y = P.y[i];
        std::size_t const cx = std::size_t(x), cy = std::size_t(y);
        double const gx = t[cy * W + cx + 1] - t[cy * W + cx - 1];
        double const gy = t[(cy + 1) * W + cx] - t[(cy - 1) * W + cx];
        x -= 0.5 * gx;
        y -= 0.5 * gy;
        // stay inside [1, N]
        x = x < 1.0 ? x + (lim - 1.0) : (x >= lim ? x - (lim - 1.0) : x);
        y = y < 1.0 ? y + (lim - 1.0) : (y >= lim ? y - (lim - 1.0) : y);
        P.x[i] = x;
        P.y[i] = y;
        P.h[i] += 0.01 * t[cy * W + cx];
    }
}

// one Jacobi-like sweep of a sparse operator: prn = rhs + M pr
[[gnu::noinline]] CHALPX_LOOP("mp-pressure") void pressure_items(
    csr const& M, vec const& pr, vec const& rhs, vec& prn, std::uint32_t b, std::uint32_t e)
{
    std::uint32_t const* __restrict rp = M.rowp.data();
    std::uint32_t const* __restrict cl = M.col.data();
    double const* __restrict va = M.val.data();
    double const* __restrict x = pr.v.data();
    for (std::size_t r = std::size_t(b) * M.per; r != std::size_t(e) * M.per; ++r)
    {
        double s = 0;
        for (std::uint32_t j = rp[r]; j != rp[r + 1]; ++j)
            s += va[j] * x[cl[j]];
        prn.v[r] = rhs.v[r] + s;
    }
}

// Tn += 0.01 Cn on the interior
[[gnu::noinline]] CHALPX_LOOP("mp-couple") void couple_items(
    grid const& Cn, grid& Tn, std::uint32_t b, std::uint32_t e)
{
    std::size_t const W = std::size_t(Tn.N) + 2;
    double const* __restrict c = Cn.v.data();
    double* __restrict t = Tn.v.data();
    for (std::size_t r = std::size_t(b) + 1; r != std::size_t(e) + 1; ++r)
        for (std::size_t j = 1; j != W - 1; ++j)
            t[r * W + j] += 0.01 * c[r * W + j];
}

// E[row] = sum of the row
[[gnu::noinline]] CHALPX_LOOP("mp-energy") void energy_items(
    grid const& Tn, vec& E, std::uint32_t b, std::uint32_t e)
{
    std::size_t const W = std::size_t(Tn.N) + 2;
    double const* __restrict t = Tn.v.data();
    for (std::size_t r = std::size_t(b) + 1; r != std::size_t(e) + 1; ++r)
    {
        double s0 = 0, s1 = 0;
        std::size_t j = 1;
        for (; j + 2 <= W - 1; j += 2)
        {
            s0 += t[r * W + j];
            s1 += t[r * W + j + 1];
        }
        for (; j != W - 1; ++j)
            s0 += t[r * W + j];
        E.v[r - 1] = s0 + s1;
    }
}

// One step. diffuse, react, advect and pressure touch different outputs and
// only READ the same inputs, so none waits for another; couple waits for
// diffuse (both write Tn) and react (it reads Cn); energy waits for couple.
// The swaps need everything done that touches T, Tn, C, Cn, pr or prn.
CHALPX_STEP("mp") void mp_step(step_runner& R, mp_state& w)
{
    R.loop("mp-diffuse", w.rows, diffuse_items, w.T, w.Tn);
    R.loop("mp-react", w.rows, react_items, w.T, w.C, w.k, w.Cn);
    R.loop("mp-advect", w.p_items, advect_items, w.T, w.P);
    R.loop("mp-pressure", w.m_items, pressure_items, w.M, w.pr, w.rhs, w.prn);
    R.loop("mp-couple", w.rows, couple_items, w.Cn, w.Tn);
    R.loop("mp-energy", w.rows, energy_items, w.Tn, w.E);
    std::swap(w.T.v, w.Tn.v);
    std::swap(w.C.v, w.Cn.v);
    std::swap(w.pr.v, w.prn.v);
    w.time += 1.0;
    R.end();
}

// =================================================================== pb
// C = A B, an item is 4 rows of C, in column blocks of 64
[[gnu::noinline]] CHALPX_LOOP("pb-mm") void mm_items(
    dense const& A, dense const& B, dense& C, std::uint32_t b, std::uint32_t e)
{
    std::size_t const K = A.cols, N = B.cols;
    constexpr std::size_t Rr = 4, J = 64;
    for (std::uint32_t it = b; it != e; ++it)
    {
        std::size_t const i0 = std::size_t(it) * Rr;
        for (std::size_t jb = 0; jb < N; jb += J)
        {
            std::size_t const jn = std::min(J, N - jb);
            double acc[Rr][J] = {};
            for (std::size_t k = 0; k != K; ++k)
            {
                double const* __restrict bk = B.a.data() + k * N + jb;
                double const a0 = A.a[(i0 + 0) * K + k], a1 = A.a[(i0 + 1) * K + k],
                             a2 = A.a[(i0 + 2) * K + k], a3 = A.a[(i0 + 3) * K + k];
                for (std::size_t j = 0; j != jn; ++j)
                {
                    acc[0][j] += a0 * bk[j];
                    acc[1][j] += a1 * bk[j];
                    acc[2][j] += a2 * bk[j];
                    acc[3][j] += a3 * bk[j];
                }
            }
            for (std::size_t r = 0; r != Rr; ++r)
                for (std::size_t j = 0; j != jn; ++j)
                    C.a[(i0 + r) * N + jb + j] = acc[r][j];
        }
    }
}

// y = A x, an item is x.per rows
[[gnu::noinline]] CHALPX_LOOP("pb-mv") void mv_items(
    dense const& A, vec const& x, vec& y, std::uint32_t b, std::uint32_t e)
{
    std::size_t const n = A.cols;
    double const* __restrict xx = x.v.data();
    for (std::size_t i = std::size_t(b) * y.per; i != std::size_t(e) * y.per; ++i)
    {
        double const* __restrict row = A.a.data() + i * n;
        double s0 = 0, s1 = 0;
        for (std::size_t j = 0; j + 1 < n; j += 2)
        {
            s0 += row[j] * xx[j];
            s1 += row[j + 1] * xx[j + 1];
        }
        y.v[i] = s0 + s1;
    }
}

// s = A^T r, an item is s.per columns (16): every row, a short piece of it
[[gnu::noinline]] CHALPX_LOOP("pb-mvt") void mvt_items(
    dense const& A, vec const& r, vec& s, std::uint32_t b, std::uint32_t e)
{
    std::size_t const n = A.cols, m = A.rows;
    constexpr std::size_t P = 16;
    for (std::uint32_t it = b; it != e; ++it)
    {
        std::size_t const j0 = std::size_t(it) * P;
        double acc[P] = {};
        for (std::size_t i = 0; i != m; ++i)
        {
            double const* __restrict row = A.a.data() + i * n + j0;
            double const ri = r.v[i];
            for (std::size_t j = 0; j != P; ++j)
                acc[j] += row[j] * ri;
        }
        for (std::size_t j = 0; j != P; ++j)
            s.v[j0 + j] = acc[j];
    }
}

// One step: 2mm (two dependent products) next to bicg (two independent
// matrix-vector products that only read A2).
CHALPX_STEP("pb") void pb_step(step_runner& R, pb_state& w)
{
    R.loop("pb-mm", w.mm_items, mm_items, w.A, w.B, w.tmp);
    R.loop("pb-mm", w.mm_items, mm_items, w.tmp, w.Cm, w.D);
    R.loop("pb-mv", w.mv_items, mv_items, w.A2, w.p, w.q);
    R.loop("pb-mvt", w.mv_items, mvt_items, w.A2, w.r, w.s);
    R.end();
}

// =================================================================== set up
double sum_of(vec const& v)
{
    double s = 0;
    for (double x : v.v)
        s += x;
    return s;
}

namespace {
    std::uint32_t scaled(std::uint32_t n, double size, std::uint32_t lo)
    {
        return std::max<std::uint32_t>(lo, std::uint32_t(double(n) * size));
    }
    double grid_sum(grid const& g)
    {
        double s = 0;
        for (double x : g.v)
            s += x;
        return s;
    }
}    // namespace

void cg_init(cg_state& s, double size)
{
    std::uint32_t const G = scaled(96, std::cbrt(size), 8);
    std::size_t const n = std::size_t(G) * G * G;
    s.A.per = G;    // an item is one pencil of G rows
    s.items = std::uint32_t(n / G);
    s.A.rowp.assign(n + 1, 0);
    s.A.col.clear();
    s.A.val.clear();
    s.A.col.reserve(7 * n);
    s.A.val.reserve(7 * n);
    auto id = [G](std::size_t x, std::size_t y, std::size_t z) { return (z * G + y) * G + x; };
    for (std::size_t z = 0; z != G; ++z)
        for (std::size_t y = 0; y != G; ++y)
            for (std::size_t x = 0; x != G; ++x)
            {
                auto add = [&](std::size_t c, double v) {
                    s.A.col.push_back(std::uint32_t(c));
                    s.A.val.push_back(v);
                };
                if (z > 0)
                    add(id(x, y, z - 1), -1.0);
                if (y > 0)
                    add(id(x, y - 1, z), -1.0);
                if (x > 0)
                    add(id(x - 1, y, z), -1.0);
                add(id(x, y, z), 6.0);
                if (x + 1 < G)
                    add(id(x + 1, y, z), -1.0);
                if (y + 1 < G)
                    add(id(x, y + 1, z), -1.0);
                if (z + 1 < G)
                    add(id(x, y, z + 1), -1.0);
                s.A.rowp[id(x, y, z) + 1] = std::uint32_t(s.A.col.size());
            }
    for (vec* v : {&s.x, &s.r, &s.p, &s.q})
        v->per = G;
    s.x.v.assign(n, 0.0);
    s.r.v.resize(n);
    s.p.v.resize(n);
    s.q.v.assign(n, 0.0);
    s.pq.v.assign(s.items, 0.0);
    s.rrp.v.assign(s.items, 0.0);
    s.pq.per = s.rrp.per = 1;
    cg_restart(s);
    s.rr_new = s.alpha = s.malpha = s.beta = 0;
}

double cg_checksum(cg_state const& s)
{
    return sum_of(s.x) + 3 * sum_of(s.r) + 7 * sum_of(s.p) + s.rr;
}

void mp_init(mp_state& w, double size)
{
    std::uint32_t const N = scaled(2048, std::sqrt(size), 64);
    std::size_t const W = std::size_t(N) + 2;
    for (grid* g : {&w.T, &w.Tn, &w.C, &w.Cn})
    {
        g->N = N;
        g->v.assign(W * W, 0.0);
    }
    for (std::size_t r = 1; r != W - 1; ++r)
        for (std::size_t j = 1; j != W - 1; ++j)
        {
            double const x = double(j) / double(W), y = double(r) / double(W);
            w.T.v[r * W + j] = 1.0 + std::sin(6.0 * x) * std::cos(4.0 * y);
            w.C.v[r * W + j] = 0.25 + 0.5 * x * y;
        }
    w.Tn.v = w.T.v;
    w.Cn.v = w.C.v;
    w.rows = N;
    // particles: 4096 per item
    std::uint32_t const np_items = scaled(256, size, 8);
    w.P.per = 4096;
    std::size_t const np = std::size_t(np_items) * w.P.per;
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(1.0, double(N) - 1e-9);
    w.P.x.resize(np);
    w.P.y.resize(np);
    for (std::size_t i = 0; i != np; ++i)
    {
        w.P.x[i] = u(rng);
        w.P.y[i] = u(rng);
    }
    w.P.h.assign(np, 0.0);
    w.p_items = np_items;
    // pressure: rows of 4..28 entries, one block in 8 heavier (like spmv)
    std::uint32_t const m_items = scaled(2048, size, 16);
    w.M.per = 256;
    std::size_t const rows = std::size_t(m_items) * w.M.per;
    w.M.rowp.assign(rows + 1, 0);
    for (std::size_t r = 0; r != rows; ++r)
    {
        std::uint32_t const h = std::uint32_t(r * 2654435761u) >> 7;
        std::uint32_t len = 4 + h % 25 + ((r / 4096) % 8 == 3 ? 48 : 0);
        w.M.rowp[r + 1] = w.M.rowp[r] + len;
    }
    std::size_t const nnz = w.M.rowp[rows];
    w.M.col.resize(nnz);
    w.M.val.resize(nnz);
    std::mt19937 rng2(7);
    std::uniform_int_distribution<std::uint32_t> any(0, std::uint32_t(rows - 1));
    std::uniform_int_distribution<int> near(-2048, 2048);
    for (std::size_t r = 0; r != rows; ++r)
    {
        std::uint32_t const len = w.M.rowp[r + 1] - w.M.rowp[r];
        for (std::uint32_t j = w.M.rowp[r]; j != w.M.rowp[r + 1]; ++j)
        {
            long long c = (j % 4 == 3) ? (long long)any(rng2) : (long long)r + near(rng2);
            c = std::clamp<long long>(c, 0, (long long)rows - 1);
            w.M.col[j] = std::uint32_t(c);
            w.M.val[j] = 0.5 / double(len);    // a contraction: the sweep stays bounded
        }
    }
    for (vec* v : {&w.pr, &w.prn, &w.rhs})
        v->per = w.M.per;
    w.pr.v.assign(rows, 0.0);
    w.prn.v.assign(rows, 0.0);
    w.rhs.v.resize(rows);
    for (std::size_t r = 0; r != rows; ++r)
        w.rhs.v[r] = double(r % 31) * 0.01;
    w.m_items = m_items;
    w.E.per = 1;
    w.E.v.assign(N, 0.0);
    w.k = chem{};
    w.time = 0;
}

double mp_checksum(mp_state const& w)
{
    double ps = 0;
    for (std::size_t i = 0; i != w.P.x.size(); ++i)
        ps += w.P.x[i] + 2 * w.P.y[i] + 3 * w.P.h[i];
    return grid_sum(w.T) + 2 * grid_sum(w.C) + 3 * sum_of(w.pr) + 5 * sum_of(w.E) + 1e-3 * ps;
}

void pb_init(pb_state& w, double size)
{
    std::uint32_t const N = scaled(768, std::cbrt(size), 64) / 64 * 64;
    for (dense* d : {&w.A, &w.B, &w.Cm, &w.tmp, &w.D})
    {
        d->rows = d->cols = N;
        d->a.assign(std::size_t(N) * N, 0.0);
    }
    for (std::size_t i = 0; i != std::size_t(N) * N; ++i)
    {
        w.A.a[i] = double(i % 17) * 0.01 - 0.08;
        w.B.a[i] = double(i % 23) * 0.005 - 0.05;
        w.Cm.a[i] = double(i % 13) * 0.01 - 0.06;
    }
    w.mm_items = N / 4;
    std::uint32_t const M = scaled(4096, std::sqrt(size), 256) / 16 * 16;
    w.A2.rows = w.A2.cols = M;
    w.A2.a.resize(std::size_t(M) * M);
    for (std::size_t i = 0; i != w.A2.a.size(); ++i)
        w.A2.a[i] = double((i * 7) % 29) * 0.001;
    for (vec* v : {&w.p, &w.q, &w.r, &w.s})
    {
        v->per = 16;
        v->v.assign(M, 0.0);
    }
    for (std::size_t i = 0; i != M; ++i)
    {
        w.p.v[i] = 1.0 + double(i % 5) * 0.1;
        w.r.v[i] = 0.5 + double(i % 3) * 0.2;
    }
    w.mv_items = M / 16;
}

double pb_checksum(pb_state const& w)
{
    double s = 0;
    for (double x : w.D.a)
        s += x;
    return s + 2 * sum_of(w.q) + 3 * sum_of(w.s);
}

}    // namespace apps
