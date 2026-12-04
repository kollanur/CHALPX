//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The bodies of the twelve loops, each marked CHALPX_LOOP so
// the CHALPX plugin finds it, analyzes it and writes its record. Plain C++,
// no HPX. The code is unchanged.

#include "kernels.hpp"
#include "common.hpp"    // KEEP

#include <chalpx/sites.hpp>    // CHALPX_LOOP

#include <algorithm>
#include <cmath>

namespace kern {

[[gnu::noinline]] CHALPX_LOOP("fma") void fma_items(fma_data& d, std::uint32_t b, std::uint32_t e)
{
    double const m = 0.9999999, c = 1e-7;
    for (std::uint32_t i = b; i != e; ++i)
    {
        double v[16];
        for (int k = 0; k != 16; ++k)
            v[k] = d.x[i] + k * 1e-3;
        for (int it = 0; it != d.iters; ++it)
            for (int k = 0; k != 16; ++k)
            {
                v[k] = v[k] * m + c;
                KEEP(v[k]);
            }
        double s = 0;
        for (double y : v)
            s += y;
        d.x[i] = s * (1.0 / 16);
    }
}

[[gnu::noinline]] CHALPX_LOOP("chain") void chain_items(fma_data& d, std::uint32_t b, std::uint32_t e)
{
    double const m = 0.9999999, c = 1e-7;
    for (std::uint32_t i = b; i != e; ++i)
    {
        double v = d.x[i];
        for (int it = 0; it != d.iters; ++it)
        {
            v = v * m + c;
            KEEP(v);
        }
        d.x[i] = v;
    }
}

[[gnu::noinline]] CHALPX_LOOP("l2") void l2_items(tile_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t t = b; t != e; ++t)
    {
        double* p = d.x.data() + std::size_t(t) * d.tile;
        for (int k = 0; k != d.passes; ++k)
        {
            for (std::size_t i = 0; i != d.tile; ++i)
                p[i] = p[i] * 0.999 + 0.001;
            asm volatile("" ::: "memory");
        }
    }
}

[[gnu::noinline]] CHALPX_LOOP("triad") void triad_items(stream_data& d, std::uint32_t b, std::uint32_t e)
{
    double* __restrict a = d.a.data();
    double const* __restrict x = d.b.data();
    double const* __restrict y = d.c.data();
    for (std::size_t i = std::size_t(b) * d.per; i != std::size_t(e) * d.per; ++i)
        a[i] = x[i] + 0.5 * y[i];
}

[[gnu::noinline]] CHALPX_LOOP("store") void store_items(stream_data& d, std::uint32_t b, std::uint32_t e)
{
    double* __restrict a = d.a.data();
    double const v = d.value;
    for (std::size_t i = std::size_t(b) * d.per; i != std::size_t(e) * d.per; ++i)
        a[i] = v + double(i) * 1e-9;    // never an all-zero line
}

[[gnu::noinline]] CHALPX_LOOP("gather") void gather_items(gather_data& d, std::uint32_t b, std::uint32_t e)
{
    double const* t = d.table.data();
    std::uint32_t const* ix = d.idx.data();
    for (std::size_t r = std::size_t(b) * d.per; r != std::size_t(e) * d.per; ++r)
    {
        double s = 0;
        for (int k = 0; k != 8; ++k)
            s += t[ix[r * 8 + std::size_t(k)]];
        d.y[r] = s;
    }
}

[[gnu::noinline]] CHALPX_LOOP("jacobi") void jacobi_items(jacobi_data& d, std::uint32_t b, std::uint32_t e)
{
    double const* __restrict in = (d.flip ? d.v : d.u).data() + 2;
    double* __restrict out = (d.flip ? d.u : d.v).data() + 2;
    double const w0 = 0.4, w1 = 0.2, w2 = 0.1;
    for (std::size_t i = std::size_t(b) * d.per; i != std::size_t(e) * d.per; ++i)
        out[i] = w0 * in[i] + w1 * (in[i - 1] + in[i + 1]) + w2 * (in[i - 2] + in[i + 2]);
}

[[gnu::noinline]] CHALPX_LOOP("spmv") void spmv_items(spmv_data& d, std::uint32_t b, std::uint32_t e)
{
    std::uint32_t const* __restrict rp = d.rowp.data();
    std::uint32_t const* __restrict cl = d.col.data();
    double const* __restrict v = d.val.data();
    double const* __restrict x = d.x.data();
    for (std::size_t r = std::size_t(b) * d.per; r != std::size_t(e) * d.per; ++r)
    {
        double s = 0;
        for (std::uint32_t j = rp[r]; j != rp[r + 1]; ++j)
            s += v[j] * x[cl[j]];
        d.y[r] = s;
    }
}

[[gnu::noinline]] CHALPX_LOOP("stencil") void stencil_items(stencil_data& d, std::uint32_t b, std::uint32_t e)
{
    std::size_t const W = d.N + 2;
    double const* __restrict in = (d.flip ? d.v : d.u).data();
    double* __restrict out = (d.flip ? d.u : d.v).data();
    for (std::size_t r = std::size_t(b) + 1; r != std::size_t(e) + 1; ++r)
    {
        double const* up = in + (r - 1) * W;
        double const* mid = in + r * W;
        double const* dn = in + (r + 1) * W;
        double* o = out + r * W;
        for (std::size_t j = 1; j != d.N + 1; ++j)
            o[j] = 0.5 * mid[j] + 0.125 * (up[j] + dn[j] + mid[j - 1] + mid[j + 1]);
    }
}

[[gnu::noinline]] CHALPX_LOOP("gemm") void gemm_items(gemm_data& d, std::uint32_t b, std::uint32_t e)
{
    std::size_t const N = d.N;
    constexpr std::size_t R = 4, J = 64;
    for (std::uint32_t it = b; it != e; ++it)
    {
        std::size_t const i0 = std::size_t(it) * R;
        for (std::size_t jb = 0; jb < N; jb += J)
        {
            std::size_t const jn = std::min(J, N - jb);
            double acc[R][J] = {};
            for (std::size_t k = 0; k != N; ++k)
            {
                double const* __restrict bk = d.B.data() + k * N + jb;
                double const a0 = d.A[(i0 + 0) * N + k], a1 = d.A[(i0 + 1) * N + k],
                             a2 = d.A[(i0 + 2) * N + k], a3 = d.A[(i0 + 3) * N + k];
                for (std::size_t j = 0; j != jn; ++j)
                {
                    acc[0][j] += a0 * bk[j];
                    acc[1][j] += a1 * bk[j];
                    acc[2][j] += a2 * bk[j];
                    acc[3][j] += a3 * bk[j];
                }
            }
            for (std::size_t r = 0; r != R; ++r)
                for (std::size_t j = 0; j != jn; ++j)
                    d.C[(i0 + r) * N + jb + j] = acc[r][j];
        }
    }
}

[[gnu::noinline]] CHALPX_LOOP("nbody") void nbody_items(nbody_data& d, std::uint32_t b, std::uint32_t e)
{
    std::size_t const N = d.x.size();
    double const* __restrict X = d.x.data();
    double const* __restrict Y = d.y.data();
    double const* __restrict Z = d.z.data();
    double const* __restrict M = d.m.data();
    for (std::size_t i = std::size_t(b) * d.per; i != std::size_t(e) * d.per; ++i)
    {
        double fx = 0, fy = 0, fz = 0;
        double const xi = X[i], yi = Y[i], zi = Z[i];
        for (std::size_t j = 0; j != N; ++j)
        {
            double const dx = X[j] - xi, dy = Y[j] - yi, dz = Z[j] - zi;
            double const r2 = dx * dx + dy * dy + dz * dz + 1e-3;
            double const inv = 1.0 / std::sqrt(r2);
            double const s = M[j] * inv * inv * inv;
            fx += s * dx;
            fy += s * dy;
            fz += s * dz;
        }
        d.ax[i] = fx;
        d.ay[i] = fy;
        d.az[i] = fz;
    }
}

[[gnu::noinline]] CHALPX_LOOP("mandel") void mandel_items(mandel_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::size_t r = std::size_t(b) * d.rows; r != std::size_t(e) * d.rows; ++r)
    {
        double const ci = -1.25 + 2.5 * double(r) / double(d.H);
        for (std::size_t c = 0; c != d.W; ++c)
        {
            double const cr = -2.0 + 2.5 * double(c) / double(d.W);
            double zr = 0, zi = 0;
            int k = 0;
            while (k < d.max_it && zr * zr + zi * zi <= 4.0)
            {
                double const t = zr * zr - zi * zi + cr;
                zi = 2 * zr * zi + ci;
                zr = t;
                ++k;
            }
            d.it[r * d.W + c] = std::uint16_t(k);
        }
    }
}
}    // namespace kern

// ---- steps. The plugin reads these
// and writes one graph record per loop call (ELF section chalpx_graph).
// The sizes come in as plain numbers (step parameters taken by value), so
// reading them never waits for a loop.
namespace kern {

CHALPX_STEP("fma+store") void step_fma_store(step_runner& R, fma_data& f, stream_data& s, std::uint32_t nf, std::uint32_t ns)
{
    R.loop("fma", nf, fma_items, f);
    R.loop("store", ns, store_items, s);
    R.end();
}

CHALPX_STEP("nbody+stencil") void step_nbody_stencil(step_runner& R, nbody_data& n, stencil_data& g, std::uint32_t nn, std::uint32_t ng)
{
    R.loop("nbody", nn, nbody_items, n);
    R.loop("stencil", ng, stencil_items, g);
    R.end();
}

CHALPX_STEP("chain+gather") void step_chain_gather(step_runner& R, fma_data& c, gather_data& g, std::uint32_t nc, std::uint32_t ng)
{
    R.loop("chain", nc, chain_items, c);
    R.loop("gather", ng, gather_items, g);
    R.end();
}

CHALPX_STEP("mandel+triad") void step_mandel_triad(step_runner& R, mandel_data& m, stream_data& t, std::uint32_t nm, std::uint32_t nt)
{
    R.loop("mandel", nm, mandel_items, m);
    R.loop("triad", nt, triad_items, t);
    R.end();
}

CHALPX_STEP("spmv+l2") void step_spmv_l2(step_runner& R, spmv_data& s, tile_data& t, std::uint32_t ns, std::uint32_t nt)
{
    R.loop("spmv", ns, spmv_items, s);
    R.loop("l2", nt, l2_items, t);
    R.end();
}

// Two references of the same type: the program passes two different
// objects, but the compiler cannot know that. Edge: may alias. The
// runtime compares the two objects' addresses and drops the edge.
CHALPX_STEP("triad+store") void step_triad_store(step_runner& R, stream_data& t, stream_data& s, std::uint32_t nt, std::uint32_t ns)
{
    R.loop("triad", nt, triad_items, t);
    R.loop("store", ns, store_items, s);
    R.end();
}

// Two sweeps over the same grid: the second reads what the first wrote,
// and the statement in between needs the first one done.
CHALPX_STEP("stencil+stencil") void step_stencil_twice(step_runner& R, stencil_data& g, std::uint32_t ng)
{
    R.loop("stencil", ng, stencil_items, g);
    g.flip = !g.flip;
    R.loop("stencil", ng, stencil_items, g);
    g.flip = !g.flip;
    R.end();
}

}    // namespace kern
