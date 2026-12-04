//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// NPB FT (3-D FFT PDE solver), ported from NPB-CPP's NPB-OMP/FT/ft.cpp
// (MIT, GMAP/PUCRS; originally NASA NPB 3.4).
// The original's OpenMP loops, and what they became here:
//   evolve           u0 *= twiddle, u1 = u0      (over z planes)   npb-ft-evolve
//   cffts1           FFTs along x                 (over z planes)   npb-ft-fftx
//   cffts2           FFTs along y                 (over z planes)   npb-ft-ffty
//   cffts3           FFTs along z                 (over y rows)     npb-ft-fftz, npb-ft-fftz-out
//   checksum         1024 points (a reduction)    a statement (it is tiny)
// One step = one NPB iteration: evolve, inverse 3-D FFT, checksum. The
// forward FFT of the initial condition (timed in NPB) runs in the first
// step after init(), and again every nt steps (with a parallel copy of the
// initial condition, npb-ft-copy), so steps nt+1..2nt repeat one NPB run. The index map and the initial condition (also timed in
// NPB, about 2 to 4% of its time for class B) are computed once and copied in
// by init().
// Each FFT is a column of the Stockham FFT of the original (cfftz, fftz2),
// done FFTBLOCK columns at a time. NPB-CPP builds with FFTBLOCK = 1; NPB 3.4
// uses 16 (pad 18), which is used here. Each column's arithmetic is the same
// whatever the block, so the results do not change.

#include "suites.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

namespace suites {

    namespace {
        constexpr int FFTBLOCK = 16;
        constexpr int FFTBLOCKPAD = 18;
        constexpr double FT_SEED = 314159265.0;
        constexpr double FT_A = 1220703125.0;
        constexpr double FT_PI = 3.141592653589793238;
        constexpr double FT_ALPHA = 1.0e-6;
    }

    struct dcx
    {
        double re, im;
    };
    static inline dcx c_add(dcx a, dcx b) { return {a.re + b.re, a.im + b.im}; }
    static inline dcx c_sub(dcx a, dcx b) { return {a.re - b.re, a.im - b.im}; }
    static inline dcx c_mul(dcx a, dcx b) { return {(a.re * b.re) - (a.im * b.im), (a.re * b.im) + (a.im * b.re)}; }
    static inline dcx c_mul2(dcx a, double b) { return {a.re * b, a.im * b}; }
    static inline dcx c_conj(dcx a) { return {a.re, -1.0 * a.im}; }
    static inline dcx c_div(dcx z1, dcx z2)
    {
        double const a = z1.re, b = z1.im, c = z2.re, d = z2.im;
        double const divisor = c * c + d * d;
        return {(a * c + b * d) / divisor, (b * c - a * d) / divisor};
    }
    static inline double c_abs(dcx x) { return std::sqrt((x.re * x.re) + (x.im * x.im)); }

    // a z, y, x grid: v[(k*ny + j)*nx + i], as the original's u[k][j][i]
    struct ft_grid
    {
        std::vector<dcx> v;
        int nx = 0, ny = 0, nz = 0;
        dcx& at(int k, int j, int i) { return v[(std::size_t(k) * std::size_t(ny) + std::size_t(j)) * std::size_t(nx) + std::size_t(i)]; }
        dcx const& at(int k, int j, int i) const { return v[(std::size_t(k) * std::size_t(ny) + std::size_t(j)) * std::size_t(nx) + std::size_t(i)]; }
    };
    struct ft_twiddle
    {
        std::vector<double> v;
        int nx = 0, ny = 0;
    };
    // direction and roots of unity of one FFT (u of the original)
    struct ft_fft
    {
        int is = 1;
        std::vector<dcx> u;
    };

    static int ft_ilog2(int n)
    {
        if (n == 1)
            return 0;
        int lg = 1, nn = 2;
        while (nn < n)
        {
            nn *= 2;
            lg += 1;
        }
        return lg;
    }

    // the l-th iteration of the second variant of the Stockham FFT (fftz2)
    static void fftz2(int is, int l, int m, int n, dcx const* u, dcx const* x, dcx* y)
    {
        int const n1 = n / 2;
        int const lk = 1 << (l - 1);
        int const li = 1 << (m - l);
        int const lj = 2 * lk;
        int const ku = li;
        for (int i = 0; i <= li - 1; i++)
        {
            int const i11 = i * lk;
            int const i12 = i11 + n1;
            int const i21 = i * lj;
            int const i22 = i21 + lk;
            dcx const u1 = is >= 1 ? u[ku + i] : c_conj(u[ku + i]);
            for (int k = 0; k <= lk - 1; k++)
                for (int j = 0; j < FFTBLOCK; j++)
                {
                    dcx const x11 = x[(i11 + k) * FFTBLOCKPAD + j];
                    dcx const x21 = x[(i12 + k) * FFTBLOCKPAD + j];
                    y[(i21 + k) * FFTBLOCKPAD + j] = c_add(x11, x21);
                    y[(i22 + k) * FFTBLOCKPAD + j] = c_mul(u1, c_sub(x11, x21));
                }
        }
    }

    // FFTBLOCK FFTs of length n = 2^m on x (columns), y is scratch (cfftz)
    static void cfftz(int is, int m, int n, dcx const* u, dcx* x, dcx* y)
    {
        for (int l = 1; l <= m; l += 2)
        {
            fftz2(is, l, m, n, u, x, y);
            if (l == m)
            {
                for (int j = 0; j < n; j++)
                    for (int i = 0; i < FFTBLOCK; i++)
                        x[j * FFTBLOCKPAD + i] = y[j * FFTBLOCKPAD + i];
                break;
            }
            fftz2(is, l + 1, m, n, u, y, x);
        }
    }

    static dcx* ft_scratch(int which, std::size_t n)
    {
        thread_local std::vector<dcx> y1, y2;
        std::vector<dcx>& y = which == 0 ? y1 : y2;
        if (y.size() < n)
            y.resize(n);
        return y.data();
    }

    // cffts1 for z planes [b, e): FFTs along x
    static void cffts1(ft_fft const& f, ft_grid const& x, ft_grid& xout, std::uint32_t b, std::uint32_t e)
    {
        int const d1 = x.nx, d2 = x.ny;
        int const logd1 = ft_ilog2(d1);
        dcx* y1 = ft_scratch(0, std::size_t(d1) * FFTBLOCKPAD);
        dcx* y2 = ft_scratch(1, std::size_t(d1) * FFTBLOCKPAD);
        for (int k = int(b); k < int(e); k++)
            for (int jj = 0; jj <= d2 - FFTBLOCK; jj += FFTBLOCK)
            {
                for (int j = 0; j < FFTBLOCK; j++)
                    for (int i = 0; i < d1; i++)
                        y1[i * FFTBLOCKPAD + j] = x.at(k, j + jj, i);
                cfftz(f.is, logd1, d1, f.u.data(), y1, y2);
                for (int j = 0; j < FFTBLOCK; j++)
                    for (int i = 0; i < d1; i++)
                        xout.at(k, j + jj, i) = y1[i * FFTBLOCKPAD + j];
            }
    }

    // cffts2 for z planes [b, e): FFTs along y
    static void cffts2(ft_fft const& f, ft_grid const& x, ft_grid& xout, std::uint32_t b, std::uint32_t e)
    {
        int const d1 = x.nx, d2 = x.ny;
        int const logd2 = ft_ilog2(d2);
        dcx* y1 = ft_scratch(0, std::size_t(d2) * FFTBLOCKPAD);
        dcx* y2 = ft_scratch(1, std::size_t(d2) * FFTBLOCKPAD);
        for (int k = int(b); k < int(e); k++)
            for (int ii = 0; ii <= d1 - FFTBLOCK; ii += FFTBLOCK)
            {
                for (int j = 0; j < d2; j++)
                    for (int i = 0; i < FFTBLOCK; i++)
                        y1[j * FFTBLOCKPAD + i] = x.at(k, j, i + ii);
                cfftz(f.is, logd2, d2, f.u.data(), y1, y2);
                for (int j = 0; j < d2; j++)
                    for (int i = 0; i < FFTBLOCK; i++)
                        xout.at(k, j, i + ii) = y1[j * FFTBLOCKPAD + i];
            }
    }

    // cffts3 for y rows [b, e): FFTs along z
    static void cffts3(ft_fft const& f, ft_grid const& x, ft_grid& xout, std::uint32_t b, std::uint32_t e)
    {
        int const d1 = x.nx, d3 = x.nz;
        int const logd3 = ft_ilog2(d3);
        dcx* y1 = ft_scratch(0, std::size_t(d3) * FFTBLOCKPAD);
        dcx* y2 = ft_scratch(1, std::size_t(d3) * FFTBLOCKPAD);
        for (int j = int(b); j < int(e); j++)
            for (int ii = 0; ii <= d1 - FFTBLOCK; ii += FFTBLOCK)
            {
                for (int k = 0; k < d3; k++)
                    for (int i = 0; i < FFTBLOCK; i++)
                        y1[k * FFTBLOCKPAD + i] = x.at(k, j, i + ii);
                cfftz(f.is, logd3, d3, f.u.data(), y1, y2);
                for (int k = 0; k < d3; k++)
                    for (int i = 0; i < FFTBLOCK; i++)
                        xout.at(k, j, i + ii) = y1[k * FFTBLOCKPAD + i];
            }
    }

    // ------------------------------------------------------------ the loops
    // In place (xin = xout, as the original calls them inside fft()): one
    // item touches only its own planes (rows for z), so in place is safe.
    [[gnu::noinline]] CHALPX_LOOP("npb-ft-fftx") void ft_fftx_items(
        ft_fft const& f, ft_grid& x, std::uint32_t b, std::uint32_t e)
    {
        cffts1(f, x, x, b, e);
    }
    [[gnu::noinline]] CHALPX_LOOP("npb-ft-ffty") void ft_ffty_items(
        ft_fft const& f, ft_grid& x, std::uint32_t b, std::uint32_t e)
    {
        cffts2(f, x, x, b, e);
    }
    [[gnu::noinline]] CHALPX_LOOP("npb-ft-fftz") void ft_fftz_items(
        ft_fft const& f, ft_grid& x, std::uint32_t b, std::uint32_t e)
    {
        cffts3(f, x, x, b, e);
    }
    [[gnu::noinline]] CHALPX_LOOP("npb-ft-fftz-out") void ft_fftz_out_items(
        ft_fft const& f, ft_grid const& x, ft_grid& xout, std::uint32_t b, std::uint32_t e)
    {
        cffts3(f, x, xout, b, e);
    }
    [[gnu::noinline]] CHALPX_LOOP("npb-ft-copy") void ft_copy_items(
        ft_grid const& src, ft_grid& dst, std::uint32_t b, std::uint32_t e)
    {
        std::size_t const plane = std::size_t(src.nx) * std::size_t(src.ny);
        std::copy(src.v.begin() + std::ptrdiff_t(plane * b), src.v.begin() + std::ptrdiff_t(plane * e),
            dst.v.begin() + std::ptrdiff_t(plane * b));
    }
    [[gnu::noinline]] CHALPX_LOOP("npb-ft-evolve") void ft_evolve_items(
        ft_twiddle const& tw, ft_grid& u0, ft_grid& u1, std::uint32_t b, std::uint32_t e)
    {
        int const d1 = u0.nx, d2 = u0.ny;
        for (int k = int(b); k < int(e); k++)
            for (int j = 0; j < d2; j++)
            {
                std::size_t const row = (std::size_t(k) * std::size_t(d2) + std::size_t(j)) * std::size_t(d1);
                for (int i = 0; i < d1; i++)
                {
                    u0.v[row + std::size_t(i)] = c_mul2(u0.v[row + std::size_t(i)], tw.v[row + std::size_t(i)]);
                    u1.v[row + std::size_t(i)] = u0.v[row + std::size_t(i)];
                }
            }
    }

    // ------------------------------------------------------------ state
    struct ft_state
    {
        char cls = 'B';
        int nx = 0, ny = 0, nz = 0, nt = 0;
        ft_grid u0, u1, start;    // start: the initial condition (u1 before the forward FFT)
        ft_twiddle tw;
        ft_fft fwd, inv;
        bool fwd_done = false;
        int iter = 0;
        dcx chk = {0, 0};
        std::vector<dcx> sums, ref;    // sums[1..nt]
    };

    static void ft_checksum(ft_state& s)
    {
        dcx chk = {0.0, 0.0};
        for (int j = 1; j <= 1024; j++)
        {
            int const q = j % s.nx;
            int const r = (3 * j) % s.ny;
            int const t = (5 * j) % s.nz;
            chk = c_add(chk, s.u1.at(t, r, q));
        }
        double const ntotal = double(s.nx) * double(s.ny) * double(s.nz);
        chk = {chk.re / ntotal, chk.im / ntotal};
        ++s.iter;
        s.chk = chk;
        if (s.iter <= s.nt)
            s.sums[std::size_t(s.iter)] = chk;
    }

    CHALPX_STEP("npb-ft-forward") void ft_forward(step_runner& R, ft_state& s)
    {
        R.loop("npb-ft-copy", std::uint32_t(s.nz), ft_copy_items, s.start, s.u1);
        R.loop("npb-ft-fftx", std::uint32_t(s.nz), ft_fftx_items, s.fwd, s.u1);
        R.loop("npb-ft-ffty", std::uint32_t(s.nz), ft_ffty_items, s.fwd, s.u1);
        R.loop("npb-ft-fftz-out", std::uint32_t(s.ny), ft_fftz_out_items, s.fwd, s.u1, s.u0);
        R.end();
    }

    CHALPX_STEP("npb-ft-iter") void ft_iter(step_runner& R, ft_state& s)
    {
        R.loop("npb-ft-evolve", std::uint32_t(s.nz), ft_evolve_items, s.tw, s.u0, s.u1);
        R.loop("npb-ft-fftz", std::uint32_t(s.ny), ft_fftz_items, s.inv, s.u1);
        R.loop("npb-ft-ffty", std::uint32_t(s.nz), ft_ffty_items, s.inv, s.u1);
        R.loop("npb-ft-fftx", std::uint32_t(s.nz), ft_fftx_items, s.inv, s.u1);
        ft_checksum(s);
        R.end();
    }

    static void ft_step(step_runner& R, ft_state& s)
    {
        if (!s.fwd_done)
        {
            R.begin_step("npb-ft-forward");
            ft_forward(R, s);
            s.fwd_done = true;
        }
        R.begin_step("npb-ft-iter");
        ft_iter(R, s);
        // Wrap around every nt steps: the next step starts a fresh NPB run
        // (copy of the initial condition, forward FFT). Without this, evolve
        // keeps multiplying by twiddle (< 1) forever, the high modes decay
        // into denormal numbers and every step becomes many times slower.
        if (s.iter % s.nt == 0)
            s.fwd_done = false;
    }

    // ------------------------------------------------------------ setup (the original's)
    static void ft_ipow46(double a, int exponent, double* result)
    {
        *result = 1;
        if (exponent == 0)
            return;
        double q = a, r = 1;
        int n = exponent;
        while (n > 1)
        {
            int const n2 = n / 2;
            if (n2 * 2 == n)
            {
                (void)randlc(&q, q);
                n = n2;
            }
            else
            {
                (void)randlc(&r, q);
                n = n - 1;
            }
        }
        (void)randlc(&r, q);
        *result = r;
    }

    static void ft_fft_init(ft_fft& f, int n, int is)
    {
        f.is = is;
        f.u.assign(std::size_t(n), dcx{0, 0});
        int const m = ft_ilog2(n);
        f.u[0] = {double(m), 0.0};
        int ku = 2, ln = 1;
        for (int j = 1; j <= m; j++)
        {
            double const t = FT_PI / ln;
            for (int i = 0; i <= ln - 1; i++)
            {
                double const ti = i * t;
                f.u[std::size_t(i + ku - 1)] = {std::cos(ti), std::sin(ti)};
            }
            ku = ku + ln;
            ln = 2 * ln;
        }
    }

    static void ft_setup(ft_state& s, char cls)
    {
        s.cls = cls;
        switch (cls)
        {
        case 'S': s.nx = 64; s.ny = 64; s.nz = 64; s.nt = 6; break;
        case 'W': s.nx = 128; s.ny = 128; s.nz = 32; s.nt = 6; break;
        case 'A': s.nx = 256; s.ny = 256; s.nz = 128; s.nt = 6; break;
        case 'C': s.nx = 512; s.ny = 512; s.nz = 512; s.nt = 20; break;
        default: s.cls = 'B'; s.nx = 512; s.ny = 256; s.nz = 256; s.nt = 20; break;
        }
        std::size_t const ntotal = std::size_t(s.nx) * std::size_t(s.ny) * std::size_t(s.nz);
        for (ft_grid* g : {&s.u0, &s.u1, &s.start})
        {
            g->v.assign(ntotal, dcx{0, 0});
            g->nx = s.nx;
            g->ny = s.ny;
            g->nz = s.nz;
        }
        s.tw.v.assign(ntotal, 0.0);
        s.tw.nx = s.nx;
        s.tw.ny = s.ny;

        // compute_indexmap
        double const ap = -4.0 * FT_ALPHA * FT_PI * FT_PI;
        for (int k = 0; k < s.nz; k++)
        {
            int const kk = ((k + s.nz / 2) % s.nz) - s.nz / 2;
            int const kk2 = kk * kk;
            for (int j = 0; j < s.ny; j++)
            {
                int const jj = ((j + s.ny / 2) % s.ny) - s.ny / 2;
                int const kj2 = jj * jj + kk2;
                for (int i = 0; i < s.nx; i++)
                {
                    int const ii = ((i + s.nx / 2) % s.nx) - s.nx / 2;
                    s.tw.v[(std::size_t(k) * std::size_t(s.ny) + std::size_t(j)) * std::size_t(s.nx) + std::size_t(i)] =
                        std::exp(ap * double(ii * ii + kj2));
                }
            }
        }

        // compute_initial_conditions (into start)
        double start = FT_SEED, an = 0;
        ft_ipow46(FT_A, 0, &an);
        (void)randlc(&start, an);
        ft_ipow46(FT_A, 2 * s.nx * s.ny, &an);
        std::vector<double> starts(std::size_t(s.nz));
        starts[0] = start;
        for (int k = 1; k < s.nz; k++)
        {
            (void)randlc(&start, an);
            starts[std::size_t(k)] = start;
        }
        for (int k = 0; k < s.nz; k++)
        {
            double x0 = starts[std::size_t(k)];
            for (int j = 0; j < s.ny; j++)
                vranlc(2 * s.nx, &x0, FT_A, &s.start.at(k, j, 0).re);
        }

        int const maxdim = std::max(s.nx, std::max(s.ny, s.nz));
        ft_fft_init(s.fwd, maxdim, 1);
        ft_fft_init(s.inv, maxdim, -1);

        s.sums.assign(std::size_t(s.nt) + 1, dcx{0, 0});
        s.ref.assign(std::size_t(s.nt) + 1, dcx{0, 0});
        static double const ref_s[] = {5.546087004964E+02, 4.845363331978E+02, 5.546385409189E+02, 4.865304269511E+02,
            5.546148406171E+02, 4.883910722336E+02, 5.545423607415E+02, 4.901273169046E+02, 5.544255039624E+02,
            4.917475857993E+02, 5.542683411902E+02, 4.932597244941E+02};
        static double const ref_w[] = {5.673612178944E+02, 5.293246849175E+02, 5.631436885271E+02, 5.282149986629E+02,
            5.594024089970E+02, 5.270996558037E+02, 5.560698047020E+02, 5.260027904925E+02, 5.530898991250E+02,
            5.249400845633E+02, 5.504159734538E+02, 5.239212247086E+02};
        static double const ref_a[] = {5.046735008193E+02, 5.114047905510E+02, 5.059412319734E+02, 5.098809666433E+02,
            5.069376896287E+02, 5.098144042213E+02, 5.077892868474E+02, 5.101336130759E+02, 5.085233095391E+02,
            5.104914655194E+02, 5.091487099959E+02, 5.107917842803E+02};
        static double const ref_b[] = {5.177643571579E+02, 5.077803458597E+02, 5.154521291263E+02, 5.088249431599E+02,
            5.146409228649E+02, 5.096208912659E+02, 5.142378756213E+02, 5.101023387619E+02, 5.139626667737E+02,
            5.103976610617E+02, 5.137423460082E+02, 5.105948019802E+02, 5.135547056878E+02, 5.107404165783E+02,
            5.133910925466E+02, 5.108576573661E+02, 5.132470705390E+02, 5.109577278523E+02, 5.131197729984E+02,
            5.110460304483E+02, 5.130070319283E+02, 5.111252433800E+02, 5.129070537032E+02, 5.111968077718E+02,
            5.128182883502E+02, 5.112616233064E+02, 5.127393733383E+02, 5.113203605551E+02, 5.126691062020E+02,
            5.113735928093E+02, 5.126064276004E+02, 5.114218460548E+02, 5.125504076570E+02, 5.114656139760E+02,
            5.125002331720E+02, 5.115053595966E+02, 5.124551951846E+02, 5.115415130407E+02, 5.124146770029E+02,
            5.115744692211E+02};
        static double const ref_c[] = {5.195078707457E+02, 5.149019699238E+02, 5.155422171134E+02, 5.127578201997E+02,
            5.144678022222E+02, 5.122251847514E+02, 5.140150594328E+02, 5.121090289018E+02, 5.137550426810E+02,
            5.121143685824E+02, 5.135811056728E+02, 5.121496764568E+02, 5.134569343165E+02, 5.121870921893E+02,
            5.133651975661E+02, 5.122193250322E+02, 5.132955192805E+02, 5.122454735794E+02, 5.132410471738E+02,
            5.122663649603E+02, 5.131971141679E+02, 5.122830879827E+02, 5.131605205716E+02, 5.122965869718E+02,
            5.131290734194E+02, 5.123075927445E+02, 5.131012720314E+02, 5.123166486553E+02, 5.130760908195E+02,
            5.123241541685E+02, 5.130528295923E+02, 5.123304037599E+02, 5.130310107773E+02, 5.123356167976E+02,
            5.130103090133E+02, 5.123399592211E+02, 5.129905029333E+02, 5.123435588985E+02, 5.129714421109E+02,
            5.123465164008E+02};
        double const* r = s.cls == 'S' ? ref_s : s.cls == 'W' ? ref_w : s.cls == 'A' ? ref_a : s.cls == 'C' ? ref_c : ref_b;
        for (int i = 1; i <= s.nt; ++i)
            s.ref[std::size_t(i)] = {r[2 * (i - 1)], r[2 * (i - 1) + 1]};
    }

    static void ft_reset(ft_state& s)
    {
        std::copy(s.start.v.begin(), s.start.v.end(), s.u1.v.begin());
        std::fill(s.u0.v.begin(), s.u0.v.end(), dcx{0, 0});
        s.fwd_done = false;
        s.iter = 0;
        s.chk = {0, 0};
        std::fill(s.sums.begin(), s.sums.end(), dcx{0, 0});
    }

    suite_program make_npb_ft(char cls)
    {
        auto s = std::make_shared<ft_state>();
        auto built = std::make_shared<char>(0);
        suite_program P;
        P.name = "npb-ft";
        P.what = std::string("NAS FT class ") + cls + ": 3-D FFT PDE (evolve, inverse FFT, checksum per step)";
        P.init = [s, built, cls] {
            if (!*built)
            {
                ft_setup(*s, cls);
                *built = 1;
            }
            ft_reset(*s);
        };
        P.step = [s](step_runner& R) { ft_step(R, *s); };
        P.checksum = [s] { return s->chk.re + 2 * s->chk.im + double(s->iter); };
        P.niter = cls == 'S' || cls == 'W' || cls == 'A' ? 6 : 20;
        P.verify = [s](bool& ok) {
            ok = s->iter >= s->nt;
            double worst = 0;
            for (int i = 1; i <= s->nt; ++i)
            {
                double const err = c_abs(c_div(c_sub(s->sums[std::size_t(i)], s->ref[std::size_t(i)]), s->ref[std::size_t(i)]));
                worst = std::max(worst, err);
                if (!(err <= 1.0e-12))
                    ok = false;
            }
            char buf[200];
            std::snprintf(buf, sizeof buf, "checksum %d: %.12e %.12e (worst error of %d: %.2e)", s->nt,
                s->sums[std::size_t(s->nt)].re, s->sums[std::size_t(s->nt)].im, s->nt, worst);
            return std::string(buf);
        };
        return P;
    }

}    // namespace suites
