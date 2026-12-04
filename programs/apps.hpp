//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Three whole programs. Each is a time step (a function
// marked CHALPX_STEP) that the program calls again and again; each step runs
// several loops of different kinds through a step_runner, with ordinary
// statements in between. The CHALPX plugin reads apps.cpp and writes, for
// every loop call, which earlier loop calls it must wait for.
//   cg   conjugate gradient on a 3-D 7-point Laplacian (the HPCG pattern):
//        spmv, two dot products, two axpys, one xpay per iteration, and the
//        scalar statements alpha = rr / (p.q), beta = rr_new / rr between them
//   mp   a small multiphysics step on a 2-D grid: heat diffusion (stream),
//        a chemistry update per cell (compute), particles moved through the
//        temperature field (gather), a pressure sweep on a sparse matrix
//        (gather, uneven rows), coupling and an energy sum (stream)
//   pb   two PolyBench kernels side by side: 2mm (D = (A B) C, compute) and
//        bicg (q = A2 p and s = A2^T r, memory)
// Every data type owns its memory (numbers and std::vectors only), so two
// different objects never share memory: the plugin relies on that.
// Every item writes only its own outputs, and sums are written per item and
// added up in a statement, so results do not depend on who runs which item
// (the correctness check compares them bit for bit with a serial run).

#pragma once

#include <chalpx/sites.hpp>
#include <chalpx/steps.hpp>

#include <cstdint>
#include <vector>

namespace apps {

    using chalpx::step_runner;

    // ------------------------------------------------------------ data
    struct vec    // a vector, items of `per` entries
    {
        std::vector<double> v;
        std::uint32_t per = 1;
    };

    struct csr    // a sparse matrix, items of `per` rows
    {
        std::vector<std::uint32_t> rowp, col;
        std::vector<double> val;
        std::uint32_t per = 1;
    };

    struct grid    // (N + 2) x (N + 2) with a halo; an item is one row
    {
        std::vector<double> v;
        std::uint32_t N = 0;
    };

    struct dense    // rows x cols, row-major
    {
        std::vector<double> a;
        std::uint32_t rows = 0, cols = 0;
    };

    struct particles    // positions and the heat each particle picked up
    {
        std::vector<double> x, y, h;
        std::uint32_t per = 1;
    };

    struct chem    // parameters of the chemistry update
    {
        int iters = 16;
        double dt = 0.05;
    };

    // ------------------------------------------------------------ cg
    struct cg_state
    {
        csr A;
        vec x, r, p, q;
        vec pq, rrp;    // partial sums, one per item
        double rr = 0, rr_new = 0, alpha = 0, malpha = 0, beta = 0;
        double rr0 =
            0;    // rr at the start of the solve (restart below 1e-24 rr0)
        std::uint32_t items = 0;
    };

    // ------------------------------------------------------------ mp
    struct mp_state
    {
        grid T, Tn, C, Cn;
        particles P;
        csr M;
        vec pr, prn, rhs;
        vec E;    // energy per row
        chem k;
        double time = 0;
        std::uint32_t rows = 0, p_items = 0, m_items = 0;
    };

    // ------------------------------------------------------------ pb
    struct pb_state
    {
        dense A, B, Cm, tmp, D;    // 2mm
        dense A2;                  // bicg
        vec p, q, r, s;
        std::uint32_t mm_items = 0, mv_items = 0;
    };

    // ---- item functions (apps.cpp, each marked CHALPX_LOOP)
    void cg_spmv_items(
        csr const& A, vec const& p, vec& q, std::uint32_t b, std::uint32_t e);
    void dot_items(vec const& x, vec const& y, vec& part, std::uint32_t b,
        std::uint32_t e);
    void axpy_items(vec& y, vec const& x, double const& a, std::uint32_t b,
        std::uint32_t e);
    void xpay_items(vec& p, vec const& r, double const& beta, std::uint32_t b,
        std::uint32_t e);
    void diffuse_items(
        grid const& T, grid& Tn, std::uint32_t b, std::uint32_t e);
    void react_items(grid const& T, grid const& C, chem const& k, grid& Cn,
        std::uint32_t b, std::uint32_t e);
    void advect_items(
        grid const& T, particles& P, std::uint32_t b, std::uint32_t e);
    void pressure_items(csr const& M, vec const& pr, vec const& rhs, vec& prn,
        std::uint32_t b, std::uint32_t e);
    void couple_items(
        grid const& Cn, grid& Tn, std::uint32_t b, std::uint32_t e);
    void energy_items(grid const& Tn, vec& E, std::uint32_t b, std::uint32_t e);
    void mm_items(dense const& A, dense const& B, dense& C, std::uint32_t b,
        std::uint32_t e);
    void mv_items(
        dense const& A, vec const& x, vec& y, std::uint32_t b, std::uint32_t e);
    void mvt_items(
        dense const& A, vec const& r, vec& s, std::uint32_t b, std::uint32_t e);

    // ---- the steps (apps.cpp, each marked CHALPX_STEP)
    void cg_step(step_runner& R, cg_state& s);
    void cg_restart(cg_state& s);    // a statement of cg_step: x = 0, r = p = b
    void mp_step(step_runner& R, mp_state& w);
    void pb_step(step_runner& R, pb_state& w);

    // ---- set up and check (apps.cpp, plain code). size scales the problem
    //      (1 = the sizes in the report).
    void cg_init(cg_state& s, double size);
    void mp_init(mp_state& w, double size);
    void pb_init(pb_state& w, double size);
    double cg_checksum(cg_state const& s);
    double mp_checksum(mp_state const& w);
    double pb_checksum(pb_state const& w);
    double sum_of(vec const& v);

}    // namespace apps
