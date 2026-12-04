//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The twelve loops of now in their own file so the
// CHALPX plugin can read them (kernels.cpp has no HPX: the analysis step is
// a quick clang -fsyntax-only on that one file).
// A loop = n items; X_items(d, b, e) runs items [b, e). Every item writes
// only its own outputs, so the result does not depend on who runs which
// item (the correctness check relies on it). All are noinline so every
// strategy runs the same machine code.

#pragma once

#include <chalpx/kinds.hpp>
#include <chalpx/steps.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace kern {

    struct fma_data
    {
        std::vector<double> x;
        int iters = 0;
    };

    // ---- l2
    struct tile_data
    {
        std::vector<double> x;
        std::size_t tile = 0;
        int passes = 0;
    };

    // ---- triad / store
    struct stream_data
    {
        std::vector<double> a, b, c;
        std::size_t per = 0;
        double value = 1;
    };

    // ---- gather
    struct gather_data
    {
        std::vector<double> table, y;
        std::vector<std::uint32_t> idx;
        std::size_t per = 0;
    };

    // ---- jacobi
    struct jacobi_data
    {
        std::vector<double> u, v;
        std::size_t per = 0, len = 0;
        bool flip = false;
    };

    // ---- spmv: y = A x, A in CSR. Rows have 4..28 entries, and one block
    //      of 4096 rows in 8 has 48 more (heavy items, like a graph's hubs).
    //      3 of 4 entries sit near the diagonal, 1 in 4 anywhere.
    struct spmv_data
    {
        std::vector<std::uint32_t> rowp, col;
        std::vector<double> val, x, y;
        std::size_t per = 0;
    };

    // ---- stencil: 2-D 5-point Jacobi on an N x N grid with a 1-cell halo;
    //      an item is one row
    struct stencil_data
    {
        std::vector<double> u, v;
        std::size_t N = 0;
        bool flip = false;
    };

    // ---- gemm: C = A B (N x N); an item is 4 rows of C, computed in
    //      column blocks of 64 kept in a small local array (L1)
    struct gemm_data
    {
        std::vector<double> A, B, C;
        std::size_t N = 0;
    };

    // ---- nbody: acceleration of every body from all others (positions
    //      fixed, so every call does the same work); an item is 16 bodies
    struct nbody_data
    {
        std::vector<double> x, y, z, m, ax, ay, az;
        std::size_t per = 0;
    };

    // ---- mandel: iterations until escape for every pixel; an item is
    //      4 rows. The set's inside costs max_it, the outside little.
    struct mandel_data
    {
        std::vector<std::uint16_t> it;
        std::size_t W = 0, H = 0, rows = 0;
        int max_it = 0;
    };
    // ---- the item functions (kernels.cpp; each marked CHALPX_LOOP there)
    void fma_items(fma_data& d, std::uint32_t b, std::uint32_t e);
    void chain_items(fma_data& d, std::uint32_t b, std::uint32_t e);
    void l2_items(tile_data& d, std::uint32_t b, std::uint32_t e);
    void triad_items(stream_data& d, std::uint32_t b, std::uint32_t e);
    void store_items(stream_data& d, std::uint32_t b, std::uint32_t e);
    void gather_items(gather_data& d, std::uint32_t b, std::uint32_t e);
    void jacobi_items(jacobi_data& d, std::uint32_t b, std::uint32_t e);
    void spmv_items(spmv_data& d, std::uint32_t b, std::uint32_t e);
    void stencil_items(stencil_data& d, std::uint32_t b, std::uint32_t e);
    void gemm_items(gemm_data& d, std::uint32_t b, std::uint32_t e);
    void nbody_items(nbody_data& d, std::uint32_t b, std::uint32_t e);
    void mandel_items(mandel_data& d, std::uint32_t b, std::uint32_t e);

    // ---- steps (kernels.cpp, each marked CHALPX_STEP). Each runs two loops
    // through a step_runner; the CHALPX plugin writes which one waits for which
    // (steps.hpp). The sizes are the loops' item counts.
    using chalpx::step_runner;
    void step_fma_store(step_runner& R, fma_data& f, stream_data& s,
        std::uint32_t nf, std::uint32_t ns);
    void step_nbody_stencil(step_runner& R, nbody_data& n, stencil_data& g,
        std::uint32_t nn, std::uint32_t ng);
    void step_chain_gather(step_runner& R, fma_data& c, gather_data& g,
        std::uint32_t nc, std::uint32_t ng);
    void step_mandel_triad(step_runner& R, mandel_data& m, stream_data& t,
        std::uint32_t nm, std::uint32_t nt);
    void step_spmv_l2(step_runner& R, spmv_data& s, tile_data& t,
        std::uint32_t ns, std::uint32_t nt);
    void step_triad_store(step_runner& R, stream_data& t, stream_data& s,
        std::uint32_t nt, std::uint32_t ns);    // may alias
    void step_stencil_twice(
        step_runner& R, stencil_data& g, std::uint32_t ng);    // same data
    // Hand-written kinds for each loop, kept only to compare with what the
    // plugin finds (sites_check, learn-hand).
    inline chalpx::loop_kind hand_kind(char const* loop)
    {
        using chalpx::loop_kind;
        struct row
        {
            char const* n;
            loop_kind k;
        };
        static constexpr row t[] = {{"fma", loop_kind::compute},
            {"chain", loop_kind::latency}, {"l2", loop_kind::cache},
            {"triad", loop_kind::stream}, {"store", loop_kind::store},
            {"gather", loop_kind::gather}, {"jacobi", loop_kind::cache},
            {"spmv", loop_kind::gather}, {"stencil", loop_kind::stream},
            {"gemm", loop_kind::compute}, {"nbody", loop_kind::compute},
            {"mandel", loop_kind::latency}};
        for (auto const& r : t)
            if (std::strcmp(r.n, loop) == 0)
                return r.k;
        return loop_kind::unknown;
    }

}    // namespace kern
