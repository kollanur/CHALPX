//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What the ported LULESH 2.0 loops run through.
//
// Every `#pragma omp parallel for` loop of LULESH 2.0 (lulesh.cc) became
//     lulesh_for("lu-<function>-<k>", length, [&](Index_t i) { ...body... });
// with the body unchanged (tools: port_lulesh.py). lulesh_for splits the
// loop into items of LULESH_ITEM consecutive indices and runs them through
// the program's step_runner: CHALPX, HPX, OpenMP or TBB, whichever binary
// runs the program. The two dt reductions (Courant, hydro) keep one minimum
// per item, taken in item order, so the result does not depend on the runtime.

#pragma once

#ifndef USE_MPI
#define USE_MPI 0
#endif
#include "lulesh.h"

#include <chalpx/steps.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace lulesh_port {
    inline constexpr Index_t item = 64;    // indices per item
    inline chalpx::step_runner*& runner()
    {
        static chalpx::step_runner* r = nullptr;
        return r;
    }
}

inline std::size_t lulesh_items_of(Index_t length)
{
    return length <= 0 ? 0 : std::size_t((length + lulesh_port::item - 1) / lulesh_port::item);
}

// g(item, i0, i1) for every item [i0, i1) of [0, length)
template <typename G>
inline void lulesh_for_items(char const* name, Index_t length, G&& g)
{
    std::size_t const n = lulesh_items_of(length);
    if (n == 0)
        return;
    auto fn = [&g, length](std::uint32_t b, std::uint32_t e) {
        for (std::uint32_t it = b; it < e; ++it)
        {
            Index_t const i0 = Index_t(it) * lulesh_port::item;
            g(it, i0, std::min<Index_t>(length, i0 + lulesh_port::item));
        }
    };
    lulesh_port::runner()->loop(name, std::uint32_t(n), fn);
}

// f(i) for every i in [0, length): one OpenMP loop of the original
template <typename F>
inline void lulesh_for(char const* name, Index_t length, F&& f)
{
    lulesh_for_items(name, length, [&f](std::uint32_t, Index_t i0, Index_t i1) {
        for (Index_t i = i0; i < i1; ++i)
            f(i);
    });
}

// scratch for the per-item minima (slot 0 Courant, 1 hydro)
inline std::vector<Real_t>& lulesh_parts(int slot, Index_t length)
{
    static std::vector<Real_t> v[2];
    v[slot].resize(std::max<std::size_t>(1, lulesh_items_of(length)));
    return v[slot];
}
inline std::vector<Index_t>& lulesh_elems(int slot, Index_t length)
{
    static std::vector<Index_t> v[2];
    v[slot].resize(std::max<std::size_t>(1, lulesh_items_of(length)));
    return v[slot];
}
