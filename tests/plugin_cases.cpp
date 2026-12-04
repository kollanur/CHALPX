//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Small loops that test the CHALPX plugin's analyzer on
// patterns the twelve benchmark loops do not have. Never run; only
// analyzed. sites_check checks the plugin's verdict on each against the
// table in programs/sites_check.cpp.

#include <chalpx/sites.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

double ext_cost(double);    // defined elsewhere: the plugin cannot see it

struct case_data
{
    std::vector<double> a, b, x, y;
    std::vector<std::uint32_t> idx;
    double eps = 1e-6;
};

// row i does i multiply-adds: a triangle (uneven by the item number), and
// the sum is one dependence chain (no -ffast-math: no reordering)
[[gnu::noinline]] CHALPX_LOOP("t-triangle") void t_triangle(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
    {
        double s = 0;
        for (std::uint32_t j = 0; j < i; ++j)
            s += d.a[j] * d.b[j];
        d.y[i] = s;
    }
}

// scatter-add: the store AND the load go through an index
[[gnu::noinline]] CHALPX_LOOP("t-scatter") void t_scatter(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        d.y[d.idx[i]] += d.x[i];
}

// halve until small: a data-dependent while loop on one value
[[gnu::noinline]] CHALPX_LOOP("t-while") void t_while(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
    {
        double v = d.x[i];
        while (v > d.eps)
            v = v * 0.5 + 1e-9;
        d.y[i] = v;
    }
}

// plain copy
[[gnu::noinline]] CHALPX_LOOP("t-copy") void t_copy(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        d.y[i] = d.x[i];
}

// fill
[[gnu::noinline]] CHALPX_LOOP("t-fill") void t_fill(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        d.y[i] = 1.5;
}

// 8 sweeps over a block of 512 (reuse inside the item)
[[gnu::noinline]] CHALPX_LOOP("t-blocked") void t_blocked(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t t = b; t != e; ++t)
    {
        double* p = d.y.data() + std::size_t(t) * 512;
        for (int rep = 0; rep != 8; ++rep)
            for (int j = 0; j != 512; ++j)
                p[j] = p[j] * 0.5 + 1.0;
    }
}

// transcendental math per element
[[gnu::noinline]] CHALPX_LOOP("t-math") void t_math(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        d.y[i] = std::exp(d.x[i]) * std::sin(d.x[i]);
}

// a call the plugin cannot see into
[[gnu::noinline]] CHALPX_LOOP("t-opaque") void t_opaque(case_data& d, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        d.y[i] = ext_cost(d.x[i]);
}
