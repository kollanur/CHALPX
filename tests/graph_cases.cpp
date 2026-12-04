//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Small steps that test the CHALPX plugin's graph records
//. Never run; only analyzed. sites_check checks every record against
// the table in programs/sites_check.cpp.

#include <chalpx/sites.hpp>
#include <chalpx/steps.hpp>

#include <cstdint>
#include <utility>
#include <vector>

using chalpx::step_runner;

struct va    // owns its memory
{
    std::vector<double> x;
};
struct vb
{
    std::vector<double> y;
    double w[4] = {1, 2, 3, 4};
};
struct pair_ab    // holds a va: a va& could be its member
{
    va a;
    vb b;
};
struct derived_a : va
{
    int k = 0;
};
struct view    // does not own what it points to
{
    double* p = nullptr;
};

static double g_count = 0;    // a global an item function touches
double ext_fn(double);        // defined elsewhere: the plugin cannot see it
inline double helper(double v)
{
    return v * 0.5;
}
inline double sum(va const& a)
{
    double s = 0;
    for (double v : a.x)
        s += v;
    return s;
}

// ---- item functions: `const&` = reads, `&` = writes
[[gnu::noinline]] CHALPX_LOOP("g-fill") void g_fill(va& out, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        out.x[i] = helper(double(i));
}
[[gnu::noinline]] CHALPX_LOOP("g-copy") void g_copy(va const& in, va& out, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        out.x[i] = in.x[i];
}
[[gnu::noinline]] CHALPX_LOOP("g-scale") void g_scale(vb& io, double const& s, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        io.y[i] *= s * io.w[i % 4];
}
[[gnu::noinline]] CHALPX_LOOP("g-mix") void g_mix(va const& in, vb& out, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        out.y[i] = in.x[i] + 1;
}
[[gnu::noinline]] CHALPX_LOOP("g-global") void g_global(va& out, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
    {
        out.x[i] += 1;
        g_count += 1;
    }
}
[[gnu::noinline]] CHALPX_LOOP("g-extern") void g_extern(va& out, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        out.x[i] = ext_fn(out.x[i]);
}
[[gnu::noinline]] CHALPX_LOOP("g-view") void g_view(view& v, std::uint32_t b, std::uint32_t e)
{
    for (std::uint32_t i = b; i != e; ++i)
        v.p[i] = 0;
}

// 1. two loops on different objects of different types: independent
CHALPX_STEP("g-indep") void s_indep(step_runner& R, va& a, vb& c, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    R.loop("g-scale", n, g_scale, c, c.w[0]);
    R.end();
}
// 2. two loops that only READ the same object: independent (the outputs are
//    locals; with a va& output the plugin would say "may alias": it could be in)
CHALPX_STEP("g-readers") void s_readers(step_runner& R, va& in, std::uint32_t n)
{
    va o1;
    vb o2;
    R.loop("g-copy", n, g_copy, in, o1);
    R.loop("g-mix", n, g_mix, in, o2);
    R.end();
}
// 3. the second reads what the first writes: RAW (a and b are locals: no alias)
CHALPX_STEP("g-raw") void s_raw(step_runner& R, std::uint32_t n)
{
    va a, b;
    R.loop("g-fill", n, g_fill, a);
    R.loop("g-copy", n, g_copy, a, b);
    R.end();
}
// 4. the second writes what the first reads: WAR
CHALPX_STEP("g-war") void s_war(step_runner& R, std::uint32_t n)
{
    va a, b;
    R.loop("g-copy", n, g_copy, a, b);
    R.loop("g-fill", n, g_fill, a);
    R.end();
}
// 5. both write the same object: WAW
CHALPX_STEP("g-waw") void s_waw(step_runner& R, va& a, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    R.loop("g-fill", n, g_fill, a);
    R.end();
}
// 6. two references of one type: may alias
CHALPX_STEP("g-alias") void s_alias(step_runner& R, va& a, va& b, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    R.loop("g-fill", n, g_fill, b);
    R.end();
}
// 7. a base and a derived type: may alias
CHALPX_STEP("g-derived") void s_derived(step_runner& R, va& a, derived_a& d, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    R.loop("g-fill", n, g_fill, d);
    R.end();
}
// 8. a va& and an object that CONTAINS a va: may alias
CHALPX_STEP("g-contain") void s_contain(step_runner& R, va& a, pair_ab& p, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    R.loop("g-mix", n, g_mix, p.a, p.b);
    R.end();
}
// 9. two different members of one object: independent
CHALPX_STEP("g-fields") void s_fields(step_runner& R, pair_ab& p, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, p.a);
    R.loop("g-scale", n, g_scale, p.b, p.b.w[1]);
    R.end();
}
// 10. the same member in both loops: the second reads what the first wrote (RAW)
CHALPX_STEP("g-prefix") void s_prefix(step_runner& R, pair_ab& p, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, p.a);
    R.loop("g-mix", n, g_mix, p.a, p.b);
    R.end();
}
// 11. a statement that reads what loop 0 wrote: flush loop 0; loop 1 independent
CHALPX_STEP("g-stmt") void s_stmt(step_runner& R, va& a, vb& c, double& out, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    out = sum(a);
    R.loop("g-scale", n, g_scale, c, c.w[2]);
    R.end();
}
// 12. a statement on unrelated data: nothing to flush
CHALPX_STEP("g-stmt-other") void s_stmt_other(step_runner& R, va& a, vb& c, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    c.w[3] = 2.0;
    R.loop("g-copy", n, g_copy, a, a);
    R.end();
}
// 13. a scalar written by a statement while a loop reads it: flush
CHALPX_STEP("g-scalar") void s_scalar(step_runner& R, vb& c, std::uint32_t n)
{
    double s = 2.0;
    R.loop("g-scale", n, g_scale, c, s);
    s = 3.0;
    R.loop("g-scale", n, g_scale, c, s);
    R.end();
}
// 14. a swap needs both loops done (non-const reference arguments write);
//     loop 1 reads a, which loop 0's b could be: may alias
CHALPX_STEP("g-swap") void s_swap(step_runner& R, va& a, va& b, vb& c, std::uint32_t n)
{
    R.loop("g-copy", n, g_copy, a, b);
    R.loop("g-mix", n, g_mix, a, c);
    std::swap(a.x, b.x);
    R.end();
}
// 15. a global inside an item function: shared state
CHALPX_STEP("g-global") void s_global(step_runner& R, va& a, vb& c, std::uint32_t n)
{
    R.loop("g-scale", n, g_scale, c, c.w[0]);
    R.loop("g-global", n, g_global, a);
    R.end();
}
// 16. a call the plugin cannot see: shared state
CHALPX_STEP("g-extern") void s_extern(step_runner& R, va& a, vb& c, std::uint32_t n)
{
    R.loop("g-scale", n, g_scale, c, c.w[0]);
    R.loop("g-extern", n, g_extern, a);
    R.end();
}
// 17. a data type with a raw pointer: shared state
CHALPX_STEP("g-view") void s_view(step_runner& R, view& v, vb& c, std::uint32_t n)
{
    R.loop("g-scale", n, g_scale, c, c.w[0]);
    R.loop("g-view", n, g_view, v);
    R.end();
}
// 18. a loop call inside an if: the step is opaque
CHALPX_STEP("g-ctrl") void s_ctrl(step_runner& R, va& a, vb& c, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    if (n > 4)
        R.loop("g-scale", n, g_scale, c, c.w[0]);
    R.end();
}
// 19. no R.end(): opaque
CHALPX_STEP("g-noend") void s_noend(step_runner& R, va& a, vb& c, std::uint32_t n)
{
    R.loop("g-fill", n, g_fill, a);
    R.loop("g-scale", n, g_scale, c, c.w[0]);
}
// 20. three loops: 1 waits for 0 (RAW), 2 waits for nothing
CHALPX_STEP("g-three") void s_three(step_runner& R, va& a, vb& c, std::uint32_t n)
{
    va t;
    R.loop("g-fill", n, g_fill, t);
    R.loop("g-copy", n, g_copy, t, a);
    R.loop("g-scale", n, g_scale, c, c.w[0]);
    R.end();
}
// 21. the size of loop 1 is read from what loop 0 writes: flush loop 0
CHALPX_STEP("g-size") void s_size(step_runner& R, pair_ab& p, vb& c)
{
    R.loop("g-fill", std::uint32_t(p.a.x.size()), g_fill, p.a);
    R.loop("g-scale", std::uint32_t(p.a.x.size()), g_scale, c, c.w[0]);
    R.end();
}
