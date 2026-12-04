//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// LULESH 2.0 (LLNL-CODE-461231, BSD licence: suites/lulesh/LICENSE-LULESH) as
// a CHALPX program: the Sedov blast problem on an s^3 hex mesh, 11 material
// regions of uneven cost. One step = one LULESH cycle (TimeIncrement +
// LagrangeLeapFrog): 39 different parallel loops, some over all elements or
// nodes, many over one region's elements (a region's EOS loops run 1, 2 or
// 20 times per cycle with the default cost 1). The loop bodies are the
// original's (suites/lulesh/lulesh-body.inc, made by tools/port_lulesh.py
// from lulesh.cc); the threaded code paths (forces gathered per node through
// the corner lists) are always taken, so every runtime computes the same
// numbers as the original built with OpenMP.
// Programs:
//   lulesh       s = LULESH_S (default 48), 11 regions, cost 1, balance 1
//   lulesh-c4    the same with cost 4 (the expensive regions 4x more EOS work)
// After LULESH_WRAP cycles (default 400) the state is put back to the first
// cycle, so a long timed run never reaches the end of the problem.
// Check: after niter = 100 cycles, the energy field's symmetry (LULESH's own
// test: max |e(j,k) - e(k,j)| on plane 0, relative < 1e-8) and the origin
// energy as the checksum (compare it with ./lulesh2.0 -s <s> -i 100 built
// with OpenMP).

#define USE_MPI 0
#include "lulesh/lulesh_port.h"

#include "suites.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <sys/time.h>

#include <map>
#include <mutex>
#include <unordered_map>

// Temporaries pool (see lulesh.h): LULESH allocates and frees the same sizes
// every cycle; keep the blocks, so the allocator's state (mmap threshold,
// heap trimming, first-touch page faults) never enters the timings. Every
// runtime uses it, the numbers are unchanged.
namespace {
    struct lulesh_pool_t
    {
        std::mutex m;
        std::multimap<size_t, void*> free_;
        std::unordered_map<void*, size_t> size_;
    };
    lulesh_pool_t& lulesh_pool()
    {
        static lulesh_pool_t* p = new lulesh_pool_t;    // never destroyed
        return *p;
    }
}
void* lulesh_pool_get(size_t bytes)
{
    auto& P = lulesh_pool();
    std::lock_guard<std::mutex> g(P.m);
    auto it = P.free_.find(bytes);
    if (it != P.free_.end())
    {
        void* q = it->second;
        P.free_.erase(it);
        return q;
    }
    void* q = std::malloc(bytes ? bytes : 1);
    P.size_[q] = bytes;
    return q;
}
void lulesh_pool_put(void* q)
{
    auto& P = lulesh_pool();
    std::lock_guard<std::mutex> g(P.m);
    auto it = P.size_.find(q);
    if (it == P.size_.end())
    {
        std::free(q);
        return;
    }
    P.free_.emplace(it->second, q);
}

#include "lulesh/lulesh-body.inc"

namespace suites {

    namespace {
        struct lulesh_snapshot
        {
            std::vector<Real_t> node[12], elem[10];
            Real_t time = 0, deltatime = 0, dtcourant = 0, dthydro = 0;
            Int_t cycle = 0;
        };
        Real_t& node_field(Domain& d, int f, Index_t i)
        {
            switch (f)
            {
            case 0: return d.x(i); case 1: return d.y(i); case 2: return d.z(i);
            case 3: return d.xd(i); case 4: return d.yd(i); case 5: return d.zd(i);
            case 6: return d.xdd(i); case 7: return d.ydd(i); case 8: return d.zdd(i);
            case 9: return d.fx(i); case 10: return d.fy(i); default: return d.fz(i);
            }
        }
        Real_t& elem_field(Domain& d, int f, Index_t i)
        {
            switch (f)
            {
            case 0: return d.e(i); case 1: return d.p(i); case 2: return d.q(i);
            case 3: return d.ql(i); case 4: return d.qq(i); case 5: return d.v(i);
            case 6: return d.delv(i); case 7: return d.vdov(i); case 8: return d.arealg(i);
            default: return d.ss(i);
            }
        }
        void save(Domain& d, lulesh_snapshot& s)
        {
            for (int f = 0; f != 12; ++f)
            {
                s.node[f].resize(std::size_t(d.numNode()));
                for (Index_t i = 0; i < d.numNode(); ++i)
                    s.node[f][std::size_t(i)] = node_field(d, f, i);
            }
            for (int f = 0; f != 10; ++f)
            {
                s.elem[f].resize(std::size_t(d.numElem()));
                for (Index_t i = 0; i < d.numElem(); ++i)
                    s.elem[f][std::size_t(i)] = elem_field(d, f, i);
            }
            s.time = d.time();
            s.deltatime = d.deltatime();
            s.dtcourant = d.dtcourant();
            s.dthydro = d.dthydro();
            s.cycle = d.cycle();
        }
        void restore(Domain& d, lulesh_snapshot const& s)
        {
            for (int f = 0; f != 12; ++f)
                for (Index_t i = 0; i < d.numNode(); ++i)
                    node_field(d, f, i) = s.node[f][std::size_t(i)];
            for (int f = 0; f != 10; ++f)
                for (Index_t i = 0; i < d.numElem(); ++i)
                    elem_field(d, f, i) = s.elem[f][std::size_t(i)];
            d.time() = s.time;
            d.deltatime() = s.deltatime;
            d.dtcourant() = s.dtcourant;
            d.dthydro() = s.dthydro;
            d.cycle() = s.cycle;
        }

        int env_int(char const* name, int dflt)
        {
            char const* v = std::getenv(name);
            return v && *v ? std::atoi(v) : dflt;
        }

        struct lulesh_state
        {
            std::unique_ptr<Domain> dom;
            lulesh_snapshot first;
            int s = 48, regions = 11, cost = 1, balance = 1, wrap = 400;
            long wraps = 0;
        };
    }

    static suite_program make_one(std::string const& name, int cost)
    {
        auto st = std::make_shared<lulesh_state>();
        st->s = env_int("LULESH_S", 48);
        st->regions = env_int("LULESH_R", 11);
        st->balance = env_int("LULESH_B", 1);
        st->wrap = std::max(110, env_int("LULESH_WRAP", 400));
        st->cost = cost;
        suite_program P;
        P.name = name;
        P.what = "LULESH 2.0 Sedov blast, " + std::to_string(st->s) + "^3 elements, " +
            std::to_string(st->regions) + " regions, cost " + std::to_string(cost) +
            ": one cycle per step (39 parallel loops, region loops repeated by cost)";
        P.init = [st] {
            if (!st->dom)
            {
                Int_t col, row, plane, side;
                InitMeshDecomp(1, 0, &col, &row, &plane, &side);
                st->dom = std::make_unique<Domain>(1, col, row, plane, st->s, side, st->regions, st->balance, st->cost);
                save(*st->dom, st->first);
            }
            else
                restore(*st->dom, st->first);
        };
        P.step = [st](step_runner& R) {
            Domain& d = *st->dom;
            if (d.cycle() >= st->wrap || d.time() >= d.stoptime())
            {
                restore(d, st->first);
                ++st->wraps;
            }
            lulesh_port::runner() = &R;
            R.begin_step("lulesh-cycle");
            TimeIncrement(d);
            LagrangeLeapFrog(d);
            R.end();
            lulesh_port::runner() = nullptr;
        };
        P.checksum = [st] { return double(st->dom->e(0)); };
        P.niter = 100;
        P.verify = [st](bool& ok) {
            Domain& d = *st->dom;
            Index_t const nx = st->s;
            Real_t mx = 0, mxrel = 0;
            for (Index_t j = 0; j < nx; ++j)
                for (Index_t k = j + 1; k < nx; ++k)
                {
                    Real_t const a = FABS(d.e(j * nx + k) - d.e(k * nx + j));
                    mx = std::max(mx, a);
                    if (d.e(k * nx + j) != 0)
                        mxrel = std::max(mxrel, a / FABS(d.e(k * nx + j)));
                }
            ok = mxrel < 1e-8 && std::isfinite(double(d.e(0)));
            char buf[240];
            std::snprintf(buf, sizeof buf,
                "cycle %d, origin energy %.6e, symmetry max abs diff %.3e, max rel diff %.3e", int(d.cycle()),
                double(d.e(0)), double(mx), double(mxrel));
            return std::string(buf);
        };
        P.steps = {"lulesh-cycle"};
        return P;
    }

    std::vector<suite_program> make_lulesh()
    {
        return {make_one("lulesh", 1), make_one("lulesh-c4", 4)};
    }

}    // namespace suites
