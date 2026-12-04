//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The loops, steps and programs shared by the benchmark binaries
// (chalpx_bench with HPX, omp_bench with OpenMP), so that both run the same
// machine code on the same data.

#pragma once

#include "apps.hpp"
#include "kernels.hpp"
#include "suites/suites.hpp"

#include <chalpx/kinds.hpp>
#include <chalpx/model.hpp>
#include <chalpx/sites.hpp>
#include <chalpx/steps.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace work {

    using body_fn = std::function<void(std::uint32_t, std::uint32_t)>;

    // A loop = n items; body(b, e) does items [b, e). new_call() runs
    // before every call. All bodies are noinline so every strategy runs the
    // same machine code. Every item writes only its own outputs, so the
    // result does not depend on who runs which item (the check relies on it).
    struct loop_def
    {
        std::string name;
        chalpx::loop_kind kind =
            chalpx::loop_kind::unknown;    // hand-written kind
        std::uint32_t n = 0;
        std::uint32_t chunk = 1;
        std::string what;
        std::function<void()> init;
        std::function<void()> new_call = [] {};
        body_fn body;
        std::function<double()> checksum;
        chalpx::site_record const* site =
            nullptr;    // the plugin's record (nullptr: none)
        double bytes_written =
            0;    // per item, for --writers / --chunks (store, triad)
        chalpx::seed_guess seed;    // from the record (model.hpp)

        chalpx::loop_kind plugin_kind() const
        {
            return site ? site->kind_of() : chalpx::loop_kind::unknown;
        }
        bool uneven() const
        {
            return site && site->uneven();
        }
    };
    // The loops' data and item functions are in kernels.hpp / kernels.cpp
    // so the CHALPX plugin can read them.
    using namespace kern;

    inline double sum_of(std::vector<double> const& v)
    {
        double s = 0;
        for (double x : v)
            s += x;
        return s;
    }

    // the loops' data objects, for the step functions of kernels.cpp
    // (the same objects the loops' bodies use)
    struct kdata
    {
        std::shared_ptr<fma_data> fma, chain;
        std::shared_ptr<tile_data> l2;
        std::shared_ptr<stream_data> triad, store;
        std::shared_ptr<gather_data> gather;
        std::shared_ptr<jacobi_data> jacobi;
        std::shared_ptr<spmv_data> spmv;
        std::shared_ptr<stencil_data> stencil;
        std::shared_ptr<gemm_data> gemm;
        std::shared_ptr<nbody_data> nbody;
        std::shared_ptr<mandel_data> mandel;
    };

    // All loops; `size` scales the number of items of the kernel loops.
    inline std::vector<loop_def> make_loops(double size, kdata& D)
    {
        auto N = [&](std::uint32_t n) {
            return std::max<std::uint32_t>(20, std::uint32_t(n * size));
        };
        std::vector<loop_def> L;
        {
            auto d = std::make_shared<fma_data>();
            D.fma = d;
            d->iters = 6400;
            loop_def l{"fma", chalpx::loop_kind::compute, N(2048), 1,
                "16 FMA chains x 6400 per item"};
            l.init = [d, n = l.n] { d->x.assign(n, 1.0); };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                fma_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->x); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<fma_data>();
            D.chain = d;
            d->iters = 8192;
            loop_def l{"chain", chalpx::loop_kind::latency, N(2048), 1,
                "1 dependent FMA chain x 8192 per item"};
            l.init = [d, n = l.n] { d->x.assign(n, 1.0); };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                chain_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->x); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<tile_data>();
            D.l2 = d;
            d->tile = 128 * 1024 / sizeof(double);
            d->passes = 32;
            loop_def l{"l2", chalpx::loop_kind::cache, N(192), 1,
                "128 KiB tile x 32 sweeps per item"};
            l.init = [d, n = l.n] {
                d->x.assign(std::size_t(n) * d->tile, 1.5);
            };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                l2_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->x); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<stream_data>();
            D.triad = d;
            d->per = 2048;
            loop_def l{"triad", chalpx::loop_kind::stream, N(2048), 1,
                "a = b + s*c, 16 KiB of a per item"};
            l.init = [d, n = l.n] {
                std::size_t const len = std::size_t(n) * d->per;
                d->a.assign(len, 0.0);
                d->b.assign(len, 1.0);
                d->c.assign(len, 2.0);
            };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                triad_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->a); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<stream_data>();
            D.store = d;
            d->per = 2048;
            loop_def l{"store", chalpx::loop_kind::store, N(4096), 1,
                "a[i] = v + i*1e-9, 16 KiB per item"};
            l.init = [d, n = l.n] {
                d->a.assign(std::size_t(n) * d->per, 1.0);
                d->value = 1;
            };
            l.new_call = [d] {
                d->value = d->value >= 1000 ? 1 : d->value + 1;
            };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                store_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->a); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<gather_data>();
            D.gather = d;
            d->per = 256;
            loop_def l{"gather", chalpx::loop_kind::gather, N(1024), 1,
                "256 rows x 8 random reads (64 MiB table) per item"};
            l.init = [d, n = l.n] {
                std::size_t const tn = 64u << 20 >> 3;
                d->table.resize(tn);
                for (std::size_t i = 0; i != tn; ++i)
                    d->table[i] = double(i % 1000) * 1e-3;
                std::size_t const rows = std::size_t(n) * d->per;
                d->y.assign(rows, 0.0);
                d->idx.resize(rows * 8);
                std::mt19937 rng(11);
                std::uniform_int_distribution<std::uint32_t> u(
                    0, std::uint32_t(tn - 1));
                for (auto& x : d->idx)
                    x = u(rng);
            };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                gather_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->y); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<jacobi_data>();
            D.jacobi = d;
            d->per = 4096;
            loop_def l{"jacobi", chalpx::loop_kind::cache, N(256), 1,
                "5-point smoother, 32 KiB per item, 2 x 8 MiB"};
            l.init = [d, n = l.n] {
                d->len = std::size_t(n) * d->per;
                d->u.assign(d->len + 4, 0.0);
                d->v.assign(d->len + 4, 0.0);
                for (std::size_t i = 0; i != d->len; ++i)
                    d->u[i + 2] = double(i % 97);
                d->flip = false;
            };
            l.new_call = [d] { d->flip = !d->flip; };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                jacobi_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->u) + 2 * sum_of(d->v); };
            L.push_back(l);
        }
        // ---- real kernels
        {
            auto d = std::make_shared<spmv_data>();
            D.spmv = d;
            d->per = 256;
            loop_def l{"spmv", chalpx::loop_kind::gather, 2048, 1,
                "CSR y = A x, 256 rows per item, 512 Ki rows"};
            l.init = [d, n = l.n] {
                std::size_t const rows = std::size_t(n) * d->per;
                d->rowp.assign(rows + 1, 0);
                for (std::size_t r = 0; r != rows; ++r)
                {
                    std::uint32_t const h = std::uint32_t(r * 2654435761u) >> 7;
                    std::uint32_t len =
                        4 + h % 25 + ((r / 4096) % 8 == 3 ? 48 : 0);
                    d->rowp[r + 1] = d->rowp[r] + len;
                }
                std::size_t const nnz = d->rowp[rows];
                d->col.resize(nnz);
                d->val.resize(nnz);
                std::mt19937 rng(7);
                std::uniform_int_distribution<std::uint32_t> any(
                    0, std::uint32_t(rows - 1));
                std::uniform_int_distribution<int> near(-2048, 2048);
                for (std::size_t r = 0; r != rows; ++r)
                    for (std::uint32_t j = d->rowp[r]; j != d->rowp[r + 1]; ++j)
                    {
                        long long c = (j % 4 == 3) ? (long long) any(rng) :
                                                     (long long) r + near(rng);
                        c = std::clamp<long long>(c, 0, (long long) rows - 1);
                        d->col[j] = std::uint32_t(c);
                        d->val[j] = 1.0 / double(1 + (j % 13));
                    }
                d->x.resize(rows);
                for (std::size_t i = 0; i != rows; ++i)
                    d->x[i] = double(i % 31) * 0.01;
                d->y.assign(rows, 0.0);
            };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                spmv_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->y); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<stencil_data>();
            D.stencil = d;
            d->N = 2048;
            loop_def l{"stencil", chalpx::loop_kind::stream, 2048, 1,
                "2-D 5-point Jacobi 2048^2, a row per item"};
            l.init = [d] {
                std::size_t const W = d->N + 2;
                d->u.assign(W * W, 0.0);
                d->v.assign(W * W, 0.0);
                for (std::size_t i = 0; i != W * W; ++i)
                    d->u[i] = d->v[i] = double(i % 101) * 0.01;
                d->flip = false;
            };
            l.new_call = [d] { d->flip = !d->flip; };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                stencil_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->u) + 2 * sum_of(d->v); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<gemm_data>();
            D.gemm = d;
            d->N = 768;
            loop_def l{"gemm", chalpx::loop_kind::compute, 192, 1,
                "C = A B, 768^2, 4 rows of C per item"};
            l.init = [d] {
                std::size_t const N = d->N;
                d->A.resize(N * N);
                d->B.resize(N * N);
                d->C.assign(N * N, 0.0);
                for (std::size_t i = 0; i != N * N; ++i)
                {
                    d->A[i] = double(i % 17) * 0.1 - 0.8;
                    d->B[i] = double(i % 23) * 0.05 - 0.5;
                }
            };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                gemm_items(*d, b, e);
            };
            l.checksum = [d] { return sum_of(d->C); };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<nbody_data>();
            D.nbody = d;
            d->per = 16;
            loop_def l{"nbody", chalpx::loop_kind::compute, 256, 1,
                "all-pairs forces, 4096 bodies, 16 per item"};
            l.init = [d, n = l.n] {
                std::size_t const B = std::size_t(n) * d->per;
                std::mt19937 rng(3);
                std::uniform_real_distribution<double> u(-1.0, 1.0);
                for (auto* v : {&d->x, &d->y, &d->z})
                {
                    v->resize(B);
                    for (auto& x : *v)
                        x = u(rng);
                }
                d->m.assign(B, 1.0 / double(B));
                d->ax.assign(B, 0.0);
                d->ay.assign(B, 0.0);
                d->az.assign(B, 0.0);
            };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                nbody_items(*d, b, e);
            };
            l.checksum = [d] {
                return sum_of(d->ax) + 2 * sum_of(d->ay) + 3 * sum_of(d->az);
            };
            L.push_back(l);
        }
        {
            auto d = std::make_shared<mandel_data>();
            D.mandel = d;
            d->W = 1024;
            d->H = 1024;
            d->rows = 4;
            d->max_it = 256;
            loop_def l{"mandel", chalpx::loop_kind::latency, 256, 1,
                "Mandelbrot 1024^2, 4 rows per item, max 256 it"};
            l.init = [d] { d->it.assign(d->W * d->H, 0); };
            l.body = [d](std::uint32_t b, std::uint32_t e) {
                mandel_items(*d, b, e);
            };
            l.checksum = [d] {
                double s = 0;
                for (auto x : d->it)
                    s += x;
                return s;
            };
            L.push_back(l);
        }
        for (auto& l : L)
        {
            l.site = chalpx::find_site(l.name.c_str());
            if (l.site)
                l.seed = chalpx::model_seed(*l.site);
            if (l.name == "store" || l.name == "triad")
                l.bytes_written = 2048 * sizeof(double);
        }
        return L;
    }

    inline loop_def* find_loop(
        std::vector<loop_def>& loops, std::string const& n)
    {
        for (auto& l : loops)
            if (l.name == n)
                return &l;
        return nullptr;
    }

    // ----------------------------------------------------------- the steps
    struct step_def
    {
        std::string name;
        std::vector<std::string>
            loops;    // the loops it runs (for init / checksum)
        std::function<void(chalpx::step_runner&)> run;
    };

    inline std::vector<step_def> make_steps(kdata& D, std::vector<loop_def>& L)
    {
        auto n = [&L](char const* name) {
            for (auto const& l : L)
                if (l.name == name)
                    return l.n;
            return std::uint32_t(0);
        };
        std::vector<step_def> S;
        S.push_back({"fma+store", {"fma", "store"},
            [&D, a = n("fma"), b = n("store")](chalpx::step_runner& R) {
                step_fma_store(R, *D.fma, *D.store, a, b);
            }});
        S.push_back({"nbody+stencil", {"nbody", "stencil"},
            [&D, a = n("nbody"), b = n("stencil")](chalpx::step_runner& R) {
                step_nbody_stencil(R, *D.nbody, *D.stencil, a, b);
            }});
        S.push_back({"chain+gather", {"chain", "gather"},
            [&D, a = n("chain"), b = n("gather")](chalpx::step_runner& R) {
                step_chain_gather(R, *D.chain, *D.gather, a, b);
            }});
        S.push_back({"mandel+triad", {"mandel", "triad"},
            [&D, a = n("mandel"), b = n("triad")](chalpx::step_runner& R) {
                step_mandel_triad(R, *D.mandel, *D.triad, a, b);
            }});
        S.push_back({"spmv+l2", {"spmv", "l2"},
            [&D, a = n("spmv"), b = n("l2")](chalpx::step_runner& R) {
                step_spmv_l2(R, *D.spmv, *D.l2, a, b);
            }});
        S.push_back({"triad+store", {"triad", "store"},
            [&D, a = n("triad"), b = n("store")](chalpx::step_runner& R) {
                step_triad_store(R, *D.triad, *D.store, a, b);
            }});
        S.push_back({"stencil+stencil", {"stencil"},
            [&D, a = n("stencil")](chalpx::step_runner& R) {
                step_stencil_twice(R, *D.stencil, a);
            }});
        return S;
    }

    inline void init_step(std::vector<loop_def>& loops, step_def const& S)
    {
        for (auto const& n : S.loops)
            if (loop_def* L = find_loop(loops, n))
                L->init();
    }
    inline double checksum_step(std::vector<loop_def>& loops, step_def const& S)
    {
        double s = 0, w = 1;
        for (auto const& n : S.loops)
            if (loop_def* L = find_loop(loops, n))
            {
                s += w * L->checksum();
                w += 1;
            }
        return s;
    }

    // ----------------------------------------------------------- the programs
    struct program_def
    {
        std::string name, what;
        std::function<void()> init;
        std::function<void(chalpx::step_runner&)> step;
        std::function<double()> checksum;
        // suites: steps of one official run from init() and
        // its check (NAS: the reference values), and the step functions
        int niter = 0;
        std::function<std::string(bool& ok)> verify;
        std::vector<std::string> steps;
    };

    struct app_data
    {
        apps::cg_state cg;
        apps::mp_state mp;
        apps::pb_state pb;
    };

    inline std::vector<program_def> make_programs(app_data& A, double size)
    {
        std::vector<program_def> P;
        P.push_back(
            {"cg", "conjugate gradient, 3-D 7-point Laplacian (HPCG pattern)",
                [&A, size] { apps::cg_init(A.cg, size); },
                [&A](chalpx::step_runner& R) { apps::cg_step(R, A.cg); },
                [&A] { return apps::cg_checksum(A.cg); }});
        P.push_back({"mp",
            "multiphysics: diffusion, chemistry, particles, pressure, coupling, energy",
            [&A, size] { apps::mp_init(A.mp, size); },
            [&A](chalpx::step_runner& R) { apps::mp_step(R, A.mp); },
            [&A] { return apps::mp_checksum(A.mp); }});
        P.push_back({"pb", "PolyBench 2mm (compute) next to bicg (memory)",
            [&A, size] { apps::pb_init(A.pb, size); },
            [&A](chalpx::step_runner& R) { apps::pb_step(R, A.pb); },
            [&A] { return apps::pb_checksum(A.pb); }});
        return P;
    }

    // the known suites as programs. list = "npb", "poly" or
    // "npb,poly"; cls = NPB class (S W A B C); psize = PolyBench dataset
    // (MINI SMALL MEDIUM LARGE EXTRALARGE). only = program names to make
    // (empty = all of the suite; the others are not even set up).
    inline void add_suites(std::vector<program_def>& P, std::string const& list,
        char cls, std::string const& psize)
    {
        auto add = [&](std::vector<suites::suite_program> v) {
            for (auto& s : v)
            {
                program_def d{s.name, s.what, s.init, s.step, s.checksum};
                d.niter = s.niter;
                d.verify = s.verify;
                d.steps = s.steps;
                P.push_back(std::move(d));
            }
        };
        if (list.find("npb") != std::string::npos)
            add(suites::make_npb(cls));
        if (list.find("poly") != std::string::npos)
            add(suites::make_poly(psize));
        if (list.find("lulesh") != std::string::npos)
            add(suites::make_lulesh());
    }

}    // namespace work
