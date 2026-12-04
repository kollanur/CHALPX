//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Known benchmark suites as CHALPX programs.
//   NAS Parallel Benchmarks (NPB 3.4 / NPB-CPP 4.1): CG, EP, IS, MG, FT
//   PolyBench/C 4.2: ten kernels (poly.cpp)
// Each benchmark is ported from the C++ OpenMP version of NPB-CPP
// (https://github.com/GMAP/NPB-CPP, MIT licence, see suites/LICENSE-NPB-CPP)
// or from PolyBench/C 4.2.1 (OSU licence, see suites/LICENSE-PolyBench):
// every `#pragma omp for` loop became one CHALPX_LOOP item function, run
// through the step_runner of a CHALPX_STEP, like the other programs.
// The arithmetic of every loop is the original's, statement for statement.
// Two rules make the results checkable bit for bit:
//   * a reduction (OpenMP `reduction(+:x)`) becomes a partial result PER
//     ITEM, added up in item order by a statement after the loop, so the sum
//     does not depend on which core ran which item;
//   * an item is a fixed block (rows, planes, batches), never "what one
//     thread got".
// The NPB benchmarks also check themselves the NPB way (verify()): after
// exactly NITER steps from init(), the official reference values of the
// class (zeta for CG, sx/sy for EP, the ranks for IS, the residual norm for
// MG, the checksums for FT).
// One step = one NPB iteration (CG: one outer iteration of 25 CG steps and
// the residual; EP: 1/16 of all batches; IS: one rank(); MG: one V-cycle and
// the residual; FT: one evolve, inverse FFT and checksum), so "ms per step"
// times NITER is directly comparable with NPB's "Time in seconds".

#pragma once

#include <chalpx/sites.hpp>
#include <chalpx/steps.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace suites {

    using chalpx::step_runner;

    // A program of a suite (the same shape as workloads.hpp's program_def,
    // plus the official check).
    struct suite_program
    {
        std::string name, what;
        std::function<void()> init;
        std::function<void(step_runner&)> step;
        std::function<double()> checksum;
        int niter = 0;                                  // steps of one official run (0: none)
        std::function<std::string(bool& ok)> verify;    // after niter steps from init()
        std::vector<std::string> steps;                 // its CHALPX_STEP functions (for printing their graphs)
    };

    // NPB class (S, W, A, B, C) of the NAS programs; PolyBench size
    // (MINI, SMALL, MEDIUM, LARGE, EXTRALARGE) of the PolyBench ones.
    std::vector<suite_program> make_npb(char cls);
    std::vector<suite_program> make_poly(std::string const& size);
    // LULESH 2.0 (lulesh.cpp): lulesh, lulesh-c4; size from LULESH_S (default 48)
    std::vector<suite_program> make_lulesh();

    // NPB's random number generator (c_randdp.cpp)
    double randlc(double* x, double a);
    void vranlc(int n, double* x_seed, double a, double* y);

}    // namespace suites
