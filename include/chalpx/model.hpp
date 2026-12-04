//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// A first estimate of a loop's LITTLE share, computed from the operation
// and byte counts in its compiler record (sites.hpp). The estimate seeds the
// search; the learner in split.hpp still measures and may replace it.
//
//   Core-bound kinds (compute, latency): the per-core speed ratio
//     LITTLE / big is interpolated between 0.36 (independent FP work) and
//     0.72 (a single dependent chain, i.e. the clock ratio 2.8 / 3.9 GHz),
//     using the record's chain fraction.
//   One-pass memory kinds (stream, store): each class moves its bytes at its
//     own read and write bandwidth while both classes stream:
//       read  84 GB/s per class
//       write 63 GB/s big, 144 GB/s LITTLE
//     time per iteration of class c = load bytes / read_c + store bytes / write_c
//   cache and gather: no model; no seed is produced.
//
// The constants describe an NVIDIA GB10 (10 Cortex-X925 + 10 Cortex-A725).
// With n_big and n_little cores the LITTLE share is
//   f = n_l * s_l / (n_b * s_b + n_l * s_l),   s = per-core speed.

#pragma once

#include <chalpx/kinds.hpp>
#include <chalpx/sites.hpp>

#include <algorithm>

namespace chalpx {

    struct machine_model
    {
        double ilp_ratio = 0.36;      // LITTLE / big, fma
        double chain_ratio = 0.72;    // LITTLE / big, chain
        double read_gbs[2] = {
            84, 84};    // per class while both stream [big, LITTLE]
        double write_gbs[2] = {63, 144};    // per class [big, LITTLE]
    };

    struct seed_guess
    {
        double share = -1;    // LITTLE share; < 0: no guess
        double little_per_big =
            0;    // the per-core (or per-class) speed ratio behind it
        bool one_pass = false;    // stream / store without reuse
        char const* why = "";
    };

    inline seed_guess model_seed(site_record const& record, int n_big = 10,
        int n_little = 10, machine_model const& model = {})
    {
        seed_guess guess;
        double const big_count = std::max(1, n_big),
                     little_count = std::max(1, n_little);
        switch (record.kind_of())
        {
        case loop_kind::compute:
        case loop_kind::latency:
        {
            double const chain_fraction =
                std::clamp(double(record.chain_fraction), 0.0, 1.0);
            double const speed_ratio = model.ilp_ratio +
                (model.chain_ratio - model.ilp_ratio) * chain_fraction;
            guess.little_per_big = speed_ratio;
            guess.share = little_count * speed_ratio /
                (big_count + little_count * speed_ratio);
            guess.why = "core-bound: per-core speed from the chain fraction";
            break;
        }
        case loop_kind::stream:
        case loop_kind::store:
        {
            // Bandwidth is measured per class, so core counts do not enter.
            double const load_bytes = std::max(
                0.0, double(record.load_bytes) - double(record.indirect_bytes));
            double const store_bytes =
                std::max(0.0, double(record.store_bytes));
            double class_time[2];
            for (int class_index = 0; class_index != 2; ++class_index)
                class_time[class_index] =
                    load_bytes / model.read_gbs[class_index] +
                    store_bytes / model.write_gbs[class_index];
            if (class_time[0] <= 0 || class_time[1] <= 0)
                break;
            double const big_speed = 1 / class_time[0],
                         little_speed = 1 / class_time[1];
            guess.little_per_big = little_speed / big_speed;
            guess.share = little_speed / (big_speed + little_speed);
            guess.one_pass = !(record.flags & has_reuse);
            guess.why = "memory: each class's read and write bandwidth";
            break;
        }
        default:
            guess.why = "no model for this kind: the coarse scan decides";
            break;
        }
        return guess;
    }

}    // namespace chalpx
