//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Loop kinds: the resource that limits a loop. Shared by the runtime
// (split.hpp), the loop records (sites.hpp) and, by numeric value, the
// compiler plugin (plugin/LoopAnalyzer.h, chalpx::Kind uses the same values).
//   compute   many FP operations per byte loaded, no dependence between items
//   latency   most FP operations lie on a loop-carried dependence chain
//   cache     an inner loop sweeps the same block repeatedly (reuse per item)
//   stream    affine loads and stores, few FP operations per byte
//   store     stores, no loads
//   gather    loads through an index array (a[idx[i]])

#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace chalpx {

    enum class loop_kind : std::uint8_t
    {
        unknown = 0,
        compute = 1,
        latency = 2,
        cache = 3,
        stream = 4,
        store = 5,
        gather = 6
    };

    inline char const* name(loop_kind k)
    {
        switch (k)
        {
        case loop_kind::compute:
            return "compute";
        case loop_kind::latency:
            return "latency";
        case loop_kind::cache:
            return "cache";
        case loop_kind::stream:
            return "stream";
        case loop_kind::store:
            return "store";
        case loop_kind::gather:
            return "gather";
        default:
            return "unknown";
        }
    }

    // Core-bound loops do not contend for bandwidth between classes.
    // The balanced share is therefore the best one.
    inline bool core_bound(loop_kind k)
    {
        return k == loop_kind::compute || k == loop_kind::latency;
    }

    // per-class code versions. The runner sets this_class
    // (0 big, 1 LITTLE, -1 unknown) on the worker before it runs a loop
    // body; a loop that has a version per class picks one by it when
    // class_versions is on.
    inline thread_local int this_class = -1;
    inline bool class_versions = false;
    // code versions chosen ONLINE. A loop with versions
    // registers how many it has (versions_of); the runner sets this_version
    // on the worker from the plan (one version per class) before it runs
    // the body, and back to 0 after.
    inline thread_local int this_version = 0;
    inline std::map<std::string, int>& version_table()
    {
        static std::map<std::string, int> t;
        return t;
    }
    inline int versions_of(char const* loop)
    {
        auto const& versions = version_table();
        auto position = versions.find(loop ? loop : "");
        return position == versions.end() ? 1 : position->second;
    }
    struct register_versions
    {
        register_versions(char const* loop, int n)
        {
            version_table()[loop] = n;
        }
    };

}    // namespace chalpx
