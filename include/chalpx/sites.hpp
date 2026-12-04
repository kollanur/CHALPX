//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Loop records that the CHALPX compiler plugin places in the binary.
//
// Source: mark the function that runs a range of items of a parallel loop
// (body(b, e)) with CHALPX_LOOP("name"):
//   CHALPX_LOOP("spmv") [[gnu::noinline]] void spmv_items(spmv_data& d, std::uint32_t b, std::uint32_t e)
// With clang this expands to an `annotate` attribute that the plugin
// (plugin/ChalpxPlugin.cpp) finds. Other compilers ignore it.
//
// Build: the plugin writes chalpx_sites.cpp with one constant record per
// marked function in the ELF section `chalpx_sites`. The linker collects the
// section and defines __start_chalpx_sites / __stop_chalpx_sites around it,
// so the program can walk the records without a registration list.
//
// Run:
//   for (auto const& r : chalpx::compiler_sites()) ...
//   auto const* r = chalpx::find_site("spmv");   // nullptr: no record
//
// Inspect the records in a binary:  readelf -x chalpx_sites build/chalpx_bench

#pragma once

#include <chalpx/kinds.hpp>

#include <cstdint>
#include <cstring>

#if defined(__clang__)
#define CHALPX_LOOP(name) __attribute__((annotate("chalpx.loop:" name)))
#else
#define CHALPX_LOOP(name)
#endif

namespace chalpx {

    inline constexpr std::uint32_t site_magic = 0x34535848;    // "HXS4"
    inline constexpr std::uint32_t site_version = 1;

    // flags (plugin/LoopAnalyzer.h: chalpx::Flags)
    enum site_flags : std::uint32_t
    {
        uneven_data =
            1,    // an inner trip count depends on data: items cost different amounts
        uneven_item =
            2,    // an inner trip count depends on the item number (a triangle)
        trip_guessed = 4,    // some trip count was guessed
        opaque_call = 8,     // a call the compiler could not see into
        has_reuse = 16,      // an inner loop re-sweeps the same data
        no_item_loop = 32    // no loop over [b, e) was found
    };

    // Fixed size (160 bytes), plain data: what the plugin writes is what the program reads.
    // Numbers are per iteration of the item loop (one row, one pixel, ...).
    struct alignas(32) site_record
    {
        std::uint32_t magic;
        std::uint32_t version;
        char name[24];        // CHALPX_LOOP("...")
        char function[40];    // the marked function
        char file[40];
        std::uint32_t line;
        std::uint32_t kind;     // loop_kind
        std::uint32_t flags;    // site_flags
        float flops;            // weighted FP operations
        float load_bytes;
        float store_bytes;
        float indirect_bytes;    // part of load_bytes loaded through an index
        float chain_flops;       // part of flops on a loop-carried chain
        float intensity;         // flops per byte of memory traffic
        float chain_fraction;
        char reserved[8];    // pads the record to 160 bytes

        loop_kind kind_of() const
        {
            return kind <= 6 ? loop_kind(kind) : loop_kind::unknown;
        }
        bool uneven() const
        {
            return flags & (uneven_data | uneven_item);
        }
    };
    // Compilers align big constants to 32 bytes (gcc on x86 does); a record
    // of 160 = 5 x 32 bytes, aligned to 32, leaves no gaps between records.
    static_assert(sizeof(site_record) == 160, "records must tile the section");

    struct site_range
    {
        site_record const* b;
        site_record const* e;
        site_record const* begin() const
        {
            return b;
        }
        site_record const* end() const
        {
            return e;
        }
        std::size_t size() const
        {
            return std::size_t(e - b);
        }
    };

}    // namespace chalpx

// One record: CHALPX_SITE_RECORD(0) = { ... };  (the plugin writes these)
#define CHALPX_SITE_RECORD(id)                                                                 \
    __attribute__((used, section("chalpx_sites"))) constexpr chalpx::site_record          \
        chalpx_site_record_##id

// The linker defines these bounds when the section exists. Weak symbols
// let builds without the plugin link and report an empty record range.
extern "C" {
extern chalpx::site_record const __start_chalpx_sites[] __attribute__((weak));
extern chalpx::site_record const __stop_chalpx_sites[] __attribute__((weak));
}

namespace chalpx {

    inline site_range compiler_sites()
    {
        site_record const* first = __start_chalpx_sites;
        site_record const* last = __stop_chalpx_sites;
        if (!first || !last || last < first)
            return {nullptr, nullptr};
        return {first, last};
    }

    inline site_record const* find_site(char const* name)
    {
        for (auto const& record : compiler_sites())
            if (record.magic == site_magic &&
                std::strncmp(record.name, name, sizeof record.name) == 0)
                return &record;
        return nullptr;
    }

}    // namespace chalpx
