#!/usr/bin/env python3
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""port_lulesh.py <LULESH src dir> <out dir>: LULESH 2.0's OpenMP loops -> lulesh_for calls."""
import re, sys, os
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

def common(t):
    t = re.sub(r'#if _OPENMP\s*\n\s*#\s*include <omp.h>\s*\n#endif\s*\n', '', t)
    t = t.replace('omp_get_max_threads()', '2 /* CHALPX port: always the threaded (gather) path */')
    t = re.sub(r'#if _OPENMP\b', '#if 1 /* CHALPX port: was _OPENMP */', t)
    return t

# ---- init: always the threaded structures
init = common(open(os.path.join(src, 'lulesh-init.cc')).read())
init = init.replace('#include "lulesh.h"', '#include "lulesh_port.h"')
open(os.path.join(out, 'lulesh-init.cpp'), 'w').write(
    "// LULESH 2.0 lulesh-init.cc (LLNL, BSD licence: LICENSE-LULESH), unchanged except:\n"
    "// the OpenMP-only node-to-element corner lists are always built (the loops\n"
    "// gather forces per node, whatever runs them).\n" + init)

h = open(os.path.join(src, 'lulesh.h')).read()
# CHALPX port: LULESH allocates its per-cycle temporaries with malloc and frees
# them again every cycle. How fast that is depends on the allocator's state
# (mmap threshold, heap trimming), which differs between the first and later
# runs in one process: a timing artifact, not scheduling. A size-keyed pool
# keeps the blocks (and their touched pages) for the next cycle, for every runtime.
old_alloc = """template <typename T>
T *Allocate(size_t size)
{
   return static_cast<T *>(malloc(sizeof(T)*size)) ;
}

template <typename T>
void Release(T **ptr)
{
   if (*ptr != NULL) {
      free(*ptr) ;
      *ptr = NULL ;
   }
}"""
new_alloc = """// CHALPX port: temporaries come from a size-keyed pool (see lulesh_pool),
// so every cycle reuses the same blocks instead of malloc/free
void* lulesh_pool_get(size_t bytes);
void lulesh_pool_put(void* p);

template <typename T>
T *Allocate(size_t size)
{
   return static_cast<T *>(lulesh_pool_get(sizeof(T)*size)) ;
}

template <typename T>
void Release(T **ptr)
{
   if (*ptr != NULL) {
      lulesh_pool_put(*ptr) ;
      *ptr = NULL ;
   }
}"""
assert old_alloc in h
h = h.replace(old_alloc, new_alloc)
open(os.path.join(out, 'lulesh.h'), 'w').write(h)

# ---- lulesh.cc
t = open(os.path.join(src, 'lulesh.cc')).read()
lic_end = t.index('*/') + 2
header = t[:lic_end]
t = t[lic_end:]
t = t[:t.index('int main(int argc')]
t = common(t)
t = t.replace('#include "lulesh.h"', '#include "lulesh_port.h"')

lines = t.split('\n')
func = 'top'
counts = {}
abbrev = {}
res = []
i = 0
names = []
def fname_abbrev(f):
    s = f
    for a, b in (('Calc', ''), ('ForElems', ''), ('ForNodes', 'N'), ('Elems', ''), ('Constraint', 'C'),
                 ('Integrate', 'Int'), ('Stress', 'Str'), ('Hourglass', 'HG'), ('Control', 'Ctl'),
                 ('Position', 'Pos'), ('Velocity', 'Vel'), ('Acceleration', 'Acc'), ('Boundary', 'BC'),
                 ('Kinematics', 'Kin'), ('Lagrange', 'L'), ('Monotonic', 'Mono'), ('Gradient', 'Grad'),
                 ('Material', 'Mat'), ('Properties', 'Prop'), ('Apply', ''), ('Energy', 'En'),
                 ('Pressure', 'P'), ('Sound', 'Snd'), ('Speed', 'Spd'), ('Update', 'Upd'), ('Volumes', 'Vol'),
                 ('Force', 'F'), ('Region', 'Reg'), ('Eval', ''), ('EOS', 'Eos'), ('ForElem', '')):
        s = s.replace(a, b)
    s = s.replace('BCConditions', 'BC')
    return s[:13]
hdr = re.compile(r'^\s*for\s*\(\s*Index_t\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(.+?)\s*;\s*\+\+\s*\1\s*\)\s*(\{?)\s*(.*)$')
text_out = []
k = 0
src_lines = lines
while k < len(src_lines):
    L = src_lines[k]
    m = re.match(r'^(?:static\s+)?(?:inline\s+)?(?:void|Real_t)\s+(\w+)\s*\(', L)
    if m:
        func = m.group(1)
    if re.match(r'^\s*#pragma omp (parallel )?for\b', L):
        # next line must be the for header
        H = src_lines[k + 1]
        mh = hdr.match(H)
        if not mh:
            raise SystemExit(f'no for header after line {k+1}: {H!r}')
        var, ln, brace, rest = mh.groups()
        counts[func] = counts.get(func, 0) + 1
        name = f'lu-{fname_abbrev(func)}-{counts[func]}'
        assert len(name) < 24, name
        names.append((name, func))
        indent = re.match(r'^(\s*)', H).group(1)
        text_out.append(f'{indent}// was: {L.strip()}')
        if brace:
            text_out.append(f'{indent}lulesh_for("{name}", {ln}, [&](Index_t {var}) {{ {rest}')
            # find the matching close brace
            depth = 1 + rest.count('{') - rest.count('}')
            j = k + 2
            while True:
                s = src_lines[j]
                depth += s.count('{') - s.count('}')
                if depth == 0:
                    idx = s.rindex('}')
                    text_out.append(s[:idx + 1] + ');' + s[idx + 1:])
                    break
                text_out.append(s)
                j += 1
            k = j + 1
            continue
        else:
            # body on the next line(s): either '{' alone or a single statement
            nxt = src_lines[k + 2]
            if nxt.strip() == '{':
                text_out.append(f'{indent}lulesh_for("{name}", {ln}, [&](Index_t {var})')
                depth = 0
                j = k + 2
                while True:
                    s = src_lines[j]
                    depth += s.count('{') - s.count('}')
                    if depth == 0:
                        idx = s.rindex('}')
                        text_out.append(s[:idx + 1] + ');' + s[idx + 1:])
                        break
                    text_out.append(s)
                    j += 1
                k = j + 1
                continue
            else:
                assert nxt.rstrip().endswith(';'), nxt
                text_out.append(f'{indent}lulesh_for("{name}", {ln}, [&](Index_t {var}) {{')
                text_out.append(nxt)
                text_out.append(f'{indent}}});')
                k += 3
                continue
    if re.match(r'^\s*#pragma omp parallel\b', L):
        text_out.append(re.match(r'^(\s*)', L).group(1) + '// was: ' + L.strip() + ' (the block is now plain code)')
        k += 1
        continue
    if '#pragma omp' in L:
        raise SystemExit(f'unhandled pragma at {k+1}: {L}')
    text_out.append(L)
    k += 1

body = '\n'.join(text_out)

# The two time-step constraints keep a minimum per OpenMP thread; here a
# minimum per item (a fixed block of elements), taken in item order: the
# result (the smallest dt) is the same number whatever ran the items.
def replace_func(body, name, new):
    a = body.index('void ' + name + '(')
    a = body.rindex('static inline', 0, a)
    b = body.index('/******************************************/', a)
    return body[:a] + new + '\n' + body[b:]

COURANT = """static inline
void CalcCourantConstraintForElems(Domain &domain, Index_t length,
                                   Index_t *regElemlist,
                                   Real_t qqc, Real_t& dtcourant)
{
   // CHALPX port: one minimum per item instead of one per OpenMP thread
   Real_t   qqc2 = Real_t(64.0) * qqc * qqc ;
   Real_t const dtcourant_in = dtcourant ;
   std::vector<Real_t>& dt_part = lulesh_parts(0, length) ;
   std::vector<Index_t>& el_part = lulesh_elems(0, length) ;
   lulesh_for_items("lu-CourantC-1", length, [&](std::uint32_t it, Index_t i0, Index_t i1) {
      Real_t   dtcourant_tmp = dtcourant_in;
      Index_t  courant_elem  = -1 ;
      for (Index_t i = i0 ; i < i1 ; ++i) {
         Index_t indx = regElemlist[i] ;
         Real_t dtf = domain.ss(indx) * domain.ss(indx) ;

         if ( domain.vdov(indx) < Real_t(0.) ) {
            dtf = dtf
                + qqc2 * domain.arealg(indx) * domain.arealg(indx)
                * domain.vdov(indx) * domain.vdov(indx) ;
         }

         dtf = SQRT(dtf) ;
         dtf = domain.arealg(indx) / dtf ;

         if (domain.vdov(indx) != Real_t(0.)) {
            if ( dtf < dtcourant_tmp ) {
               dtcourant_tmp = dtf ;
               courant_elem  = indx ;
            }
         }
      }
      dt_part[it] = dtcourant_tmp ;
      el_part[it] = courant_elem ;
   });

   Real_t best = dtcourant_in ;
   Index_t best_elem = -1 ;
   for (std::size_t it = 0; it < lulesh_items_of(length); ++it) {
      if (el_part[it] != -1 && dt_part[it] < best) {
         best = dt_part[it] ;
         best_elem = el_part[it] ;
      }
   }
   if (best_elem != -1) {
      dtcourant = best ;
   }
   return ;
}
"""

HYDRO = """static inline
void CalcHydroConstraintForElems(Domain &domain, Index_t length,
                                 Index_t *regElemlist, Real_t dvovmax, Real_t& dthydro)
{
   // CHALPX port: one minimum per item instead of one per OpenMP thread
   Real_t const dthydro_in = dthydro ;
   std::vector<Real_t>& dt_part = lulesh_parts(1, length) ;
   std::vector<Index_t>& el_part = lulesh_elems(1, length) ;
   lulesh_for_items("lu-HydroC-1", length, [&](std::uint32_t it, Index_t i0, Index_t i1) {
      Real_t dthydro_tmp = dthydro_in ;
      Index_t hydro_elem = -1 ;
      for (Index_t i = i0 ; i < i1 ; ++i) {
         Index_t indx = regElemlist[i] ;

         if (domain.vdov(indx) != Real_t(0.)) {
            Real_t dtdvov = dvovmax / (FABS(domain.vdov(indx))+Real_t(1.e-20)) ;

            if ( dthydro_tmp > dtdvov ) {
                  dthydro_tmp = dtdvov ;
                  hydro_elem = indx ;
            }
         }
      }
      dt_part[it] = dthydro_tmp ;
      el_part[it] = hydro_elem ;
   });

   Real_t best = dthydro_in ;
   Index_t best_elem = -1 ;
   for (std::size_t it = 0; it < lulesh_items_of(length); ++it) {
      if (el_part[it] != -1 && dt_part[it] < best) {
         best = dt_part[it] ;
         best_elem = el_part[it] ;
      }
   }
   if (best_elem != -1) {
      dthydro = best ;
   }
   return ;
}
"""
body = replace_func(body, 'CalcCourantConstraintForElems', COURANT)
body = replace_func(body, 'CalcHydroConstraintForElems', HYDRO)
names = [n for n in names if n[1] not in ('CalcCourantConstraintForElems', 'CalcHydroConstraintForElems')]
names += [('lu-CourantC-1', 'CalcCourantConstraintForElems'), ('lu-HydroC-1', 'CalcHydroConstraintForElems')]
open(os.path.join(out, 'lulesh-body.inc'), 'w').write(body)
open(os.path.join(out, 'LICENSE-LULESH'), 'w').write(header.lstrip('/*').rstrip('*/') + '\n')
for n, f in names:
    print(n, f)
