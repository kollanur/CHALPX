//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// NPB CG (conjugate gradient, inverse power method), ported from NPB-CPP's
// NPB-OMP/CG/cg.cpp (MIT, GMAP/PUCRS; originally NASA NPB 3.4). makea,
// sparse, sprnvc and vecset are the original's, with the row arrays flat.
// The original's OpenMP loops, and what they became here:
//   conj_grad init   q = z = 0, r = x, p = r          npb-cg-init
//   rho = r.r        reduction                        npb-cg-dot (partials)
//   q = A p          spmv                             npb-cg-spmv
//   d = p.q          reduction                        npb-cg-dot
//   z += a p, r -= a q, rho = r.r                     npb-cg-zr
//   p = r + beta p                                    npb-cg-xpay
//   r = A z; sum (x - r)^2                            npb-cg-spmv, npb-cg-diff2
//   x.z, z.z         reduction                        npb-cg-norms
//   x = z / ||z||                                     npb-cg-scale
// An item is a block of `per` rows.

#include "suites.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace suites {

    struct cg_mat
    {
        std::vector<int> rowstr, colidx;
        std::vector<double> a;
        std::uint32_t per = 64, n = 0;    // rows per item, rows
    };
    struct cg_vec
    {
        std::vector<double> v;
        std::uint32_t per = 64, n = 0;
    };
    struct cg_parts    // one partial sum per item (two for the norms)
    {
        std::vector<double> s, t;
    };

    struct cg_state
    {
        char cls = 'B';
        int na = 0, nonzer = 0, niter = 0;
        double shift = 0, rcond = 0.1, zeta_ref = 0;
        cg_mat A;
        cg_vec x, z, p, q, r;
        cg_parts rho_p, d_p, sum_p, nrm_p;
        std::uint32_t items = 0;
        double rho = 0, rho0 = 0, d = 0, alpha = 0, beta = 0, rnorm = 0;
        double nt1 = 0, nt2 = 0, zeta = 0;
        int it = 0;
    };

    // ------------------------------------------------------------ loops
    static inline void rows_of(std::uint32_t per, std::uint32_t n, std::uint32_t i, std::uint32_t& j0, std::uint32_t& j1)
    {
        j0 = i * per;
        j1 = std::min(n, j0 + per);
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-init") void cg_init_items(
        cg_vec const& x, cg_vec& q, cg_vec& z, cg_vec& r, cg_vec& p, std::uint32_t b, std::uint32_t e)
    {
        std::uint32_t const j0 = b * x.per, j1 = std::min(x.n, e * x.per);
        for (std::uint32_t j = j0; j < j1; ++j)
        {
            q.v[j] = 0.0;
            z.v[j] = 0.0;
            r.v[j] = x.v[j];
            p.v[j] = r.v[j];
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-dot") void cg_dot_items(
        cg_vec const& a, cg_vec const& c, cg_parts& out, std::uint32_t b, std::uint32_t e)
    {
        double const* __restrict x = a.v.data();
        double const* __restrict y = c.v.data();
        for (std::uint32_t i = b; i != e; ++i)
        {
            std::uint32_t j0, j1;
            rows_of(a.per, a.n, i, j0, j1);
            double s = 0;
            for (std::uint32_t j = j0; j < j1; ++j)
                s += x[j] * y[j];
            out.s[i] = s;
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-spmv") void cg_spmv_items(
        cg_mat const& A, cg_vec const& p, cg_vec& q, std::uint32_t b, std::uint32_t e)
    {
        int const* __restrict rs = A.rowstr.data();
        int const* __restrict ci = A.colidx.data();
        double const* __restrict a = A.a.data();
        double const* __restrict x = p.v.data();
        double* __restrict y = q.v.data();
        std::uint32_t const j0 = b * A.per, j1 = std::min(A.n, e * A.per);
        for (std::uint32_t j = j0; j < j1; ++j)
        {
            double suml = 0.0;
            for (int k = rs[j]; k < rs[j + 1]; ++k)
                suml += a[k] * x[ci[k]];
            y[j] = suml;
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-zr") void cg_zr_items(cg_vec const& p, cg_vec const& q,
        double const& alpha, cg_vec& z, cg_vec& r, cg_parts& rho_p, std::uint32_t b, std::uint32_t e)
    {
        double const al = alpha;
        for (std::uint32_t i = b; i != e; ++i)
        {
            std::uint32_t j0, j1;
            rows_of(p.per, p.n, i, j0, j1);
            double s = 0;
            for (std::uint32_t j = j0; j < j1; ++j)
            {
                z.v[j] += al * p.v[j];
                r.v[j] -= al * q.v[j];
                s += r.v[j] * r.v[j];
            }
            rho_p.s[i] = s;
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-xpay") void cg_xpay_items(
        cg_vec const& r, double const& beta, cg_vec& p, std::uint32_t b, std::uint32_t e)
    {
        double const be = beta;
        std::uint32_t const j0 = b * r.per, j1 = std::min(r.n, e * r.per);
        for (std::uint32_t j = j0; j < j1; ++j)
            p.v[j] = r.v[j] + be * p.v[j];
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-diff2") void cg_diff2_items(
        cg_vec const& x, cg_vec const& r, cg_parts& out, std::uint32_t b, std::uint32_t e)
    {
        for (std::uint32_t i = b; i != e; ++i)
        {
            std::uint32_t j0, j1;
            rows_of(x.per, x.n, i, j0, j1);
            double s = 0;
            for (std::uint32_t j = j0; j < j1; ++j)
            {
                double const d = x.v[j] - r.v[j];
                s += d * d;
            }
            out.s[i] = s;
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-norms") void cg_norms_items(
        cg_vec const& x, cg_vec const& z, cg_parts& out, std::uint32_t b, std::uint32_t e)
    {
        for (std::uint32_t i = b; i != e; ++i)
        {
            std::uint32_t j0, j1;
            rows_of(x.per, x.n, i, j0, j1);
            double s = 0, t = 0;
            for (std::uint32_t j = j0; j < j1; ++j)
            {
                s += x.v[j] * z.v[j];
                t += z.v[j] * z.v[j];
            }
            out.s[i] = s;
            out.t[i] = t;
        }
    }

    [[gnu::noinline]] CHALPX_LOOP("npb-cg-scale") void cg_scale_items(
        cg_vec const& z, double const& f, cg_vec& x, std::uint32_t b, std::uint32_t e)
    {
        double const s = f;
        std::uint32_t const j0 = b * z.per, j1 = std::min(z.n, e * z.per);
        for (std::uint32_t j = j0; j < j1; ++j)
            x.v[j] = s * z.v[j];
    }

    static double sum_s(cg_parts const& p)
    {
        double s = 0;
        for (double x : p.s)
            s += x;
        return s;
    }
    static double sum_t(cg_parts const& p)
    {
        double s = 0;
        for (double x : p.t)
            s += x;
        return s;
    }

    // ------------------------------------------------------------ steps
    // conj_grad, before the CG iterations
    CHALPX_STEP("npb-cg-start") void cg_start(step_runner& R, cg_state& s)
    {
        R.loop("npb-cg-init", s.items, cg_init_items, s.x, s.q, s.z, s.r, s.p);
        R.loop("npb-cg-dot", s.items, cg_dot_items, s.r, s.r, s.rho_p);
        s.rho = sum_s(s.rho_p);
        R.end();
    }

    // one of conj_grad's 25 CG iterations
    CHALPX_STEP("npb-cg-iter") void cg_iter(step_runner& R, cg_state& s)
    {
        s.rho0 = s.rho;
        R.loop("npb-cg-spmv", s.items, cg_spmv_items, s.A, s.p, s.q);
        R.loop("npb-cg-dot", s.items, cg_dot_items, s.p, s.q, s.d_p);
        s.d = sum_s(s.d_p);
        s.alpha = s.rho0 / s.d;
        R.loop("npb-cg-zr", s.items, cg_zr_items, s.p, s.q, s.alpha, s.z, s.r, s.rho_p);
        s.rho = sum_s(s.rho_p);
        s.beta = s.rho / s.rho0;
        R.loop("npb-cg-xpay", s.items, cg_xpay_items, s.r, s.beta, s.p);
        R.end();
    }

    // the end of conj_grad (residual) and of the outer iteration (zeta, x)
    CHALPX_STEP("npb-cg-finish") void cg_finish(step_runner& R, cg_state& s)
    {
        R.loop("npb-cg-spmv", s.items, cg_spmv_items, s.A, s.z, s.r);
        R.loop("npb-cg-diff2", s.items, cg_diff2_items, s.x, s.r, s.sum_p);
        s.rnorm = std::sqrt(sum_s(s.sum_p));
        R.loop("npb-cg-norms", s.items, cg_norms_items, s.x, s.z, s.nrm_p);
        s.nt1 = sum_s(s.nrm_p);
        s.nt2 = 1.0 / std::sqrt(sum_t(s.nrm_p));
        s.zeta = s.shift + 1.0 / s.nt1;
        R.loop("npb-cg-scale", s.items, cg_scale_items, s.z, s.nt2, s.x);
        R.end();
    }

    // one NPB iteration: conj_grad (25 CG steps + residual), zeta, x = z/|z|
    static void cg_outer(step_runner& R, cg_state& s)
    {
        R.begin_step("npb-cg-start");
        cg_start(R, s);
        for (int cgit = 1; cgit <= 25; ++cgit)
        {
            R.begin_step("npb-cg-iter");
            cg_iter(R, s);
        }
        R.begin_step("npb-cg-finish");
        cg_finish(R, s);
        ++s.it;
    }

    // ------------------------------------------------------------ setup (the original's)
    struct cg_gen
    {
        double tran = 314159265.0, amult = 1220703125.0;
    };

    static void sprnvc(cg_gen& g, int n, int nz, int nn1, double v[], int iv[])
    {
        int nzv = 0;
        while (nzv < nz)
        {
            double const vecelt = randlc(&g.tran, g.amult);
            double const vecloc = randlc(&g.tran, g.amult);
            int const i = int(nn1 * vecloc) + 1;
            if (i > n)
                continue;
            bool was_gen = false;
            for (int ii = 0; ii < nzv; ii++)
                if (iv[ii] == i)
                {
                    was_gen = true;
                    break;
                }
            if (was_gen)
                continue;
            v[nzv] = vecelt;
            iv[nzv] = i;
            nzv = nzv + 1;
        }
    }

    static void vecset(double v[], int iv[], int* nzv, int i, double val)
    {
        bool set = false;
        for (int k = 0; k < *nzv; k++)
            if (iv[k] == i)
            {
                v[k] = val;
                set = true;
            }
        if (!set)
        {
            v[*nzv] = val;
            iv[*nzv] = i;
            *nzv = *nzv + 1;    // NPB's Fortran original increments nzv here as well
        }
    }

    static void sparse(double a[], int colidx[], int rowstr[], int n, int nz, int nonzer, int arow[], int const* acol,
        double const* aelt, int nzloc[], double rcond, double shift)
    {
        int const W = nonzer + 1;
        int const nrows = n;
        for (int j = 0; j < nrows + 1; j++)
            rowstr[j] = 0;
        for (int i = 0; i < n; i++)
            for (int nza = 0; nza < arow[i]; nza++)
            {
                int const j = acol[i * W + nza] + 1;
                rowstr[j] = rowstr[j] + arow[i];
            }
        rowstr[0] = 0;
        for (int j = 1; j < nrows + 1; j++)
            rowstr[j] = rowstr[j] + rowstr[j - 1];
        int nza = rowstr[nrows] - 1;
        if (nza > nz)
        {
            std::printf("npb-cg: space for matrix elements exceeded in sparse (%d > %d)\n", nza, nz);
            std::exit(EXIT_FAILURE);
        }
        for (int j = 0; j < nrows; j++)
        {
            for (int k = rowstr[j]; k < rowstr[j + 1]; k++)
            {
                a[k] = 0.0;
                colidx[k] = -1;
            }
            nzloc[j] = 0;
        }
        double size = 1.0;
        double const ratio = std::pow(rcond, (1.0 / double(n)));
        for (int i = 0; i < n; i++)
        {
            for (int nz2 = 0; nz2 < arow[i]; nz2++)
            {
                int const j = acol[i * W + nz2];
                double const scale = size * aelt[i * W + nz2];
                for (int nzrow = 0; nzrow < arow[i]; nzrow++)
                {
                    int const jcol = acol[i * W + nzrow];
                    double va = aelt[i * W + nzrow] * scale;
                    if (jcol == j && j == i)
                        va = va + rcond - shift;
                    bool goto_40 = false;
                    int k;
                    for (k = rowstr[j]; k < rowstr[j + 1]; k++)
                    {
                        if (colidx[k] > jcol)
                        {
                            for (int kk = rowstr[j + 1] - 2; kk >= k; kk--)
                                if (colidx[kk] > -1)
                                {
                                    a[kk + 1] = a[kk];
                                    colidx[kk + 1] = colidx[kk];
                                }
                            colidx[k] = jcol;
                            a[k] = 0.0;
                            goto_40 = true;
                            break;
                        }
                        else if (colidx[k] == -1)
                        {
                            colidx[k] = jcol;
                            goto_40 = true;
                            break;
                        }
                        else if (colidx[k] == jcol)
                        {
                            nzloc[j] = nzloc[j] + 1;
                            goto_40 = true;
                            break;
                        }
                    }
                    if (!goto_40)
                    {
                        std::printf("npb-cg: internal error in sparse: i=%d\n", i);
                        std::exit(EXIT_FAILURE);
                    }
                    a[k] = a[k] + va;
                }
            }
            size = size * ratio;
        }
        for (int j = 1; j < nrows; j++)
            nzloc[j] = nzloc[j] + nzloc[j - 1];
        for (int j = 0; j < nrows; j++)
        {
            int const j1 = j > 0 ? rowstr[j] - nzloc[j - 1] : 0;
            int const j2 = rowstr[j + 1] - nzloc[j];
            int n2 = rowstr[j];
            for (int k = j1; k < j2; k++)
            {
                a[k] = a[n2];
                colidx[k] = colidx[n2];
                n2 = n2 + 1;
            }
        }
        for (int j = 1; j < nrows + 1; j++)
            rowstr[j] = rowstr[j] - nzloc[j - 1];
    }

    static void cg_setup(cg_state& s, char cls)
    {
        s.cls = cls;
        switch (cls)
        {
        case 'S': s.na = 1400; s.nonzer = 7; s.niter = 15; s.shift = 10.0; s.zeta_ref = 8.5971775078648; break;
        case 'W': s.na = 7000; s.nonzer = 8; s.niter = 15; s.shift = 12.0; s.zeta_ref = 10.362595087124; break;
        case 'A': s.na = 14000; s.nonzer = 11; s.niter = 15; s.shift = 20.0; s.zeta_ref = 17.130235054029; break;
        case 'C': s.na = 150000; s.nonzer = 15; s.niter = 75; s.shift = 110.0; s.zeta_ref = 28.973605592845; break;
        default: s.cls = 'B'; s.na = 75000; s.nonzer = 13; s.niter = 75; s.shift = 60.0; s.zeta_ref = 22.712745482631; break;
        }
        int const na = s.na, nonzer = s.nonzer, W = nonzer + 1;
        int const nz = na * W * W, naz = na * W;
        std::vector<int> arow(na), acol(naz), iv(na);
        std::vector<double> aelt(naz);
        s.A.rowstr.assign(na + 1, 0);
        s.A.colidx.assign(nz, 0);
        s.A.a.assign(nz, 0.0);
        cg_gen g;
        (void)randlc(&g.tran, g.amult);    // zeta = randlc(&tran, amult) in the original
        // makea
        int nn1 = 1;
        do
            nn1 = 2 * nn1;
        while (nn1 < na);
        std::vector<int> ivc(W + 1);
        std::vector<double> vc(W + 1);
        for (int iouter = 0; iouter < na; iouter++)
        {
            int nzv = nonzer;
            sprnvc(g, na, nzv, nn1, vc.data(), ivc.data());
            vecset(vc.data(), ivc.data(), &nzv, iouter + 1, 0.5);
            arow[iouter] = nzv;
            for (int ivelt = 0; ivelt < nzv; ivelt++)
            {
                acol[iouter * W + ivelt] = ivc[ivelt] - 1;
                aelt[iouter * W + ivelt] = vc[ivelt];
            }
        }
        sparse(s.A.a.data(), s.A.colidx.data(), s.A.rowstr.data(), na, nz, nonzer, arow.data(), acol.data(),
            aelt.data(), iv.data(), s.rcond, s.shift);
        std::uint32_t const per = 64;
        s.A.per = per;
        s.A.n = std::uint32_t(na);
        s.items = (std::uint32_t(na) + per - 1) / per;
        for (cg_vec* v : {&s.x, &s.z, &s.p, &s.q, &s.r})
        {
            v->v.assign(std::size_t(na) + 2, 0.0);
            v->per = per;
            v->n = std::uint32_t(na);
        }
        for (cg_parts* p : {&s.rho_p, &s.d_p, &s.sum_p, &s.nrm_p})
        {
            p->s.assign(s.items, 0.0);
            p->t.assign(s.items, 0.0);
        }
    }

    // the state right before NPB's timed section: x = 1, zeta = 0 (the
    // untimed warm-up iteration of the original only touches pages and is
    // undone by x = 1; it is not repeated here)
    static void cg_reset(cg_state& s)
    {
        std::fill(s.x.v.begin(), s.x.v.end(), 1.0);
        for (cg_vec* v : {&s.z, &s.p, &s.q, &s.r})
            std::fill(v->v.begin(), v->v.end(), 0.0);
        s.zeta = 0;
        s.it = 0;
    }

    suite_program make_npb_cg(char cls)
    {
        auto s = std::make_shared<cg_state>();
        auto built = std::make_shared<char>(0);
        suite_program P;
        P.name = "npb-cg";
        P.what = std::string("NAS CG class ") + cls + ": conjugate gradient on a random sparse matrix (25 CG steps per iteration)";
        P.init = [s, built, cls] {
            if (!*built)
            {
                cg_setup(*s, cls);
                *built = 1;
            }
            cg_reset(*s);
        };
        P.step = [s](step_runner& R) { cg_outer(R, *s); };
        P.checksum = [s] {
            double c = s->zeta;
            for (std::size_t j = 0; j != s->x.v.size(); ++j)
                c += s->x.v[j] * double(j % 7 + 1);
            return c;
        };
        P.niter = cls == 'S' || cls == 'W' || cls == 'A' ? 15 : 75;
        P.verify = [s](bool& ok) {
            double const err = std::fabs(s->zeta - s->zeta_ref) / s->zeta_ref;
            ok = err <= 1.0e-10;
            char buf[200];
            std::snprintf(buf, sizeof buf, "zeta %.13e (reference %.13e, error %.2e)", s->zeta, s->zeta_ref, err);
            return std::string(buf);
        };
        return P;
    }

}    // namespace suites
