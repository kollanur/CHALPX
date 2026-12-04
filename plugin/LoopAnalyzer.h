//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// What limits one parallel loop, read from its source.
//
// Counting the operations and memory references of a loop body is not
// enough to name a loop's kind (what limits it), so this analyzer also
// looks at how the body uses memory and registers:
//   item loop       the loop over the items [b, e) the runtime hands out;
//                   everything is counted per iteration of it
//   flops           floating-point operations, weighted by cost
//                   (+ - * = 1, / and sqrt = 4, exp/sin/... = 8)
//   load / store    bytes read and written through memory (not local
//                   arrays like `double v[16]`, which live in registers/L1)
//   indirect        loads whose address comes from another load (a[ix[i]])
//   chain ops       flops on a loop-carried dependence chain: an operation
//                   that reads a scalar written in an earlier iteration of
//                   the same loop (v = v * m + c). If most flops are on a
//                   chain, the core waits for its own results: latency.
//   reuse           a loop that sweeps the same addresses again (its own
//                   counter does not appear in them, an inner loop's does)
//   uneven          an inner loop whose trip count depends on data
//                   (rp[r] .. rp[r+1], or `while (|z| <= 2)`), or on the
//                   item number (a triangle): items cost different amounts
// Kind, in this order (first rule that fires):
//   gather   >= 10% of the loaded bytes are indirect
//   latency  >= 50% of the flops are chain ops, and >= 0.25 flops per byte
//   compute  >= 0.5 flops per byte of memory traffic (or no memory at all)
//   store    stores, no loads
//   cache    a reuse loop inside the item
//   stream   everything else
// Trip counts the compiler cannot see (`i != d.iters`) are guessed as 16
// and flagged. Only ratios decide the kind, so a guess
// rarely matters; the record says when one was made.

#pragma once

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace chalpx {

    // Must match chalpx::loop_kind (include/chalpx/kinds.hpp).
    enum class Kind : unsigned
    {
        unknown = 0,
        compute,
        latency,
        cache,
        stream,
        store,
        gather
    };

    inline const char* kindName(Kind k)
    {
        switch (k)
        {
        case Kind::compute:
            return "compute";
        case Kind::latency:
            return "latency";
        case Kind::cache:
            return "cache";
        case Kind::stream:
            return "stream";
        case Kind::store:
            return "store";
        case Kind::gather:
            return "gather";
        default:
            return "unknown";
        }
    }

    // Must match chalpx::site_flags.
    enum Flags : unsigned
    {
        kUnevenData =
            1,    // an inner trip count depends on loaded/computed data
        kUnevenItem = 2,     // an inner trip count depends on the item number
        kTripGuessed = 4,    // some trip count was guessed (16)
        kOpaqueCall = 8,     // a call the compiler cannot see into
        kReuse = 16,         // a loop re-sweeps the same addresses
        kNoItemLoop = 32,    // no loop over [b, e) found: counted per call
    };

    struct Result
    {
        double flops = 0, chainFlops = 0;
        double loadBytes = 0, storeBytes = 0, indirectBytes = 0;
        unsigned flags = 0;
        Kind kind = Kind::unknown;
        std::string why;    // the rule that fired, for the remark

        double intensity() const
        {
            double const b = loadBytes + storeBytes;
            return b > 0 ? flops / b : 1e9;
        }
        double chainFraction() const
        {
            return flops > 0 ? chainFlops / flops : 0;
        }
    };

    class LoopAnalyzer
    {
    public:
        static constexpr double kGuess = 16;
        static constexpr double kChainMinIntensity = 0.25;
        static constexpr int kMaxInline = 3;

        explicit LoopAnalyzer(clang::ASTContext& C)
          : Ctx(C)
        {
        }

        Result analyze(const clang::FunctionDecl* FD)
        {
            R = Result{};
            const clang::Stmt* Body = FD->getBody();
            if (!Body)
                return R;
            std::set<const clang::VarDecl*> params;
            for (const clang::ParmVarDecl* P : FD->parameters())
                if (P->getType()->isIntegerType())
                    params.insert(P);
            collectLocalArrays(Body);

            const clang::ForStmt* Item = findItemLoop(Body, params);
            if (Item)
            {
                // the item number and every local computed from it
                for (const clang::VarDecl* V : inductionVars(Item))
                    ItemTaint.insert(V);
                grow(Item->getBody(), ItemTaint);
                count(Item->getBody(), 1.0);
            }
            else
            {
                R.flags |= kNoItemLoop;
                count(Body, 1.0);
            }
            classify();
            return R;
        }

    private:
        using VarSet = std::set<const clang::VarDecl*>;

        struct Loop
        {
            VarSet ind;    // its counters
            VarSet
                chain;    // values carried from one iteration to the next, and what is computed from them
            VarSet indT;    // its counters and what is computed from them
            std::set<llvm::FoldingSetNodeID> seen
                [2];    // accesses already counted in this iteration (load, store)
        };

        clang::ASTContext& Ctx;
        Result R;
        VarSet LocalArrays, ItemTaint;
        std::vector<Loop> Stack;
        std::set<llvm::FoldingSetNodeID>
            TopSeen[2];    // the same, outside any inner loop
        int InlineDepth = 0;
        llvm::SmallPtrSet<const clang::FunctionDecl*, 8> InStack;

        // ------------------------------------------------------------ helpers
        static const clang::VarDecl* varOf(const clang::Expr* E)
        {
            if (!E)
                return nullptr;
            if (const auto* DR = llvm::dyn_cast<clang::DeclRefExpr>(
                    E->IgnoreParenImpCasts()))
                return llvm::dyn_cast<clang::VarDecl>(DR->getDecl());
            return nullptr;
        }

        template <typename F>
        static void forEach(const clang::Stmt* S, F&& f)
        {
            if (!S)
                return;
            f(S);
            if (llvm::isa<clang::LambdaExpr>(S))
                return;
            for (const clang::Stmt* C : S->children())
                forEach(C, f);
        }

        static bool refsAny(const clang::Stmt* S, const VarSet& Vs)
        {
            bool hit = false;
            if (Vs.empty())
                return false;
            forEach(S, [&](const clang::Stmt* X) {
                if (const auto* DR = llvm::dyn_cast<clang::DeclRefExpr>(X))
                    if (const auto* V =
                            llvm::dyn_cast<clang::VarDecl>(DR->getDecl()))
                        hit = hit || Vs.count(V);
            });
            return hit;
        }

        void collectLocalArrays(const clang::Stmt* S)
        {
            forEach(S, [&](const clang::Stmt* X) {
                if (const auto* DS = llvm::dyn_cast<clang::DeclStmt>(X))
                    for (const clang::Decl* D : DS->decls())
                        if (const auto* V = llvm::dyn_cast<clang::VarDecl>(D))
                            if (V->getType()->isConstantArrayType())
                                LocalArrays.insert(V);
            });
        }

        // Is E a memory access (not a local array)? Then its element size.
        std::optional<double> memAccess(const clang::Expr* E) const
        {
            E = E->IgnoreParens();
            const clang::Expr* Base = nullptr;
            if (const auto* A = llvm::dyn_cast<clang::ArraySubscriptExpr>(E))
            {
                Base = A->getBase()->IgnoreParenImpCasts();
                // acc[r][j]: walk to the innermost base
                while (const auto* A2 =
                           llvm::dyn_cast<clang::ArraySubscriptExpr>(Base))
                    Base = A2->getBase()->IgnoreParenImpCasts();
                if (const clang::VarDecl* V = varOf(Base))
                    if (LocalArrays.count(V))
                        return std::nullopt;
            }
            else if (const auto* O =
                         llvm::dyn_cast<clang::CXXOperatorCallExpr>(E))
            {
                if (O->getOperator() != clang::OO_Subscript)
                    return std::nullopt;
            }
            else if (const auto* U = llvm::dyn_cast<clang::UnaryOperator>(E))
            {
                if (U->getOpcode() != clang::UO_Deref)
                    return std::nullopt;
            }
            else
                return std::nullopt;
            clang::QualType T = E->getType().getNonReferenceType();
            double sz = 8;
            if (!T.isNull() && !T->isIncompleteType() && !T->isDependentType())
                sz = double(Ctx.getTypeSizeInChars(T).getQuantity());
            return sz;
        }

        bool containsMem(const clang::Stmt* S) const
        {
            bool hit = false;
            forEach(S, [&](const clang::Stmt* X) {
                if (const auto* E = llvm::dyn_cast<clang::Expr>(X))
                    hit = hit || memAccess(E).has_value();
            });
            return hit;
        }

        // Variables written in S. trivial: ++x, x--, x += <constant>.
        static void writes(const clang::Stmt* S, VarSet& trivial, VarSet& other)
        {
            forEach(S, [&](const clang::Stmt* X) {
                if (const auto* U = llvm::dyn_cast<clang::UnaryOperator>(X))
                {
                    if (U->isIncrementDecrementOp())
                        if (const clang::VarDecl* V = varOf(U->getSubExpr()))
                            trivial.insert(V);
                }
                else if (const auto* CA =
                             llvm::dyn_cast<clang::CompoundAssignOperator>(X))
                {
                    if (const clang::VarDecl* V = varOf(CA->getLHS()))
                    {
                        bool const constant = CA->getRHS()
                                                  ->IgnoreParenImpCasts()
                                                  ->getStmtClass() ==
                            clang::Stmt::IntegerLiteralClass;
                        (constant ? trivial : other).insert(V);
                    }
                }
                else if (const auto* B =
                             llvm::dyn_cast<clang::BinaryOperator>(X))
                {
                    if (B->getOpcode() == clang::BO_Assign)
                        if (const clang::VarDecl* V = varOf(B->getLHS()))
                            other.insert(V);
                }
                else if (const auto* G = llvm::dyn_cast<clang::GCCAsmStmt>(X))
                {
                    for (unsigned i = 0; i != G->getNumOutputs(); ++i)
                        if (const clang::VarDecl* V =
                                varOf(G->getOutputExpr(i)))
                            other.insert(V);
                }
            });
        }

        static VarSet declaredIn(const clang::Stmt* S)
        {
            VarSet out;
            forEach(S, [&](const clang::Stmt* X) {
                if (const auto* DS = llvm::dyn_cast<clang::DeclStmt>(X))
                    for (const clang::Decl* D : DS->decls())
                        if (const auto* V = llvm::dyn_cast<clang::VarDecl>(D))
                            out.insert(V);
            });
            return out;
        }

        static VarSet reads(const clang::Stmt* S)
        {
            VarSet out;
            forEach(S, [&](const clang::Stmt* X) {
                if (const auto* DR = llvm::dyn_cast<clang::DeclRefExpr>(X))
                    if (const auto* V =
                            llvm::dyn_cast<clang::VarDecl>(DR->getDecl()))
                        out.insert(V);
            });
            return out;
        }

        // Add to T every local of S whose value is computed from something in T
        // (declarations and plain assignments), until nothing changes.
        static void grow(const clang::Stmt* S, VarSet& T)
        {
            for (int round = 0; round != 4; ++round)
            {
                std::size_t const before = T.size();
                forEach(S, [&](const clang::Stmt* X) {
                    if (const auto* DS = llvm::dyn_cast<clang::DeclStmt>(X))
                    {
                        for (const clang::Decl* D : DS->decls())
                            if (const auto* V =
                                    llvm::dyn_cast<clang::VarDecl>(D))
                                if (V->getInit() && refsAny(V->getInit(), T))
                                    T.insert(V);
                    }
                    else if (const auto* B =
                                 llvm::dyn_cast<clang::BinaryOperator>(X))
                    {
                        if (B->isAssignmentOp())
                            if (const clang::VarDecl* V = varOf(B->getLHS()))
                                if (refsAny(B->getRHS(), T))
                                    T.insert(V);
                    }
                });
                if (T.size() == before)
                    break;
            }
        }

        static VarSet inductionVars(const clang::ForStmt* F)
        {
            VarSet ind, other;
            if (F->getInit())
            {
                for (const clang::VarDecl* V : declaredIn(F->getInit()))
                    ind.insert(V);
                writes(F->getInit(), ind, ind);
            }
            if (F->getInc())
                writes(F->getInc(), ind, ind);
            return ind;
        }

        // The outermost `for` whose start or end mentions the item bounds.
        static const clang::ForStmt* findItemLoop(
            const clang::Stmt* S, const VarSet& params)
        {
            if (!S)
                return nullptr;
            if (const auto* F = llvm::dyn_cast<clang::ForStmt>(S))
            {
                if (refsAny(F->getInit(), params) ||
                    refsAny(F->getCond(), params))
                    return F;
                return findItemLoop(F->getBody(), params);
            }
            if (llvm::isa<clang::LambdaExpr>(S))
                return nullptr;
            for (const clang::Stmt* C : S->children())
                if (const clang::ForStmt* F = findItemLoop(C, params))
                    return F;
            return nullptr;
        }

        // Constant trip count of `for (i = a; i < b; i += s)` (int or size_t).
        std::optional<double> constTrip(const clang::ForStmt* F) const
        {
            const clang::VarDecl* V = nullptr;
            std::optional<llvm::APSInt> A;
            if (const auto* DS =
                    llvm::dyn_cast_or_null<clang::DeclStmt>(F->getInit()))
            {
                if (DS->isSingleDecl())
                    if ((V = llvm::dyn_cast<clang::VarDecl>(
                             DS->getSingleDecl())) &&
                        V->getInit())
                        A = V->getInit()->getIntegerConstantExpr(Ctx);
            }
            if (!V || !A)
                return std::nullopt;
            const auto* C =
                llvm::dyn_cast_or_null<clang::BinaryOperator>(F->getCond());
            if (!C || varOf(C->getLHS()) != V)
                return std::nullopt;
            std::optional<llvm::APSInt> B =
                C->getRHS()->getIntegerConstantExpr(Ctx);
            if (!B)
                return std::nullopt;
            double step = 0;
            if (const auto* U =
                    llvm::dyn_cast_or_null<clang::UnaryOperator>(F->getInc()))
            {
                if (U->isIncrementOp())
                    step = 1;
                else if (U->isDecrementOp())
                    step = -1;
            }
            else if (const auto* CA =
                         llvm::dyn_cast_or_null<clang::CompoundAssignOperator>(
                             F->getInc()))
            {
                if (auto s = CA->getRHS()->getIntegerConstantExpr(Ctx))
                {
                    double const v = double(s->getExtValue());
                    step = CA->getOpcode() == clang::BO_AddAssign ? v :
                        CA->getOpcode() == clang::BO_SubAssign    ? -v :
                                                                    0;
                }
            }
            if (step == 0)
                return std::nullopt;
            double const a = double(A->getExtValue()),
                         b = double(B->getExtValue());
            double span = 0;
            switch (C->getOpcode())
            {
            case clang::BO_LT:
            case clang::BO_NE:
            case clang::BO_GT:
                span = b - a;
                break;
            case clang::BO_LE:
            case clang::BO_GE:
                span = b - a + (step > 0 ? 1 : -1);
                break;
            default:
                return std::nullopt;
            }
            double const t = std::ceil(span / step);
            return t > 0 ? t : 0;
        }

        // ---------------------------------------------------------- one loop
        Loop enter(
            const clang::Stmt* L, const clang::Stmt* Body, const VarSet& ind)
        {
            Loop lp;
            lp.ind = ind;
            VarSet triv, other;
            writes(L, triv, other);
            VarSet const inside = declaredIn(Body);
            VarSet const rd = reads(L);
            for (const clang::VarDecl* V : other)
                if (!ind.count(V) && !inside.count(V) && rd.count(V) &&
                    !V->getType()->isArrayType() &&
                    V->getType()->isScalarType() && !LocalArrays.count(V))
                    lp.chain.insert(V);
            grow(Body, lp.chain);
            lp.indT = ind;
            grow(Body, lp.indT);
            return lp;
        }

        // Bounds of an inner loop: do they depend on data or on the item?
        void bounds(const clang::Stmt* L, const clang::Stmt* Start,
            const clang::Stmt* Cond, const VarSet& ind)
        {
            VarSet triv, other;
            writes(L, triv, other);
            VarSet moving;    // written in the loop, not as a counter
            for (const clang::VarDecl* V : other)
                if (!ind.count(V))
                    moving.insert(V);
            for (const clang::Stmt* B : {Start, Cond})
            {
                if (!B)
                    continue;
                if (containsMem(B) || refsAny(B, moving))
                    R.flags |= kUnevenData;
                else if (refsAny(B, ItemTaint))
                    R.flags |= kUnevenItem;
            }
        }

        // Does loop L (counters/derived indT) re-sweep addresses an inner loop moves?
        void reuse(const clang::Stmt* Body, const VarSet& indT)
        {
            forEach(Body, [&](const clang::Stmt* X) {
                const clang::Stmt* InnerBody = nullptr;
                VarSet innerInd;
                if (const auto* F = llvm::dyn_cast<clang::ForStmt>(X))
                {
                    InnerBody = F->getBody();
                    innerInd = inductionVars(F);
                }
                else if (const auto* W = llvm::dyn_cast<clang::WhileStmt>(X))
                {
                    InnerBody = W->getBody();
                    VarSet o;
                    writes(W, innerInd, o);
                }
                if (!InnerBody)
                    return;
                grow(InnerBody, innerInd);
                forEach(InnerBody, [&](const clang::Stmt* Y) {
                    if (const auto* E = llvm::dyn_cast<clang::Expr>(Y))
                        if (memAccess(E) && refsAny(E, innerInd) &&
                            !refsAny(E, indT))
                            R.flags |= kReuse;
                });
            });
        }

        // ---------------------------------------------------------- counting
        void flop(const clang::Stmt* Op, double w, double mult)
        {
            R.flops += w * mult;
            if (!Stack.empty() && refsAny(Op, Stack.back().chain))
                R.chainFlops += w * mult;
        }

        static bool isFloat(const clang::Expr* E)
        {
            return E && E->getType()->isRealFloatingType();
        }

        // The same address written twice in one iteration (bk[j] in four
        // statements) is one load for the compiler: count it once.
        bool firstTime(const clang::Expr* E, int which)
        {
            llvm::FoldingSetNodeID ID;
            E->Profile(ID, Ctx, /*Canonical=*/true);
            std::set<llvm::FoldingSetNodeID>& seen =
                Stack.empty() ? TopSeen[which] : Stack.back().seen[which];
            return seen.insert(ID).second;
        }

        void access(const clang::Expr* E, double size, double mult, bool load,
            bool store)
        {
            bool const newLoad = load && firstTime(E, 0);
            if (newLoad)
                R.loadBytes += size * mult;
            if (store && firstTime(E, 1))
                R.storeBytes += size * mult;
            // address parts: anything loaded there is a load, and makes this indirect
            const clang::Expr *Idx = nullptr, *Base = nullptr;
            E = E->IgnoreParens();
            if (const auto* A = llvm::dyn_cast<clang::ArraySubscriptExpr>(E))
            {
                Base = A->getBase();
                Idx = A->getIdx();
            }
            else if (const auto* O =
                         llvm::dyn_cast<clang::CXXOperatorCallExpr>(E))
            {
                Base = O->getArg(0);
                Idx = O->getNumArgs() > 1 ? O->getArg(1) : nullptr;
            }
            else if (const auto* U = llvm::dyn_cast<clang::UnaryOperator>(E))
            {
                Idx = U->getSubExpr();
            }
            if (Idx && newLoad && containsMem(Idx))
                R.indirectBytes += size * mult;
            count(Base, mult);
            count(Idx, mult);
        }

        // The left side of an assignment: a store (and a load for x += ...).
        void lhs(const clang::Expr* E, double mult, bool alsoLoad)
        {
            if (auto sz = memAccess(E))
                access(E, *sz, mult, alsoLoad, true);
            else
                count(E, mult);
        }

        double mathCost(const clang::FunctionDecl* FD) const
        {
            if (!FD || !FD->getIdentifier())
                return -1;
            llvm::StringRef N = FD->getName();
            for (llvm::StringRef s :
                {"fabs", "abs", "fmin", "fmax", "min", "max", "copysign"})
                if (N == s)
                    return 1;
            if (N == "fma")
                return 2;
            if (N == "sqrt" || N == "sqrtf")
                return 4;
            for (llvm::StringRef s : {"exp", "log", "sin", "cos", "tan", "pow",
                     "atan2", "exp2", "log2", "tanh", "erf", "cbrt"})
                if (N == s || N == (s.str() + "f"))
                    return 8;
            return -1;
        }

        void call(const clang::CallExpr* CE, double mult)
        {
            for (const clang::Expr* A : CE->arguments())
                count(A, mult);
            const clang::FunctionDecl* FD = CE->getDirectCallee();
            double const m = mathCost(FD);
            if (m >= 0)
            {
                if (isFloat(CE))
                    flop(CE, m, mult);
                return;
            }
            if (FD && FD->isInStdNamespace())
                return;    // the standard library: vector::data(), std::min, ... cost nothing here
            const clang::FunctionDecl* Def = nullptr;
            if (FD && FD->hasBody(Def) && InlineDepth < kMaxInline &&
                !InStack.count(Def))
            {
                ++InlineDepth;
                InStack.insert(Def);
                count(Def->getBody(), mult);
                InStack.erase(Def);
                --InlineDepth;
                return;
            }
            if (FD && FD->isConstexpr())
                return;    // std::min on integers, size(), ...
            R.flags |= kOpaqueCall;
        }

        void loopBody(const clang::Stmt* L, const clang::Stmt* Body,
            const clang::Stmt* Cond, const clang::Stmt* Inc, const VarSet& ind,
            double per)
        {
            Stack.push_back(enter(L, Body, ind));
            reuse(Body, Stack.back().indT);
            count(Body, per);
            count(Cond, per);
            count(Inc, per);
            Stack.pop_back();
        }

        void count(const clang::Stmt* S, double mult)
        {
            using namespace clang;
            if (!S)
                return;
            if (const auto* F = dyn_cast<ForStmt>(S))
            {
                count(F->getInit(), mult);
                std::optional<double> t = constTrip(F);
                if (!t)
                    R.flags |= kTripGuessed;
                VarSet const ind = inductionVars(F);
                const Stmt* Start = nullptr;
                if (const auto* DS = dyn_cast_or_null<DeclStmt>(F->getInit()))
                    if (DS->isSingleDecl())
                        if (const auto* V =
                                dyn_cast<VarDecl>(DS->getSingleDecl()))
                            Start = V->getInit();
                bounds(F, Start, F->getCond(), ind);
                loopBody(F, F->getBody(), F->getCond(), F->getInc(), ind,
                    mult * t.value_or(kGuess));
                return;
            }
            if (const auto* W = dyn_cast<WhileStmt>(S))
            {
                R.flags |= kTripGuessed;
                VarSet ind, other;
                writes(W->getBody(), ind, other);
                bounds(W, nullptr, W->getCond(), ind);
                loopBody(
                    W, W->getBody(), W->getCond(), nullptr, ind, mult * kGuess);
                return;
            }
            if (const auto* D = dyn_cast<DoStmt>(S))
            {
                R.flags |= kTripGuessed;
                VarSet ind, other;
                writes(D->getBody(), ind, other);
                bounds(D, nullptr, D->getCond(), ind);
                loopBody(
                    D, D->getBody(), D->getCond(), nullptr, ind, mult * kGuess);
                return;
            }
            if (const auto* RF = dyn_cast<CXXForRangeStmt>(S))
            {
                double t = kGuess;
                const VarDecl* Range = varOf(RF->getRangeInit());
                if (Range)
                    if (const auto* AT =
                            Ctx.getAsConstantArrayType(Range->getType()))
                        t = double(AT->getSize().getZExtValue());
                if (t == kGuess)
                    R.flags |= kTripGuessed;
                VarSet ind;
                if (RF->getLoopVariable())
                    ind.insert(RF->getLoopVariable());
                loopBody(RF, RF->getBody(), nullptr, nullptr, ind, mult * t);
                return;
            }
            if (const auto* I = dyn_cast<IfStmt>(S))
            {
                count(I->getCond(), mult);
                // both branches, half each: we do not know which runs
                count(I->getThen(), mult * (I->getElse() ? 0.5 : 1.0));
                count(I->getElse(), mult * 0.5);
                return;
            }
            if (isa<LambdaExpr>(S) || isa<GCCAsmStmt>(S))
                return;
            if (const auto* CA = dyn_cast<CompoundAssignOperator>(S))
            {
                lhs(CA->getLHS(), mult, true);
                count(CA->getRHS(), mult);
                if (isFloat(CA->getLHS()))
                {
                    BinaryOperatorKind const op = CA->getOpcode();
                    flop(CA, op == BO_DivAssign ? 4 : 1, mult);
                }
                return;
            }
            if (const auto* B = dyn_cast<BinaryOperator>(S))
            {
                if (B->getOpcode() == BO_Assign)
                {
                    lhs(B->getLHS(), mult, false);
                    count(B->getRHS(), mult);
                    return;
                }
                count(B->getLHS(), mult);
                count(B->getRHS(), mult);
                if (B->isAdditiveOp() || B->isMultiplicativeOp())
                    if (isFloat(B))
                        flop(B, B->getOpcode() == BO_Div ? 4 : 1, mult);
                return;
            }
            if (const auto* U = dyn_cast<UnaryOperator>(S))
            {
                if (U->isIncrementDecrementOp())
                {
                    lhs(U->getSubExpr(), mult, true);
                    if (isFloat(U))
                        flop(U, 1, mult);
                    return;
                }
                if (U->getOpcode() == UO_Deref)
                {
                    if (auto sz = memAccess(U))
                    {
                        access(U, *sz, mult, true, false);
                        return;
                    }
                }
                count(U->getSubExpr(), mult);
                return;
            }
            if (const auto* E = dyn_cast<Expr>(S))
            {
                if (auto sz = memAccess(E))
                {
                    access(E, *sz, mult, true, false);
                    return;
                }
            }
            if (const auto* CE = dyn_cast<CallExpr>(S))
            {
                if (const auto* MC = dyn_cast<CXXMemberCallExpr>(CE))
                    count(MC->getImplicitObjectArgument(), mult);
                call(CE, mult);
                return;
            }
            for (const Stmt* C : S->children())
                count(C, mult);
        }

        void classify()
        {
            double const bytes = R.loadBytes + R.storeBytes;
            if (R.loadBytes > 0 && R.indirectBytes >= 0.1 * R.loadBytes)
            {
                R.kind = Kind::gather;
                R.why = "loads through an index";
            }
            else if (R.flops > 0 && R.chainFraction() >= 0.5 &&
                (bytes <= 0 || R.intensity() >= kChainMinIntensity))
            {
                // a chain only limits the loop if it does enough work per
                // byte; a sum over a big array (s += t[i]) is a chain too, but it
                // waits for memory, not for its own results
                R.kind = Kind::latency;
                R.why = "most flops on a loop-carried chain";
            }
            else if (bytes <= 0 || R.intensity() >= 0.5)
            {
                R.kind = Kind::compute;
                R.why = "many flops per byte";
            }
            else if (R.loadBytes <= 0)
            {
                R.kind = Kind::store;
                R.why = "stores, no loads";
            }
            else if (R.flags & kReuse)
            {
                R.kind = Kind::cache;
                R.why = "a loop re-sweeps the same data";
            }
            else
            {
                R.kind = Kind::stream;
                R.why = "few flops per byte, one pass";
            }
        }
    };

}    // namespace chalpx
