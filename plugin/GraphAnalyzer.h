//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The earlier job for the plugin. A function marked
// CHALPX_STEP("name") runs loops through a step_runner, with ordinary
// statements in between (include/chalpx/steps.hpp):
//   R.loop("diffuse", w.rows, diffuse_items, w.T, w.Tn);
//   R.loop("react",   w.rows, react_items,   w.T, w.C, w.Cn);
//   std::swap(w.T.v, w.Tn.v);
//   R.end();
// For every loop call it decides which EARLIER loop calls it must wait for,
// and for every statement which loop calls must be finished before it. It
// says "independent" only when it can PROVE it from the source.
// 1. Data. Every data argument is a PATH: a variable, or a chain of members
//    of a variable (w.T, s.A.val). The item function's parameter says what
//    the loop does with it: `T const&` = reads, `T&` = writes.
// 2. Two paths are the SAME data if they start at the same variable and one
//    is a prefix of the other (w and w.T; w.T and w.T). Different members of
//    one object (w.T, w.Tn) are different data.
// 3. Two paths from different variables MAY ALIAS if both could refer to the
//    same object: two references (or a reference and a global) whose types
//    are the same, derived from each other, or one CONTAINS the other (a
//    member, an array element or a std::vector element of that type). Two
//    local objects of the step, or a local and a reference parameter, are
//    never the same object.
// 4. Loop call i waits for loop call k < i if they touch the same data and
//    at least one writes it:  RAW (i reads what k writes), WAR (i writes what
//    k reads), WAW (both write). If they only MAY alias, the edge is marked
//    "alias": the runtime compares the real addresses (exact, since the
//    types own their memory, rule 5).
// 5. A loop whose item function touches a global or static variable, calls
//    code the plugin cannot see, or gets a data type that does not own its
//    memory (pointer or reference members) waits for every earlier loop and
//    every later loop waits for it ("shared state").
// 6. A statement between loops: the plugin collects the paths it reads and
//    writes (assignments, ++/--, non-const reference arguments and non-const
//    member calls write; everything else reads; a new local variable is
//    written). Every earlier loop call that conflicts with it (as in 4, with
//    "may alias" counted as a conflict) must be done before it runs: its bit
//    goes into `flush` of the loop call right before the statement. A
//    statement the plugin cannot read (a call it cannot see, a lambda, a
//    pointer) flushes everything. The size expression of a loop call is read
//    at the call, like a statement just before it.
// 7. The step must be straight-line: no loop call inside an if, a for, a
//    lambda, ...; R.end() as the last statement; at most 32 loop calls. If
//    not, the whole step is marked opaque (run exactly as written).

#pragma once

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace chalpx {

    // Must match chalpx::edge_why (include/chalpx/steps.hpp).
    enum class Why : unsigned
    {
        none = 0,
        raw,
        war,
        waw,
        alias,
        shared,
        opaque
    };

    inline const char* whyName(Why w)
    {
        switch (w)
        {
        case Why::none:
            return "independent";
        case Why::raw:
            return "RAW";
        case Why::war:
            return "WAR";
        case Why::waw:
            return "WAW";
        case Why::alias:
            return "may alias";
        case Why::shared:
            return "shared state";
        case Why::opaque:
            return "opaque step";
        }
        return "?";
    }

    // Must match chalpx::graph_flags.
    enum GraphFlags : unsigned
    {
        kGraphOpaque = 1,
        kGraphLast = 2,
        kGraphNameOdd = 4
    };

    struct NodeOut
    {
        std::string loop;    // CHALPX_LOOP name ("?" if unreadable)
        unsigned index = 0;
        unsigned deps = 0, alias = 0, flush = 0, writes = 0, nargs = 0,
                 flags = 0;
        Why why[32] = {};
        std::string note;    // for the remark
    };

    struct StepOut
    {
        std::vector<NodeOut> nodes;
        bool opaque = false;
        std::string problem;    // why it is opaque
    };

    class GraphAnalyzer
    {
    public:
        // loops: every CHALPX_LOOP function of the file, canonical decl -> name
        GraphAnalyzer(clang::ASTContext& C,
            std::map<const clang::FunctionDecl*, std::string> Loops)
          : Ctx(C)
          , Loops(std::move(Loops))
        {
        }

        StepOut analyze(const clang::FunctionDecl* Step)
        {
            StepOut out;
            Runner = nullptr;
            if (Step->getNumParams() >= 1)
                Runner = Step->getParamDecl(0);
            const auto* Body =
                llvm::dyn_cast_or_null<clang::CompoundStmt>(Step->getBody());
            if (!Body || !Runner)
            {
                out.opaque = true;
                out.problem = "no body or no step_runner parameter";
                return out;
            }
            std::vector<Call> calls;
            std::vector<unsigned> flush;    // per loop call
            bool ended = false;
            unsigned si = 0, nstmt = unsigned(Body->size());
            auto conflictsWithStmt = [&](const Access& acc, bool everything) {
                unsigned m = 0;
                for (std::size_t k = 0; k != calls.size(); ++k)
                {
                    if (everything || !calls[k].selfContained)
                    {
                        m |= 1u << k;
                        continue;
                    }
                    for (std::size_t a = 0; a != calls[k].args.size(); ++a)
                    {
                        bool const wk = calls[k].args[a].write;
                        for (const auto& p : acc.paths)
                        {
                            if (!(wk || p.write))
                                continue;
                            if (overlap(calls[k].args[a].path, p.path) !=
                                Ov::none)
                                m |= 1u << k;
                        }
                    }
                }
                return m;
            };
            for (const clang::Stmt* S : Body->body())
            {
                ++si;
                if (ended)
                {
                    out.opaque = true;
                    out.problem = "a statement after R.end()";
                    break;
                }
                if (const auto* MC = runnerCall(S))
                {
                    std::string const m =
                        MC->getMethodDecl()->getNameAsString();
                    if (m == "end")
                    {
                        ended = true;
                        if (si != nstmt)
                        {
                            out.opaque = true;
                            out.problem = "R.end() is not the last statement";
                            break;
                        }
                        continue;
                    }
                    if (m != "loop")
                    {
                        out.opaque = true;
                        out.problem = "R." + m + "() is not a loop call";
                        break;
                    }
                    Call c = readCall(MC);
                    if (!c.readable)
                    {
                        out.opaque = true;
                        out.problem = c.problem;
                        break;
                    }
                    // the size expression is read at the call
                    if (!calls.empty())
                    {
                        unsigned const f =
                            conflictsWithStmt(c.sizeReads, c.sizeReads.opaque);
                        flush.back() |= f;
                    }
                    if (calls.size() == 32)
                    {
                        out.opaque = true;
                        out.problem = "more than 32 loop calls";
                        break;
                    }
                    calls.push_back(std::move(c));
                    flush.push_back(0);
                    continue;
                }
                // an ordinary statement
                if (mentionsRunner(S))
                {
                    out.opaque = true;
                    out.problem =
                        "the step_runner is used inside a statement (a loop call in an if, a for, ...)";
                    break;
                }
                Access acc = scanStmt(S);
                if (!calls.empty())
                    flush.back() |= conflictsWithStmt(acc, acc.opaque);
            }
            if (!out.opaque && !ended)
            {
                out.opaque = true;
                out.problem = "no R.end() at the end";
            }
            unsigned const n = unsigned(calls.size());
            for (unsigned i = 0; i != n; ++i)
            {
                NodeOut x;
                x.index = i;
                x.loop = calls[i].loop.empty() ? "?" : calls[i].loop;
                x.nargs = unsigned(calls[i].args.size());
                for (unsigned a = 0; a != x.nargs; ++a)
                    if (calls[i].args[a].write)
                        x.writes |= 1u << a;
                if (calls[i].nameOdd)
                    x.flags |= kGraphNameOdd;
                if (out.opaque)
                {
                    x.flags |= kGraphOpaque;
                    for (unsigned k = 0; k != i; ++k)
                    {
                        x.deps |= 1u << k;
                        x.why[k] = Why::opaque;
                    }
                    x.flush =
                        i >= 31 ? ~0u : (1u << (i + 1)) - 1;    // everything
                    x.note = out.problem;
                }
                else
                {
                    x.flush = flush[i];
                    for (unsigned k = 0; k != i; ++k)
                    {
                        Why w = edge(calls[k], calls[i]);
                        x.why[k] = w;
                        if (w != Why::none)
                            x.deps |= 1u << k;
                        if (w == Why::alias)
                            x.alias |= 1u << k;
                    }
                    if (!calls[i].selfContained)
                        x.note = calls[i].problem;
                }
                if (i + 1 == n)
                    x.flags |= kGraphLast;
                out.nodes.push_back(x);
            }
            return out;
        }

    private:
        // ------------------------------------------------------------ paths
        struct Path
        {
            const clang::VarDecl* root = nullptr;
            std::vector<const clang::FieldDecl*> fields;
            clang::QualType type;    // the type of the object the path names
            std::string text;
        };
        struct PathUse
        {
            Path path;
            bool write = false;
        };
        struct Access
        {
            std::vector<PathUse> paths;
            bool opaque = false;
            std::string why;
        };

        static const clang::Expr* strip(const clang::Expr* E)
        {
            while (true)
            {
                const clang::Expr* X = E->IgnoreParenImpCasts();
                if (const auto* M =
                        llvm::dyn_cast<clang::MaterializeTemporaryExpr>(X))
                    X = M->getSubExpr();
                if (const auto* F = llvm::dyn_cast<clang::FullExpr>(X))
                    X = F->getSubExpr();
                if (X == E)
                    return X;
                E = X;
            }
        }

        // a variable or a chain of members of a variable (w.T, s.A.val)
        static std::optional<Path> pathOf(const clang::Expr* E)
        {
            E = strip(E);
            if (const auto* DR = llvm::dyn_cast<clang::DeclRefExpr>(E))
            {
                const auto* V = llvm::dyn_cast<clang::VarDecl>(DR->getDecl());
                if (!V)
                    return std::nullopt;
                Path p;
                p.root = V->getCanonicalDecl();
                p.type = V->getType().getNonReferenceType();
                p.text = V->getNameAsString();
                return p;
            }
            if (const auto* ME = llvm::dyn_cast<clang::MemberExpr>(E))
            {
                const auto* FD =
                    llvm::dyn_cast<clang::FieldDecl>(ME->getMemberDecl());
                if (!FD || ME->isArrow())
                    return std::nullopt;
                auto base = pathOf(ME->getBase());
                if (!base)
                    return std::nullopt;
                base->fields.push_back(FD);
                base->type = FD->getType().getNonReferenceType();
                base->text += "." + FD->getNameAsString();
                if (FD->getType()->isReferenceType() ||
                    FD->getType()->isPointerType())
                    return std::
                        nullopt;    // a member that refers elsewhere: not a path
                return base;
            }
            // an element of an array member or variable (x.w[i]): the whole array,
            // whatever i is (two elements of one array count as the same data)
            if (const auto* AS = llvm::dyn_cast<clang::ArraySubscriptExpr>(E))
            {
                const clang::Expr* B = strip(AS->getBase());
                if (!B->getType()->isConstantArrayType() &&
                    !B->getType()->isArrayType())
                    return std::
                        nullopt;    // a pointer: the element could be anywhere
                auto base = pathOf(B);
                if (!base)
                    return std::nullopt;
                base->type = AS->getType().getNonReferenceType();
                base->text += "[]";
                return base;
            }
            return std::nullopt;
        }

        enum class Ov
        {
            none,
            same,
            may
        };

        static bool localObject(const clang::VarDecl* V)
        {
            return !llvm::isa<clang::ParmVarDecl>(V) && V->hasLocalStorage() &&
                !V->getType()->isReferenceType() &&
                !V->getType()->isPointerType();
        }
        static bool valueParam(const clang::VarDecl* V)
        {
            return llvm::isa<clang::ParmVarDecl>(V) &&
                !V->getType()->isReferenceType() &&
                !V->getType()->isPointerType();
        }

        static const clang::CXXRecordDecl* recordOf(clang::QualType T)
        {
            T = T.getCanonicalType().getNonReferenceType();
            const auto* RD = T->getAsCXXRecordDecl();
            return RD ? RD->getCanonicalDecl() : nullptr;
        }

        // does an object of type A hold (as a member, array element or vector
        // element, at any depth) an object of type B?
        static bool contains(
            clang::QualType A, clang::QualType B, int depth = 0)
        {
            if (depth > 5)
                return true;    // too deep to tell: say yes
            A = A.getCanonicalType().getNonReferenceType().getUnqualifiedType();
            B = B.getCanonicalType().getNonReferenceType().getUnqualifiedType();
            if (const auto* AT =
                    llvm::dyn_cast<clang::ConstantArrayType>(A.getTypePtr()))
                return sameish(AT->getElementType(), B) ||
                    contains(AT->getElementType(), B, depth + 1);
            const auto* RD = A->getAsCXXRecordDecl();
            if (!RD || !RD->hasDefinition())
                return false;
            if (RD->getQualifiedNameAsString() == "std::vector")
            {
                if (const auto* S =
                        llvm::dyn_cast<clang::ClassTemplateSpecializationDecl>(
                            RD))
                    if (S->getTemplateArgs().size() >= 1)
                    {
                        clang::QualType E = S->getTemplateArgs()[0].getAsType();
                        return sameish(E, B) || contains(E, B, depth + 1);
                    }
                return false;
            }
            for (const clang::FieldDecl* F : RD->fields())
                if (sameish(F->getType(), B) ||
                    contains(F->getType(), B, depth + 1))
                    return true;
            return false;
        }

        // the same type, or one derived from the other
        static bool sameish(clang::QualType A, clang::QualType B)
        {
            A = A.getCanonicalType().getNonReferenceType().getUnqualifiedType();
            B = B.getCanonicalType().getNonReferenceType().getUnqualifiedType();
            if (A == B)
                return true;
            const clang::CXXRecordDecl *RA = recordOf(A), *RB = recordOf(B);
            if (RA && RB && RA->hasDefinition() && RB->hasDefinition())
                return RA->isDerivedFrom(RB) || RB->isDerivedFrom(RA);
            return false;
        }

        static Ov overlap(const Path& a, const Path& b)
        {
            if (a.root == b.root)
            {
                std::size_t const n =
                    std::min(a.fields.size(), b.fields.size());
                for (std::size_t i = 0; i != n; ++i)
                    if (a.fields[i] != b.fields[i])
                        return Ov::none;    // different members of one object
                return Ov::same;
            }
            // different variables: could they name the same object?
            bool const la = localObject(a.root) || valueParam(a.root),
                       lb = localObject(b.root) || valueParam(b.root);
            if (la || lb)
                return Ov::
                    none;    // a step-local object is not reachable through anything else
            // both the whole objects (the variables' types) and the parts the
            // paths name must be able to hold one another: c.w[0] (a double in a
            // vb) is not in a va, although a va's vector holds doubles
            auto related = [](clang::QualType x, clang::QualType y) {
                return sameish(x, y) || contains(x, y) || contains(y, x);
            };
            clang::QualType const ra = a.root->getType().getNonReferenceType(),
                                  rb = b.root->getType().getNonReferenceType();
            if (related(ra, rb) && related(a.type, b.type))
                return Ov::may;
            return Ov::none;
        }

        // ------------------------------------------------------------ loop calls
        struct Arg
        {
            Path path;
            bool write = false;
        };
        struct Call
        {
            std::string loop;
            std::vector<Arg> args;
            Access sizeReads;
            bool readable = false, selfContained = false, nameOdd = false;
            std::string problem;
        };

        // R.something(...) as a whole statement
        const clang::CXXMemberCallExpr* runnerCall(const clang::Stmt* S) const
        {
            const auto* E = llvm::dyn_cast<clang::Expr>(S);
            if (!E)
                return nullptr;
            const auto* MC = llvm::dyn_cast<clang::CXXMemberCallExpr>(strip(E));
            if (!MC || !MC->getMethodDecl())
                return nullptr;
            const clang::Expr* Obj = MC->getImplicitObjectArgument();
            if (!Obj)
                return nullptr;
            const auto* DR = llvm::dyn_cast<clang::DeclRefExpr>(strip(Obj));
            if (!DR || DR->getDecl() != Runner)
                return nullptr;
            return MC;
        }

        bool mentionsRunner(const clang::Stmt* S) const
        {
            if (!S)
                return false;
            if (const auto* DR = llvm::dyn_cast<clang::DeclRefExpr>(S))
                if (DR->getDecl() == Runner)
                    return true;
            for (const clang::Stmt* C : S->children())
                if (mentionsRunner(C))
                    return true;
            return false;
        }

        Call readCall(const clang::CXXMemberCallExpr* MC)
        {
            Call c;
            if (MC->getNumArgs() < 3)
            {
                c.problem = "R.loop needs (name, n, function, data...)";
                return c;
            }
            const auto* SL =
                llvm::dyn_cast<clang::StringLiteral>(strip(MC->getArg(0)));
            std::string const given = SL ? SL->getString().str() : "";
            c.sizeReads = scanExpr(MC->getArg(1));
            // the item function
            const clang::Expr* FE = strip(MC->getArg(2));
            if (const auto* U = llvm::dyn_cast<clang::UnaryOperator>(FE))
                if (U->getOpcode() == clang::UO_AddrOf)
                    FE = strip(U->getSubExpr());
            const auto* FR = llvm::dyn_cast<clang::DeclRefExpr>(FE);
            const auto* F = FR ?
                llvm::dyn_cast<clang::FunctionDecl>(FR->getDecl()) :
                nullptr;
            auto it = F ? Loops.find(F->getCanonicalDecl()) : Loops.end();
            if (it == Loops.end())
            {
                c.problem =
                    "the function given to R.loop is not a CHALPX_LOOP function of this file";
                return c;
            }
            c.loop = it->second;
            c.nameOdd = given != c.loop;
            if (c.nameOdd)
            {
                c.problem = "R.loop(\"" + given +
                    "\", ...) names a function marked CHALPX_LOOP(\"" + c.loop +
                    "\")";
                return c;
            }
            const clang::FunctionDecl* Def = F;
            F->hasBody(Def);
            unsigned const nd = MC->getNumArgs() - 3;
            if (Def->getNumParams() != nd + 2)
            {
                c.problem = "the function takes " +
                    std::to_string(Def->getNumParams()) + " parameters, not " +
                    std::to_string(nd) + " data + (b, e)";
                return c;
            }
            for (unsigned a = 0; a != nd; ++a)
            {
                auto p = pathOf(MC->getArg(3 + a));
                if (!p)
                {
                    c.problem = "data argument " + std::to_string(a) +
                        " is not a variable or a member of one";
                    return c;
                }
                clang::QualType PT = Def->getParamDecl(a)->getType();
                if (PT->isPointerType())
                {
                    c.problem =
                        "parameter " + std::to_string(a) + " is a pointer";
                    return c;
                }
                Arg x;
                x.path = *p;
                x.write = PT->isReferenceType() &&
                    !PT.getNonReferenceType().isConstQualified();
                c.args.push_back(x);
            }
            c.readable = true;
            c.selfContained = selfContained(Def, c.problem);
            return c;
        }

        // ------------------------------------------------------------ statements
        Access scanStmt(const clang::Stmt* S)
        {
            Access a;
            scan(S, false, a);
            return a;
        }
        Access scanExpr(const clang::Expr* E)
        {
            Access a;
            scan(E, false, a);
            return a;
        }

        void opaque(Access& a, std::string why)
        {
            if (!a.opaque)
                a.why = std::move(why);
            a.opaque = true;
        }

        void use(const Path& p, bool write, Access& a)
        {
            a.paths.push_back({p, write});
        }

        void scanArgs(const clang::FunctionDecl* F,
            const clang::Expr* const* args, unsigned n, unsigned first_param,
            Access& a)
        {
            for (unsigned i = 0; i != n; ++i)
            {
                bool w = true;    // unknown: written
                unsigned const pi = i + first_param;
                if (F && pi < F->getNumParams())
                {
                    clang::QualType PT = F->getParamDecl(pi)->getType();
                    w = (PT->isReferenceType() &&
                            !PT.getNonReferenceType().isConstQualified()) ||
                        PT->isPointerType();
                }
                else if (F && F->isVariadic())
                    w = false;
                scan(args[i], w, a);
            }
        }

        bool callOk(const clang::FunctionDecl* F, Access& a)
        {
            if (!F)
            {
                opaque(a, "a call through a pointer");
                return false;
            }
            if (F->getBuiltinID() ||
                llvm::StringRef(F->getQualifiedNameAsString())
                    .starts_with("std::"))
                return true;
            const clang::FunctionDecl* Def = nullptr;
            if (F->hasBody(Def))
            {
                Touch t;
                t.TraverseStmt(const_cast<clang::Stmt*>(Def->getBody()));
                if (t.problem.empty())
                    return true;
                opaque(a,
                    "calls '" + F->getNameAsString() + "', which " + t.problem);
                return false;
            }
            opaque(a,
                "calls '" + F->getNameAsString() +
                    "', which the plugin cannot see");
            return false;
        }

        void scan(const clang::Stmt* S, bool write, Access& a)
        {
            if (!S)
                return;
            if (const auto* E = llvm::dyn_cast<clang::Expr>(S))
            {
                if (auto p = pathOf(E))
                {
                    use(*p, write, a);
                    return;
                }
                E = strip(E);
                S = E;
            }
            if (llvm::isa<clang::LambdaExpr>(S))
            {
                opaque(a, "a lambda");
                return;
            }
            if (const auto* DR = llvm::dyn_cast<clang::DeclRefExpr>(S))
            {
                if (!llvm::isa<clang::FunctionDecl>(DR->getDecl()) &&
                    !llvm::isa<clang::EnumConstantDecl>(DR->getDecl()))
                    opaque(a,
                        "uses '" + DR->getDecl()->getNameAsString() +
                            "' in a way the plugin cannot follow");
                return;
            }
            if (const auto* ME = llvm::dyn_cast<clang::MemberExpr>(S))
            {
                if (ME->isArrow())
                {
                    opaque(a, "goes through a pointer (->)");
                    return;
                }
                // a method name (w.v.size): the object, read
                scan(ME->getBase(), write, a);
                return;
            }
            if (const auto* BO = llvm::dyn_cast<clang::BinaryOperator>(S))
            {
                if (BO->isAssignmentOp())
                {    // = and op=
                    scan(BO->getLHS(), true, a);
                    scan(BO->getRHS(), false, a);
                    return;
                }
                scan(BO->getLHS(), false, a);
                scan(BO->getRHS(), false, a);
                return;
            }
            if (const auto* UO = llvm::dyn_cast<clang::UnaryOperator>(S))
            {
                if (UO->isIncrementDecrementOp() ||
                    UO->getOpcode() == clang::UO_AddrOf)
                {
                    scan(UO->getSubExpr(), true, a);
                    return;
                }
                if (UO->getOpcode() == clang::UO_Deref)
                {
                    opaque(a, "dereferences a pointer");
                    return;
                }
                scan(UO->getSubExpr(), false, a);
                return;
            }
            if (const auto* OC = llvm::dyn_cast<clang::CXXOperatorCallExpr>(S))
            {
                const auto* F = OC->getDirectCallee();
                if (!callOk(F, a))
                    return;
                if (const auto* M = llvm::dyn_cast<clang::CXXMethodDecl>(F))
                {
                    // arg 0 is the object
                    if (OC->getNumArgs() >= 1)
                        scan(OC->getArg(0), !M->isConst(), a);
                    if (OC->getNumArgs() >= 2)
                        scanArgs(
                            F, OC->getArgs() + 1, OC->getNumArgs() - 1, 0, a);
                }
                else
                    scanArgs(F, OC->getArgs(), OC->getNumArgs(), 0, a);
                return;
            }
            if (const auto* MC = llvm::dyn_cast<clang::CXXMemberCallExpr>(S))
            {
                const clang::CXXMethodDecl* M = MC->getMethodDecl();
                if (!callOk(M, a))
                    return;
                scan(MC->getImplicitObjectArgument(), M && !M->isConst(), a);
                scanArgs(M, MC->getArgs(), MC->getNumArgs(), 0, a);
                return;
            }
            if (const auto* CE = llvm::dyn_cast<clang::CallExpr>(S))
            {
                const clang::FunctionDecl* F = CE->getDirectCallee();
                if (!callOk(F, a))
                    return;
                scanArgs(F, CE->getArgs(), CE->getNumArgs(), 0, a);
                return;
            }
            if (const auto* CC = llvm::dyn_cast<clang::CXXConstructExpr>(S))
            {
                const clang::CXXConstructorDecl* F = CC->getConstructor();
                if (!F || !callOk(F, a))
                    return;
                scanArgs(F, CC->getArgs(), CC->getNumArgs(), 0, a);
                return;
            }
            if (const auto* DS = llvm::dyn_cast<clang::DeclStmt>(S))
            {
                for (const clang::Decl* D : DS->decls())
                    if (const auto* V = llvm::dyn_cast<clang::VarDecl>(D))
                    {
                        Path p;
                        p.root = V->getCanonicalDecl();
                        p.type = V->getType().getNonReferenceType();
                        p.text = V->getNameAsString();
                        if (V->getType()->isReferenceType() ||
                            V->getType()->isPointerType())
                        {
                            opaque(a,
                                "declares a reference or pointer '" + p.text +
                                    "'");
                            return;
                        }
                        use(p, true, a);
                        if (V->getInit())
                            scan(V->getInit(), false, a);
                    }
                return;
            }
            for (const clang::Stmt* C : S->children())
                scan(C, false, a);
        }

        // ------------------------------------------------------------ edges
        Why edge(const Call& K, const Call& I) const
        {
            if (!K.selfContained || !I.selfContained)
                return Why::shared;
            bool hard = false, may = false, wk_any = false, wi_any = false,
                 rk = false, ri = false;
            for (const Arg& x : K.args)
                for (const Arg& y : I.args)
                {
                    if (!(x.write || y.write))
                        continue;
                    Ov const o = overlap(x.path, y.path);
                    if (o == Ov::none)
                        continue;
                    if (o == Ov::may)
                    {
                        may = true;
                        continue;
                    }
                    hard = true;
                    wk_any = wk_any || x.write;
                    wi_any = wi_any || y.write;
                    rk = rk || !x.write;
                    ri = ri || !y.write;
                }
            if (hard)
            {
                if (wk_any && wi_any)
                    return Why::waw;
                return wk_any ? Why::raw : Why::war;
            }
            return may ? Why::alias : Why::none;
        }

        // ---- does an item function touch memory only through its data arguments?
        class Touch : public clang::RecursiveASTVisitor<Touch>
        {
        public:
            std::string problem;
            int depth = 0;
            bool VisitDeclRefExpr(clang::DeclRefExpr* D)
            {
                if (const auto* V =
                        llvm::dyn_cast<clang::VarDecl>(D->getDecl()))
                    if (V->hasGlobalStorage() &&
                        !V->getType().isConstQualified() && problem.empty())
                        problem = "uses the global or static variable '" +
                            V->getNameAsString() + "'";
                return true;
            }
            bool VisitCallExpr(clang::CallExpr* C)
            {
                const clang::FunctionDecl* F = C->getDirectCallee();
                if (!F)
                {
                    if (problem.empty())
                        problem = "calls through a pointer";
                    return true;
                }
                if (F->getBuiltinID() || inStd(F))
                    return true;
                const clang::FunctionDecl* Def = nullptr;
                if (F->hasBody(Def) && depth < 3)
                {
                    Touch t;
                    t.depth = depth + 1;
                    t.TraverseStmt(const_cast<clang::Stmt*>(Def->getBody()));
                    if (!t.problem.empty() && problem.empty())
                        problem = "calls '" + F->getNameAsString() +
                            "', which " + t.problem;
                    return true;
                }
                if (problem.empty())
                    problem = "calls '" + F->getNameAsString() +
                        "', which it cannot see";
                return true;
            }
            static bool inStd(const clang::FunctionDecl* F)
            {
                return llvm::StringRef(F->getQualifiedNameAsString())
                    .starts_with("std::");
            }
        };

        static bool ownsMemory(
            clang::QualType T, std::string& why, int depth = 0)
        {
            T = T.getCanonicalType();
            if (T->isArithmeticType() || T->isEnumeralType() ||
                T->isBooleanType())
                return true;
            if (const auto* A =
                    llvm::dyn_cast<clang::ConstantArrayType>(T.getTypePtr()))
                return ownsMemory(A->getElementType(), why, depth + 1);
            if (T->isPointerType() || T->isReferenceType())
            {
                why = "is a pointer or reference";
                return false;
            }
            if (const auto* RD = T->getAsCXXRecordDecl())
            {
                std::string const n = RD->getQualifiedNameAsString();
                if (n == "std::vector")
                    if (const auto* S = llvm::dyn_cast<
                            clang::ClassTemplateSpecializationDecl>(RD))
                        return S->getTemplateArgs().size() >= 1 &&
                            ownsMemory(S->getTemplateArgs()[0].getAsType(), why,
                                depth + 1);
                if (depth > 4 || !RD->hasDefinition())
                {
                    why = "is of type '" + n +
                        "', which the plugin does not know";
                    return false;
                }
                for (const clang::FieldDecl* F : RD->fields())
                    if (!ownsMemory(F->getType(), why, depth + 1))
                    {
                        if (why.rfind("member '", 0) != 0)
                            why =
                                "member '" + F->getNameAsString() + "' " + why;
                        return false;
                    }
                return true;
            }
            why = "is of a type the plugin does not know";
            return false;
        }

        bool selfContained(const clang::FunctionDecl* F, std::string& problem)
        {
            auto it = Cache.find(F);
            if (it != Cache.end())
            {
                problem = it->second;
                return problem.empty();
            }
            std::string why;
            unsigned const nd =
                F->getNumParams() >= 2 ? F->getNumParams() - 2 : 0;
            for (unsigned a = 0; a != nd && why.empty(); ++a)
            {
                clang::QualType T =
                    F->getParamDecl(a)->getType().getNonReferenceType();
                std::string own;
                if (!ownsMemory(T, own))
                    why = "data argument " + std::to_string(a) + ": " + own;
            }
            if (why.empty() && F->getBody())
            {
                Touch t;
                t.TraverseStmt(const_cast<clang::Stmt*>(F->getBody()));
                if (!t.problem.empty())
                    why = F->getNameAsString() + " " + t.problem;
            }
            Cache[F] = why;
            problem = why;
            return why.empty();
        }

        clang::ASTContext& Ctx;
        std::map<const clang::FunctionDecl*, std::string> Loops;
        std::map<const clang::FunctionDecl*, std::string> Cache;
        const clang::ParmVarDecl* Runner = nullptr;
    };

}    // namespace chalpx
