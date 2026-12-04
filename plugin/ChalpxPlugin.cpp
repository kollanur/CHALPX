//  Copyright (c) 2026 Bharath Kollanur
//
//  SPDX-License-Identifier: BSL-1.0
//  Distributed under the Boost Software License, Version 1.0. (See accompanying
//  file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// The CHALPX Clang plugin.
//
// For every function marked CHALPX_LOOP("name") (an `annotate` attribute,
// see include/chalpx/sites.hpp) it
//   1. analyzes the body with LoopAnalyzer: flops, bytes, indirect loads,
//      dependence chains, reuse, uneven trip counts -> the loop's KIND,
//   2. prints a remark at the function, and
//   3. writes a small C++ file (the "sidecar") with one constant record per
//      loop, placed in the ELF section `chalpx_sites`.
// For every function marked CHALPX_STEP("name") (a time step
// of a program: loop calls through a step_runner with ordinary statements in
// between, include/chalpx/steps.hpp) it works out which loop call must
// wait for which, and which loops a statement needs finished
// (GraphAnalyzer.h), and writes one graph record per loop call into the ELF
// section `chalpx_graph`.
// The sidecar is compiled and linked into the program like any other file,
// so the records end up INSIDE the binary (readelf -x chalpx_sites). No IR
// and no compiler at run time: the runtime reads plain constants.
//   clang++ -std=c++20 -fsyntax-only -Iinclude \
//       -fplugin=./ChalpxPlugin.so -fplugin-arg-chalpx-out=chalpx_sites.cpp \
//       programs/kernels.cpp
// Plugin arguments (-fplugin-arg-chalpx-<arg>):
//   out=<file>   write the sidecar there (otherwise remarks only)
//   quiet        no remarks

#include "LoopAnalyzer.h"
#include "GraphAnalyzer.h"

#include "clang/AST/ASTConsumer.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendPluginRegistry.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace clang;

namespace {

    constexpr llvm::StringLiteral kMarker = "chalpx.loop:";
    constexpr llvm::StringLiteral kStepMarker = "chalpx.step:";

    struct Site
    {
        std::string name, function, file;
        unsigned line = 0;
        chalpx::Result r;
        const FunctionDecl* fd = nullptr;
    };

    struct Step
    {
        std::string name;
        const FunctionDecl* fd = nullptr;
    };

    // C string literal with escapes, cut to fit a char[n] with its terminator.
    std::string lit(std::string s, std::size_t n)
    {
        if (s.size() > n - 1)
            s = s.substr(s.size() - (n - 1));    // keep the end (file names)
        std::string out = "\"";
        for (char c : s)
        {
            if (c == '"' || c == '\\')
                out += '\\';
            out += c;
        }
        return out + "\"";
    }

    class Visitor : public RecursiveASTVisitor<Visitor>
    {
    public:
        Visitor(ASTContext& C, std::vector<Site>& S, std::vector<Step>& St,
            bool Quiet)
          : Ctx(C)
          , Sites(S)
          , Steps(St)
          , Quiet(Quiet)
        {
        }

        bool VisitFunctionDecl(FunctionDecl* FD)
        {
            if (!FD->doesThisDeclarationHaveABody())
                return true;
            for (const AnnotateAttr* A : FD->specific_attrs<AnnotateAttr>())
            {
                llvm::StringRef Ann = A->getAnnotation();
                if (Ann.starts_with(kStepMarker))
                {
                    Steps.push_back(
                        {Ann.drop_front(kStepMarker.size()).str(), FD});
                    continue;
                }
                if (!Ann.starts_with(kMarker))
                    continue;
                Site S;
                S.fd = FD;
                S.name = Ann.drop_front(kMarker.size()).str();
                S.function = FD->getQualifiedNameAsString();
                SourceManager& SM = Ctx.getSourceManager();
                PresumedLoc P =
                    SM.getPresumedLoc(SM.getExpansionLoc(FD->getLocation()));
                if (P.isValid())
                {
                    std::string f = P.getFilename();
                    std::size_t const slash = f.find_last_of('/');
                    S.file =
                        slash == std::string::npos ? f : f.substr(slash + 1);
                    S.line = P.getLine();
                }
                chalpx::LoopAnalyzer LA(Ctx);
                S.r = LA.analyze(FD);
                if (!Quiet)
                {
                    char msg[400];
                    std::snprintf(msg, sizeof msg,
                        "chalpx: loop '%s' is %s (%s): flops %.0f, load B %.0f, store B %.0f, "
                        "indirect B %.0f, chain %.0f%%, flops/B %.3g%s%s%s",
                        S.name.c_str(), chalpx::kindName(S.r.kind),
                        S.r.why.c_str(), S.r.flops, S.r.loadBytes,
                        S.r.storeBytes, S.r.indirectBytes,
                        100 * S.r.chainFraction(), S.r.intensity(),
                        (S.r.flags & chalpx::kUnevenData) ? ", uneven (data)" :
                                                           "",
                        (S.r.flags & chalpx::kUnevenItem) ? ", uneven (item)" :
                                                           "",
                        (S.r.flags & chalpx::kTripGuessed) ?
                            ", some trips guessed" :
                            "");
                    DiagnosticsEngine& D = Ctx.getDiagnostics();
                    unsigned const ID =
                        D.getCustomDiagID(DiagnosticsEngine::Remark, "%0");
                    D.Report(FD->getLocation(), ID) << msg;
                }
                Sites.push_back(std::move(S));
            }
            return true;
        }

    private:
        ASTContext& Ctx;
        std::vector<Site>& Sites;
        std::vector<Step>& Steps;
        bool Quiet;
    };

    class Consumer : public ASTConsumer
    {
    public:
        Consumer(std::string Out, bool Quiet, std::string Main)
          : Out(std::move(Out))
          , Quiet(Quiet)
          , Main(std::move(Main))
        {
        }

        void HandleTranslationUnit(ASTContext& Ctx) override
        {
            std::vector<Site> Sites;
            std::vector<Step> Steps;
            Visitor V(Ctx, Sites, Steps, Quiet);
            // Each top-level declaration on its own (namespaces and extern "C"
            // blocks opened one level): if clang's traversal stops early inside one
            // declaration (it returns false), the rest of the file is still read,
            // and a remark says where it stopped.
            std::function<void(DeclContext*)> walk = [&](DeclContext* DC) {
                for (Decl* D : DC->decls())
                {
                    if (auto* NS = dyn_cast<NamespaceDecl>(D))
                    {
                        walk(NS);
                        continue;
                    }
                    if (auto* LS = dyn_cast<LinkageSpecDecl>(D))
                    {
                        walk(LS);
                        continue;
                    }
                    if (!V.TraverseDecl(D))
                    {
                        std::string what = D->getDeclKindName();
                        if (auto* ND = dyn_cast<NamedDecl>(D))
                            what += " '" + ND->getQualifiedNameAsString() + "'";
                        DiagnosticsEngine& Dg = Ctx.getDiagnostics();
                        unsigned const ID = Dg.getCustomDiagID(
                            DiagnosticsEngine::Warning,
                            "chalpx: clang's AST traversal stopped inside %0; "
                            "the plugin skips the rest of it");
                        Dg.Report(D->getLocation(), ID) << what;
                    }
                }
            };
            walk(Ctx.getTranslationUnitDecl());

            // the steps' graphs, after every loop of the file is known
            std::map<const FunctionDecl*, std::string> Loops;
            for (const Site& S : Sites)
                Loops[S.fd->getCanonicalDecl()] = S.name;
            struct NodeRec
            {
                std::string step;
                chalpx::NodeOut n;
                unsigned count;
            };
            std::vector<NodeRec> Nodes;
            chalpx::GraphAnalyzer GA(Ctx, Loops);
            for (const Step& St : Steps)
            {
                chalpx::StepOut so = GA.analyze(St.fd);
                if (!Quiet)
                {
                    DiagnosticsEngine& D = Ctx.getDiagnostics();
                    unsigned const ID =
                        D.getCustomDiagID(DiagnosticsEngine::Remark, "%0");
                    if (so.opaque)
                        D.Report(St.fd->getLocation(), ID)
                            << ("chalpx: step '" + St.name + "' is opaque (" +
                                   so.problem + "): its loops run as written");
                    for (const chalpx::NodeOut& x : so.nodes)
                    {
                        std::string m = "chalpx: step '" + St.name + "', loop " +
                            std::to_string(x.index) + " '" + x.loop + "'";
                        std::string w;
                        for (unsigned k = 0; k != x.index; ++k)
                            if (x.why[k] != chalpx::Why::none)
                                w += (w.empty() ? "" : ", ") +
                                    std::to_string(k) + " (" +
                                    chalpx::whyName(x.why[k]) + ")";
                        m += w.empty() ? ": waits for nothing" :
                                         ": waits for " + w;
                        if (x.flush)
                            m +=
                                "; statements after it need loops done (mask 0x" +
                                llvm::utohexstr(x.flush) + ")";
                        if (!x.note.empty() && !so.opaque)
                            m += " [" + x.note + "]";
                        D.Report(St.fd->getLocation(), ID) << m;
                    }
                }
                for (const chalpx::NodeOut& x : so.nodes)
                    Nodes.push_back({St.name, x, unsigned(so.nodes.size())});
            }
            if (Out.empty())
                return;
            std::error_code EC;
            llvm::raw_fd_ostream OS(Out, EC);
            if (EC)
            {
                llvm::errs() << "chalpx: cannot write " << Out << ": "
                             << EC.message() << "\n";
                return;
            }
            OS << "// Written by the CHALPX plugin (ChalpxPlugin.so) from " << Main
               << ". Do not edit.\n"
               << "// One record per CHALPX_LOOP, in the ELF section chalpx_sites.\n"
               << "#include <chalpx/sites.hpp>\n\n";
            int k = 0;
            for (const Site& S : Sites)
            {
                char buf[512];
                std::snprintf(buf, sizeof buf,
                    "CHALPX_SITE_RECORD(%d) = {chalpx::site_magic, chalpx::site_version, %s, %s, %s, %u,\n"
                    "    %uu /* %s */, %uu, %#.7gf, %#.7gf, %#.7gf, %#.7gf, %#.7gf, %#.7gf, %#.7gf};\n",
                    k++, lit(S.name, 24).c_str(), lit(S.function, 40).c_str(),
                    lit(S.file, 40).c_str(), S.line, unsigned(S.r.kind),
                    chalpx::kindName(S.r.kind), S.r.flags, S.r.flops,
                    S.r.loadBytes, S.r.storeBytes, S.r.indirectBytes,
                    S.r.chainFlops,
                    S.r.intensity() > 1e8 ? 1e8 : S.r.intensity(),
                    S.r.chainFraction());
                OS << buf;
            }
            if (!Nodes.empty())
                OS << "\n// one record per loop call of a CHALPX_STEP, in the ELF section chalpx_graph.\n"
                   << "// deps bit k: wait for loop call k; alias: deps that the runtime may drop after an address check.\n"
                   << "#include <chalpx/steps.hpp>\n\n";
            k = 0;
            for (const NodeRec& R : Nodes)
            {
                std::string why = "{";
                for (unsigned i = 0; i != 32; ++i)
                    why +=
                        (i ? "," : "") + std::to_string(unsigned(R.n.why[i]));
                why += "}";
                char buf[900];
                std::snprintf(buf, sizeof buf,
                    "CHALPX_GRAPH_RECORD(%d) = {chalpx::graph_magic, chalpx::graph_version, %s, %s, %uu, %uu,\n"
                    "    %#xu, %#xu, %#xu, %#xu, %uu, %uu,\n    %s, {}};\n",
                    k++, lit(R.step, 24).c_str(), lit(R.n.loop, 24).c_str(),
                    R.n.index, R.count, R.n.deps, R.n.alias, R.n.flush,
                    R.n.writes, R.n.nargs, R.n.flags, why.c_str());
                OS << buf;
            }
            if (!Quiet)
                llvm::errs()
                    << "chalpx: wrote " << Sites.size() << " loop record(s) and "
                    << Nodes.size() << " graph record(s) to " << Out << "\n";
        }

    private:
        std::string Out;
        bool Quiet;
        std::string Main;
    };

    class Action : public PluginASTAction
    {
    protected:
        std::unique_ptr<ASTConsumer> CreateASTConsumer(
            CompilerInstance& CI, llvm::StringRef File) override
        {
            return std::make_unique<Consumer>(Out, Quiet, File.str());
        }

        bool ParseArgs(const CompilerInstance&,
            const std::vector<std::string>& Args) override
        {
            for (const std::string& A : Args)
            {
                if (A.rfind("out=", 0) == 0)
                    Out = A.substr(4);
                else if (A == "quiet")
                    Quiet = true;
                else
                    llvm::errs()
                        << "chalpx: unknown plugin argument '" << A << "'\n";
            }
            return true;
        }

        // Run next to whatever clang was asked to do (-fsyntax-only or a compile).
        ActionType getActionType() override
        {
            return AddBeforeMainAction;
        }

    private:
        std::string Out;
        bool Quiet = false;
    };

}    // namespace

static FrontendPluginRegistry::Add<Action> X(
    "chalpx", "CHALPX: loop kinds and loop graphs into the binary");
