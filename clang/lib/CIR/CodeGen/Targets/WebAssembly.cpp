//===- WebAssembly.cpp - WebAssembly-specific CIR CodeGen -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides WebAssembly-specific CIR CodeGen logic.
//
//===----------------------------------------------------------------------===//

#include "ABIInfo.h"
#include "CIRGenModule.h"
#include "TargetInfo.h"
#include "clang/AST/Attr.h"
#include "clang/Basic/DiagnosticFrontend.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

using namespace clang;
using namespace clang::CIRGen;

namespace {

class WebAssemblyABIInfo final : public ABIInfo {
public:
  explicit WebAssemblyABIInfo(CIRGenTypes &cgt) : ABIInfo(cgt) {}
};

class WebAssemblyTargetCIRGenInfo final : public TargetCIRGenInfo {
  void setVariableAttributes(const VarDecl *vd, cir::GlobalOp global,
                             CIRGenModule &cgm) const;
  void setFunctionAttributes(const FunctionDecl *fd, cir::FuncOp func,
                             CIRGenModule &cgm) const;

public:
  explicit WebAssemblyTargetCIRGenInfo(CIRGenTypes &cgt)
      : TargetCIRGenInfo(std::make_unique<WebAssemblyABIInfo>(cgt)) {}

  void setTargetAttributes(const Decl *decl, mlir::Operation *global,
                           CIRGenModule &cgm) const override {
    if (const auto *vd = dyn_cast_or_null<VarDecl>(decl))
      setVariableAttributes(vd, mlir::cast<cir::GlobalOp>(global), cgm);
    else if (const auto *fd = dyn_cast_or_null<FunctionDecl>(decl))
      setFunctionAttributes(fd, mlir::cast<cir::FuncOp>(global), cgm);
  }
};

} // namespace

static SourceLocation
getImportAttrLoc(const WebAssemblyImportModuleAttr *moduleAttr,
                 const WebAssemblyImportNameAttr *nameAttr) {
  return moduleAttr ? moduleAttr->getLocation() : nameAttr->getLocation();
}

/// Returns true if an import attribute is written on this declaration, as
/// opposed to being inherited from an earlier one.
static bool isExplicitImportAttr(const WebAssemblyImportModuleAttr *moduleAttr,
                                 const WebAssemblyImportNameAttr *nameAttr) {
  return (moduleAttr && !moduleAttr->isInherited()) ||
         (nameAttr && !nameAttr->isInherited());
}

static void setImportAttrs(const WebAssemblyImportModuleAttr *moduleAttr,
                           const WebAssemblyImportNameAttr *nameAttr,
                           mlir::Operation *op, CIRGenModule &cgm) {
  CIRGenBuilderTy &builder = cgm.getBuilder();
  if (moduleAttr)
    op->setAttr(cir::CIRDialect::getWasmImportModuleAttrName(),
                builder.getStringAttr(moduleAttr->getImportModule()));
  if (nameAttr)
    op->setAttr(cir::CIRDialect::getWasmImportNameAttrName(),
                builder.getStringAttr(nameAttr->getImportName()));
}

static void setExportNameAttr(const Decl *decl, mlir::Operation *op,
                              CIRGenModule &cgm) {
  if (const auto *attr = decl->getAttr<WebAssemblyExportNameAttr>())
    op->setAttr(cir::CIRDialect::getWasmExportNameAttrName(),
                cgm.getBuilder().getStringAttr(attr->getExportName()));
}

void WebAssemblyTargetCIRGenInfo::setVariableAttributes(
    const VarDecl *vd, cir::GlobalOp global, CIRGenModule &cgm) const {
  const auto *moduleAttr = vd->getAttr<WebAssemblyImportModuleAttr>();
  const auto *nameAttr = vd->getAttr<WebAssemblyImportNameAttr>();
  if (moduleAttr || nameAttr) {
    if (vd->isThisDeclarationADefinition() != VarDecl::DeclarationOnly) {
      if (isExplicitImportAttr(moduleAttr, nameAttr))
        cgm.getDiags().Report(getImportAttrLoc(moduleAttr, nameAttr),
                              diag::err_fe_backend_unsupported)
            << "import attribute cannot be applied to a definition";
      return;
    }

    auto addrSpace = mlir::dyn_cast_if_present<cir::TargetAddressSpaceAttr>(
        global.getAddrSpaceAttr());
    if (!addrSpace || addrSpace.getValue() == 0) {
      cgm.getDiags().Report(getImportAttrLoc(moduleAttr, nameAttr),
                            diag::err_fe_backend_unsupported)
          << "import attribute cannot be applied to a non-wasm-variable global";
      return;
    }
    setImportAttrs(moduleAttr, nameAttr, global, cgm);
  }

  setExportNameAttr(vd, global, cgm);
}

void WebAssemblyTargetCIRGenInfo::setFunctionAttributes(
    const FunctionDecl *fd, cir::FuncOp func, CIRGenModule &cgm) const {
  const auto *moduleAttr = fd->getAttr<WebAssemblyImportModuleAttr>();
  const auto *nameAttr = fd->getAttr<WebAssemblyImportNameAttr>();
  if (moduleAttr || nameAttr) {
    if (fd->isThisDeclarationADefinition()) {
      if (isExplicitImportAttr(moduleAttr, nameAttr)) {
        cgm.getDiags().Report(getImportAttrLoc(moduleAttr, nameAttr),
                              diag::err_fe_backend_unsupported)
            << "import attribute cannot be applied to a definition";
        // Drop the attributes so that this is not diagnosed again.
        auto *nonConstFD = const_cast<FunctionDecl *>(fd);
        nonConstFD->dropAttr<WebAssemblyImportModuleAttr>();
        nonConstFD->dropAttr<WebAssemblyImportNameAttr>();
      }
      return;
    }
    setImportAttrs(moduleAttr, nameAttr, func, cgm);
  }

  setExportNameAttr(fd, func, cgm);

  if (!fd->doesThisDeclarationHaveABody() && !fd->hasPrototype())
    cir::setUnitAttr(func, cir::UnitAttrKind::NoPrototype);
}

std::unique_ptr<TargetCIRGenInfo>
clang::CIRGen::createWebAssemblyTargetCIRGenInfo(CIRGenTypes &cgt) {
  return std::make_unique<WebAssemblyTargetCIRGenInfo>(cgt);
}
