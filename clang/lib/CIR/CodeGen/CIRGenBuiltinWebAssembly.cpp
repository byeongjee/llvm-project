//===- CIRGenBuiltinWebAssembly.cpp - Emit CIR for WebAssembly builtins ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This contains code to emit WebAssembly builtin calls as CIR.
//
//===----------------------------------------------------------------------===//

#include "CIRGenBuilder.h"
#include "CIRGenFunction.h"
#include "CIRGenModule.h"

#include "mlir/IR/Value.h"
#include "clang/Basic/TargetBuiltins.h"

using namespace clang;
using namespace clang::CIRGen;

/// Returns the name, without the "llvm." prefix, of the intrinsic which a
/// builtin maps to, or an empty string if it does not map to a single intrinsic
/// call or is not implemented yet.
static llvm::StringRef getIntrinsicName(unsigned builtinID) {
  switch (builtinID) {
  case WebAssembly::BI__builtin_wasm_memory_size:
    return "wasm.memory.size";
  case WebAssembly::BI__builtin_wasm_memory_grow:
    return "wasm.memory.grow";
  case WebAssembly::BI__builtin_wasm_memory_copy:
    return "wasm.memory.copy";
  case WebAssembly::BI__builtin_wasm_memory_fill:
    return "wasm.memory.fill";
  case WebAssembly::BI__builtin_wasm_tls_size:
    return "wasm.tls.size";
  case WebAssembly::BI__builtin_wasm_tls_align:
    return "wasm.tls.align";
  case WebAssembly::BI__builtin_wasm_tls_base:
    return "wasm.tls.base";
  case WebAssembly::BI__builtin_wasm_memory_atomic_wait32:
    return "wasm.memory.atomic.wait32";
  case WebAssembly::BI__builtin_wasm_memory_atomic_wait64:
    return "wasm.memory.atomic.wait64";
  case WebAssembly::BI__builtin_wasm_memory_atomic_notify:
    return "wasm.memory.atomic.notify";
  case WebAssembly::BI__builtin_wasm_trunc_s_i32_f32:
  case WebAssembly::BI__builtin_wasm_trunc_s_i32_f64:
  case WebAssembly::BI__builtin_wasm_trunc_s_i64_f32:
  case WebAssembly::BI__builtin_wasm_trunc_s_i64_f64:
    return "wasm.trunc.signed";
  case WebAssembly::BI__builtin_wasm_trunc_u_i32_f32:
  case WebAssembly::BI__builtin_wasm_trunc_u_i32_f64:
  case WebAssembly::BI__builtin_wasm_trunc_u_i64_f32:
  case WebAssembly::BI__builtin_wasm_trunc_u_i64_f64:
    return "wasm.trunc.unsigned";
  case WebAssembly::BI__builtin_wasm_trunc_saturate_s_i32_f32:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_s_i32_f64:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_s_i64_f32:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_s_i64_f64:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_s_i16x8_f16x8:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_s_i32x4_f32x4:
    return "fptosi.sat";
  // These builtins return a signed type even though the conversion is unsigned.
  case WebAssembly::BI__builtin_wasm_trunc_saturate_u_i32_f32:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_u_i32_f64:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_u_i64_f32:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_u_i64_f64:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_u_i16x8_f16x8:
  case WebAssembly::BI__builtin_wasm_trunc_saturate_u_i32x4_f32x4:
    return "fptoui.sat";
  case WebAssembly::BI__builtin_wasm_pmin_f16x8:
  case WebAssembly::BI__builtin_wasm_pmin_f32x4:
  case WebAssembly::BI__builtin_wasm_pmin_f64x2:
    return "wasm.pmin";
  case WebAssembly::BI__builtin_wasm_pmax_f16x8:
  case WebAssembly::BI__builtin_wasm_pmax_f32x4:
  case WebAssembly::BI__builtin_wasm_pmax_f64x2:
    return "wasm.pmax";
  default:
    return {};
  }
}

std::optional<mlir::Value>
CIRGenFunction::emitWebAssemblyBuiltinExpr(unsigned builtinID,
                                           const CallExpr *expr) {
  mlir::Location loc = getLoc(expr->getExprLoc());

  llvm::StringRef intrinsicName = getIntrinsicName(builtinID);
  if (!intrinsicName.empty()) {
    // `iceArguments` is a bitmap indicating whether the argument at the i-th
    // bit is required to be a constant integer expression.
    unsigned iceArguments = 0;
    ASTContext::GetBuiltinTypeError error;
    getContext().GetBuiltinType(builtinID, error, &iceArguments);
    assert(error == ASTContext::GE_None && "Should not codegen an error");

    llvm::SmallVector<mlir::Value> ops;
    for (auto [idx, arg] : llvm::enumerate(expr->arguments()))
      ops.push_back(emitScalarOrConstFoldImmArg(iceArguments, idx, arg));
    return builder.emitIntrinsicCallOp(loc, intrinsicName,
                                       convertType(expr->getType()), ops);
  }

  switch (builtinID) {
  case WebAssembly::BI__builtin_wasm_min_f32:
  case WebAssembly::BI__builtin_wasm_min_f64:
  case WebAssembly::BI__builtin_wasm_min_f16x8:
  case WebAssembly::BI__builtin_wasm_min_f32x4:
  case WebAssembly::BI__builtin_wasm_min_f64x2: {
    mlir::Value lhs = emitScalarExpr(expr->getArg(0));
    mlir::Value rhs = emitScalarExpr(expr->getArg(1));
    return cir::FMinimumOp::create(builder, loc, lhs, rhs).getResult();
  }
  case WebAssembly::BI__builtin_wasm_max_f32:
  case WebAssembly::BI__builtin_wasm_max_f64:
  case WebAssembly::BI__builtin_wasm_max_f16x8:
  case WebAssembly::BI__builtin_wasm_max_f32x4:
  case WebAssembly::BI__builtin_wasm_max_f64x2: {
    mlir::Value lhs = emitScalarExpr(expr->getArg(0));
    mlir::Value rhs = emitScalarExpr(expr->getArg(1));
    return cir::FMaximumOp::create(builder, loc, lhs, rhs).getResult();
  }
  default:
    // The remaining builtins are NYI, which is reported by emitBuiltinExpr.
    return std::nullopt;
  }
}
