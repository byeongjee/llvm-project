// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -finclude-default-header -fclangir -emit-llvm %s -o %t-spirv-cir.ll
// RUN: FileCheck --input-file=%t-spirv-cir.ll %s
// RUN: %clang_cc1 -x hlsl -triple spirv-unknown-vulkan-library -finclude-default-header -emit-llvm -disable-llvm-passes %s -o %t-spirv.ll
// RUN: FileCheck --input-file=%t-spirv.ll %s
// RUN: %clang_cc1 -x hlsl -triple dxil-pc-shadermodel6.3-library -finclude-default-header -fclangir -emit-llvm %s -o %t-dxil-cir.ll
// RUN: FileCheck --input-file=%t-dxil-cir.ll %s
// RUN: %clang_cc1 -x hlsl -triple dxil-pc-shadermodel6.3-library -finclude-default-header -emit-llvm -disable-llvm-passes %s -o %t-dxil.ll
// RUN: FileCheck --input-file=%t-dxil.ll %s

// HLSL does not widen a vector of three elements in memory, unlike C.
export void copy(inout float3 to, float3 from) { to = from; }
// CHECK-LABEL: define{{.*}} void @{{.*}}copy{{.*}}(
// CHECK:         %[[VALUE:.*]] = load <3 x float>, ptr %{{.*}}, align 4
// CHECK:         store <3 x float> %[[VALUE]], ptr %{{.*}}, align 4
