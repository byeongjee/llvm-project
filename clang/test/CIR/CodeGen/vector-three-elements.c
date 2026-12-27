// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --check-prefixes=WIDE-FLOAT,WIDE-SHORT --input-file=%t-cir.ll %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefixes=WIDE-FLOAT,WIDE-SHORT --input-file=%t.ll %s

// AMDGPU has 96-bit instructions, so it only widens the vector of short.
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -fclangir -emit-llvm %s -o %t-amdgpu-cir.ll
// RUN: FileCheck --check-prefixes=KEEP-FLOAT,WIDE-SHORT --input-file=%t-amdgpu-cir.ll %s
// RUN: %clang_cc1 -triple amdgcn-amd-amdhsa -emit-llvm %s -o %t-amdgpu.ll
// RUN: FileCheck --check-prefixes=KEEP-FLOAT,WIDE-SHORT --input-file=%t-amdgpu.ll %s

typedef float float3 __attribute__((ext_vector_type(3)));
typedef short short3 __attribute__((ext_vector_type(3)));

void copy_float(float3 *to, float3 *from) { *to = *from; }
// CIR-LABEL: cir.func{{.*}} @copy_float
// CIR:         %[[FROM:.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<3 x !cir.float>> -> !cir.ptr<!cir.vector<4 x !cir.float>>
// CIR:         %[[LOADED:.*]] = cir.load align(16) %[[FROM]] : !cir.ptr<!cir.vector<4 x !cir.float>>, !cir.vector<4 x !cir.float>
// CIR:         %[[POISON:.*]] = cir.const #cir.poison : !cir.vector<4 x !cir.float>
// CIR:         %[[VALUE:.*]] = cir.vec.shuffle(%[[LOADED]], %[[POISON]] : !cir.vector<4 x !cir.float>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i] : !cir.vector<3 x !cir.float>
// CIR:         %[[UNDEF:.*]] = cir.const #cir.undef : !cir.vector<3 x !cir.float>
// CIR:         %[[STORED:.*]] = cir.vec.shuffle(%[[VALUE]], %[[UNDEF]] : !cir.vector<3 x !cir.float>) [#cir.int<0> : !s32i, #cir.int<1> : !s32i, #cir.int<2> : !s32i, #cir.int<3> : !s32i] : !cir.vector<4 x !cir.float>
// CIR:         %[[TO:.*]] = cir.cast bitcast %{{.*}} : !cir.ptr<!cir.vector<3 x !cir.float>> -> !cir.ptr<!cir.vector<4 x !cir.float>>
// CIR:         cir.store align(16) %[[STORED]], %[[TO]] : !cir.vector<4 x !cir.float>, !cir.ptr<!cir.vector<4 x !cir.float>>

// WIDE-FLOAT-LABEL: define{{.*}} void @copy_float(
// WIDE-FLOAT:         %[[LOADED:.*]] = load <4 x float>, ptr %{{.*}}, align 16
// WIDE-FLOAT:         %[[VALUE:.*]] = shufflevector <4 x float> %[[LOADED]], <4 x float> poison, <3 x i32> <i32 0, i32 1, i32 2>
// WIDE-FLOAT:         %[[STORED:.*]] = shufflevector <3 x float> %[[VALUE]], <3 x float> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
// WIDE-FLOAT:         store <4 x float> %[[STORED]], ptr %{{.*}}, align 16

// KEEP-FLOAT-LABEL: define{{.*}} void @copy_float(
// KEEP-FLOAT:         %[[VALUE:.*]] = load <3 x float>, ptr %{{.*}}, align 16
// KEEP-FLOAT:         store <3 x float> %[[VALUE]], ptr %{{.*}}, align 16

void copy_short(short3 *to, short3 *from) { *to = *from; }
// WIDE-SHORT-LABEL: define{{.*}} void @copy_short(
// WIDE-SHORT:         %[[LOADED:.*]] = load <4 x i16>, ptr %{{.*}}, align 8
// WIDE-SHORT:         %[[VALUE:.*]] = shufflevector <4 x i16> %[[LOADED]], <4 x i16> poison, <3 x i32> <i32 0, i32 1, i32 2>
// WIDE-SHORT:         %[[STORED:.*]] = shufflevector <3 x i16> %[[VALUE]], <3 x i16> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
// WIDE-SHORT:         store <4 x i16> %[[STORED]], ptr %{{.*}}, align 8
