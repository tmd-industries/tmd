// Copyright 2019-2025, Relay Therapeutics
// Modifications Copyright 2026, Forrest York
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cassert>
#include <climits>
// cuda_runtime.h so that the __host__ __device__ annotations below are
// defined when this header is pulled into host-only translation units
// (headers must be self-contained).
#include <cuda_runtime.h>

namespace tmd {

// int95_t is a 95-bit split fixed-point energy: V = y * 2^63 + x (x: the
// 64-bit primary accumulator, y: the overflow accumulator), ported from
// stormm's split fixed-point scheme (split_fixed_precision.h,
// accumulation.cui). Invariant: y is always even, so the representation is
// canonical -- one pair per value -- making equality a pair comparison,
// atomic accumulation order-independent, and fixed_point_overflow(int95_t)
// exactly equivalent to the __int128 check. Size 16, alignment 8; x is
// 8-byte aligned, as atomicSplit requires.
//
// Precondition: y is even (and y-sums stay in int range). Producers pass
// even y; the operators preserve it and atomicSplit adds only ival.y or
// ival.y +/- 2. Odd y is not normalised -- it is a producer bug that would
// break canonicity -- so the constructor debug-asserts it instead.
struct int95_t {
  long long x;
  int y;

  // __host__ __device__ so the default-initialized temporaries used by the
  // arithmetic operators below are legal in device compilation.
  __host__ __device__ int95_t(long long x_ = 0, int y_ = 0) : x(x_), y(y_) {
    assert((y_ & 1) == 0);
  }
};

static_assert(sizeof(int95_t) == 16 && alignof(int95_t) == 8,
              "int95_t layout required by atomicSplit's native atomics");

// Carry-corrected addition, ported from stormm's splitFPSum
// (accumulation.cui:266-270). When the primary parts wrap (same-sign
// operands whose sum flips the sign bit), the true value changes by
// 2^64, so y absorbs +/-2. The x arithmetic is done in unsigned
// long long (strictly-defined two's-complement wrap) and y is
// accumulated in long long, so neither can hit signed-overflow UB;
// the semantics are identical to stormm's signed expression.
__host__ __device__ __forceinline__ int95_t operator+(const int95_t a,
                                                      const int95_t b) {
  const unsigned long long ux = static_cast<unsigned long long>(a.x);
  const unsigned long long ub = static_cast<unsigned long long>(b.x);
  const unsigned long long sx = ux + ub;
  // The sign bit set in both (ux ^ sx) and (ub ^ sx) iff a.x and b.x share
  // a sign and their sum wrapped past it.
  const unsigned long long of = ((ux ^ sx) & (ub ^ sx)) & 0x8000000000000000ULL;
  int95_t result;
  result.x = static_cast<long long>(sx);
  // Accumulate in long long: the sum cannot signed-overflow, and the
  // narrowing back to int is only reachable outside the precondition.
  result.y = static_cast<int>(static_cast<long long>(a.y) + b.y +
                              (of ? ((ub >> 63) ? -2 : 2) : 0));
  return result;
}

__host__ __device__ __forceinline__ int95_t &operator+=(int95_t &a,
                                                        const int95_t b) {
  a = a + b;
  return a;
}

// Negation. 0ULL - ux is well-defined even for x == LLONG_MIN; when the
// negated primary lands on LLONG_MIN the y accumulator absorbs +2
// (stormm's splitFPAntiSum correction, accumulation.cui:389-395).
__host__ __device__ __forceinline__ int95_t operator-(const int95_t a) {
  int95_t result;
  const unsigned long long ux = 0ULL - static_cast<unsigned long long>(a.x);
  result.x = static_cast<long long>(ux);
  // long long intermediate: -a.y cannot overflow (e.g. a.y == INT_MIN).
  result.y = static_cast<int>(-static_cast<long long>(a.y) +
                              2LL * (result.x == LLONG_MIN));
  return result;
}

__host__ __device__ __forceinline__ int95_t operator-(const int95_t a,
                                                      const int95_t b) {
  return a + (-b);
}

__host__ __device__ __forceinline__ int95_t &operator-=(int95_t &a,
                                                        const int95_t b) {
  a = a - b;
  return a;
}

// Equality on the canonical (even-y) representation, which is unique per
// value under the invariant.
__host__ __device__ __forceinline__ bool operator==(const int95_t a,
                                                    const int95_t b) {
  return a.x == b.x && a.y == b.y;
}

__host__ __device__ __forceinline__ bool operator!=(const int95_t a,
                                                    const int95_t b) {
  return !(a == b);
}

#ifdef __CUDACC__
// Atomically accumulate ival into *slot (TMD adaptation of stormm's
// atomicSplit, accumulation.cui:62-72). The +/-2 carry correction uses
// atomicAdd's return value -- the slot's true pre-add value, including
// other threads' contributions -- so it is exact under arbitrary
// interleaving, and integer addition's associativity makes the final
// slot bit-identical regardless of scheduling. x and y use separate
// native atomics; torn intermediate states are never observed because
// slots are only read after kernel completion.
// *slot must start at (0, 0) -- the caller zeroes it before launch.
__device__ __forceinline__ void atomicSplit(int95_t *slot, const int95_t ival) {
  const unsigned long long ut = static_cast<unsigned long long>(ival.x);
  const unsigned long long prim_old_ull =
      atomicAdd(reinterpret_cast<unsigned long long *>(&slot->x), ut);
  const long long prim_old = static_cast<long long>(prim_old_ull);
  const long long prim_old_plus_x = static_cast<long long>(prim_old_ull + ut);
  const bool flip =
      ((prim_old ^ prim_old_plus_x) < 0LL) && ((prim_old ^ ival.x) >= 0LL);
  // long long intermediate, as in operator+: the +/-2 flip correction
  // cannot signed-overflow ival.y.
  const int ival_y = static_cast<int>(static_cast<long long>(ival.y) +
                                      (flip ? ((ival.x < 0LL) ? -2 : 2) : 0));
  if (ival_y) {
    atomicAdd(&slot->y, ival_y);
  }
}
#endif

} // namespace tmd
