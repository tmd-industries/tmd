// Copyright 2019-2025, Relay Therapeutics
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

#include "energy_fixed_point.hpp"

namespace tmd {

#define FIXED_EXPONENT 0x1000000000

// we need to use a different level of precision for parameter derivatives
#define FIXED_EXPONENT_DU_DCHARGE 0x1000000000
#define FIXED_EXPONENT_DU_DSIG 0x2000000000
#define FIXED_EXPONENT_DU_DEPS 0x4000000000 // this is just getting silly
#define FIXED_EXPONENT_DU_DW 0x1000000000

template <typename RealType, unsigned long long EXPONENT>
RealType __host__ __device__ __forceinline__
FIXED_TO_FLOAT_DU_DP(unsigned long long v) {
  return static_cast<RealType>(static_cast<long long>(v)) / EXPONENT;
}

template <typename RealType>
RealType __host__ __device__ __forceinline__
FIXED_TO_FLOAT(unsigned long long v) {
  return static_cast<RealType>(static_cast<long long>(v)) / FIXED_EXPONENT;
}

// FIXED_ENERGY_TO_FLOAT for the split 95-bit fixed-point energy
// representation (energy_fixed_point.hpp). Should be paired with a
// `fixed_point_overflow` check: if the value is beyond the long long
// representation, the value returned will be meaningless. When y == 0
// (all valid, non-overflowed energies) the expression is just x /
// FIXED_EXPONENT. When y != 0 (only reachable in the overflow regime),
// the two-term form approximates V = y * 2^63 + x, using
// 2^63 / FIXED_EXPONENT == 2^27 (exactly representable in float); for
// float at large |y| the x term can round away against the y term, so it
// is not bit-exact there.
template <typename RealType>
RealType __host__ __device__ __forceinline__ FIXED_ENERGY_TO_FLOAT(int95_t v) {
  if (v.y == 0) {
    return static_cast<RealType>(v.x) / FIXED_EXPONENT;
  }
  return static_cast<RealType>(v.y) * static_cast<RealType>(1 << 27) +
         static_cast<RealType>(v.x) / FIXED_EXPONENT;
}

// fixed_point_overflow detects if an int95_t fixed-point representation is
// 'overflowed', meaning it is outside the long long range of representation.
// Given the even-y invariant (see energy_fixed_point.hpp), y != 0 implies
// |V| >= 2^63, and y == 0 reduces to the x boundary checks, flagging the
// clamp sentinel values.
bool __host__ __device__ __forceinline__ fixed_point_overflow(int95_t val) {
  return val.y != 0 || val.x >= LLONG_MAX || val.x <= LLONG_MIN;
}

} // namespace tmd
