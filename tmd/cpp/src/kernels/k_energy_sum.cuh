// Copyright 2019-2025, Relay Therapeutics
// Modifications Copyright 2025-2026 Forrest York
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

#include "../energy_fixed_point.hpp"

namespace tmd {

// Sums num_terms per-system energy slices into out with operator+.
//
// in is [num_terms, num_systems] with row stride in_stride: term i of
// system s lives at in[in_stride * i + s]. WRITE semantics: out[s] is
// overwritten, matching the old EnergyAccumulator::sum_device stage this
// replaces (Summed/Fanout/Barostat). int95_t addition is exact, so
// summation order is free and the result is bit-identical.
//
// Templated on RealType (unused) so the definition can live in this header
// without ODR violations.
template <typename RealType>
void __global__ k_sum_energy_into_systems(const int num_systems,
                                          const int num_terms,
                                          const int in_stride,
                                          const int95_t *__restrict__ in,
                                          int95_t *__restrict__ out) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= num_systems) {
    return;
  }
  int95_t acc = 0;
  for (int i = 0; i < num_terms; i++) {
    acc = acc + in[static_cast<long long>(in_stride) * i + s];
  }
  out[s] = acc;
}

} // namespace tmd
