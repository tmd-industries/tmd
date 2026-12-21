// Copyright 2019-2025, Relay Therapeutics
// Modifications Copyright 2025 Forrest York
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

#include "energy_accum.hpp"
#include "fixed_point.hpp"
#include "potential.hpp"
#include <array>
#include <vector>

namespace tmd {

template <typename RealType>
class ChiralAtomRestraint : public Potential<RealType> {

  typedef void (*k_chiral_atom_fn)(const int N, const int R,
                                   const RealType *__restrict__ coords,
                                   const RealType *__restrict__ params,
                                   const int *__restrict__ idxs,
                                   const int *__restrict__ system_idxs,
                                   unsigned long long *__restrict__ du_dx,
                                   unsigned long long *__restrict__ du_dp,
                                   int95_t *__restrict__ u_buffer);

private:
  const int num_systems_;
  const int num_atoms_;
  const int R_;
  int *d_idxs_;
  int *d_system_idxs_; // Which system idx each restraint is associated with
  int95_t *d_u_buffer_;

  EnergyAccumulator nrg_accum_;

  std::array<k_chiral_atom_fn, 8> kernel_ptrs_;

public:
  ChiralAtomRestraint(const int num_systems, const int num_atoms,
                      const std::vector<int> &idxs, // [R, 4]
                      const std::vector<int> &system_idxs);

  ~ChiralAtomRestraint();

  virtual void execute_device(const int batches, const int N, const int P,
                              const RealType *d_x, const RealType *d_p,
                              const RealType *d_box,
                              unsigned long long *d_du_dx, // buffered
                              unsigned long long *d_du_dp, int95_t *d_u,
                              cudaStream_t stream) override;

  virtual int num_systems() const override;
};

} // namespace tmd
