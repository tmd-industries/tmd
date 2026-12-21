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

template <typename RealType> class HarmonicBond : public Potential<RealType> {

  typedef void (*k_bonded_fn)(const int N, const int B,
                              const RealType *__restrict__ coords,
                              const RealType *__restrict__ box,
                              const RealType *__restrict__ params,
                              const int *__restrict__ bond_idxs,
                              const int *__restrict__ bond_system_idxs,
                              unsigned long long *__restrict__ du_dx,
                              unsigned long long *__restrict__ du_dp,
                              int95_t *__restrict__ u_buffer);

private:
  const int num_systems_;
  const int num_atoms_;
  const int max_idxs_;
  int cur_num_idxs_;

  int *d_bond_idxs_;
  int *d_system_idxs_; // Which system idx each bond is associated with

  int95_t *d_u_buffer_;

  EnergyAccumulator nrg_accum_;

  std::array<k_bonded_fn, 8> kernel_ptrs_;

public:
  static const int IDXS_DIM = 2;

  HarmonicBond(const int num_systems, const int num_atoms,
               const std::vector<int> &bond_idxs,  // [B, 2]
               const std::vector<int> &system_idxs // [B]
  );

  ~HarmonicBond();

  virtual void execute_device(const int batches, const int N, const int P,
                              const RealType *d_x, const RealType *d_p,
                              const RealType *d_box,
                              unsigned long long *d_du_dx, // buffered
                              unsigned long long *d_du_dp,
                              int95_t *d_u, // buffered
                              cudaStream_t stream) override;

  virtual int num_systems() const override;

  void set_idxs_device(const int num_idxs, const int *d_new_idxs,
                       cudaStream_t stream);

  void set_system_idxs_device(const int num_idxs, const int *d_system_idxs,
                              cudaStream_t stream);

  int get_num_idxs() const;

  int *get_idxs_device();

  int *get_system_idxs_device();

  std::vector<int> get_idxs_host() const;
};

} // namespace tmd
