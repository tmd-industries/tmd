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

#include "assert.h"
#include "gpu_utils.cuh"
#include "harmonic_bond.hpp"
#include "k_harmonic_bond.cuh"
#include "kernel_utils.cuh"
#include "math_utils.cuh"
#include <vector>

namespace tmd {

template <typename RealType>
HarmonicBond<RealType>::HarmonicBond(const int num_systems, const int num_atoms,
                                     const std::vector<int> &bond_idxs,
                                     const std::vector<int> &system_idxs)
    : num_systems_(num_systems), num_atoms_(num_atoms),
      max_idxs_(bond_idxs.size() / IDXS_DIM), cur_num_idxs_(max_idxs_),
      kernel_ptrs_({// enumerate over every possible kernel combination
                    // U: Compute U
                    // X: Compute DU_DX
                    // P: Compute DU_DP        U  X  P
                    &k_harmonic_bond<RealType, 0, 0, 0>,
                    &k_harmonic_bond<RealType, 0, 0, 1>,
                    &k_harmonic_bond<RealType, 0, 1, 0>,
                    &k_harmonic_bond<RealType, 0, 1, 1>,
                    &k_harmonic_bond<RealType, 1, 0, 0>,
                    &k_harmonic_bond<RealType, 1, 0, 1>,
                    &k_harmonic_bond<RealType, 1, 1, 0>,
                    &k_harmonic_bond<RealType, 1, 1, 1>}) {

  if (bond_idxs.size() % IDXS_DIM != 0) {
    throw std::runtime_error("bond_idxs.size() must be exactly " +
                             std::to_string(IDXS_DIM) + "*k!");
  }
  if (system_idxs.size() != max_idxs_) {
    throw std::runtime_error("system_idxs.size() != (bond_idxs.size() / " +
                             std::to_string(IDXS_DIM) + "), got " +
                             std::to_string(system_idxs.size()) + " and " +
                             std::to_string(max_idxs_));
  }

  static_assert(IDXS_DIM == 2);
  for (int b = 0; b < cur_num_idxs_; b++) {
    auto src = bond_idxs[b * IDXS_DIM + 0];
    auto dst = bond_idxs[b * IDXS_DIM + 1];
    if (src == dst) {
      throw std::runtime_error("HarmonicBond::src == dst");
    }
  }

  cudaSafeMalloc(&d_bond_idxs_,
                 cur_num_idxs_ * IDXS_DIM * sizeof(*d_bond_idxs_));

  cudaSafeMalloc(&d_system_idxs_, cur_num_idxs_ * sizeof(*d_system_idxs_));

  gpuErrchk(cudaMemcpy(d_bond_idxs_, &bond_idxs[0],
                       cur_num_idxs_ * IDXS_DIM * sizeof(*d_bond_idxs_),
                       cudaMemcpyHostToDevice));

  gpuErrchk(cudaMemcpy(d_system_idxs_, &system_idxs[0],
                       cur_num_idxs_ * sizeof(*d_system_idxs_),
                       cudaMemcpyHostToDevice));
};

template <typename RealType> HarmonicBond<RealType>::~HarmonicBond() {
  gpuErrchk(cudaFree(d_bond_idxs_));
  gpuErrchk(cudaFree(d_system_idxs_));
};

template <typename RealType>
void HarmonicBond<RealType>::execute_device(
    const int batches, const int N, const int P, const RealType *d_x,
    const RealType *d_p, const RealType *d_box, unsigned long long *d_du_dx,
    unsigned long long *d_du_dp, int95_t *d_u, cudaStream_t stream) {

  if (N != num_atoms_) {
    throw std::runtime_error("N != num_atoms_");
  }

  if (d_u) {
    // The kernel accumulates term energies directly into d_u[system_idx]
    // with atomicSplit, so the output region must start at zero. Zeroing
    // here (rather than only when cur_num_idxs_ > 0) also gives the
    // "no terms -> zero energy" semantics the old reduction produced.
    gpuErrchk(cudaMemsetAsync(d_u, 0, num_systems_ * sizeof(*d_u), stream));
  }

  if (cur_num_idxs_ > 0) {
    if (P != 2 * cur_num_idxs_) {
      throw std::runtime_error(
          "HarmonicBond::execute_device(): expected P == 2*B, got P=" +
          std::to_string(P) + ", 2*B=" + std::to_string(2 * cur_num_idxs_));
    }
    if (N != num_atoms_) {
      throw std::runtime_error(
          "HarmonicBond::execute_device(): Expected N == num_atoms, got N=" +
          std::to_string(N) + ", num_atoms=" + std::to_string(num_atoms_));
    }
    const int tpb = DEFAULT_THREADS_PER_BLOCK;
    const int blocks = ceil_divide(cur_num_idxs_, tpb);

    int kernel_idx = 0;
    kernel_idx |= d_du_dp ? 1 << 0 : 0;
    kernel_idx |= d_du_dx ? 1 << 1 : 0;
    kernel_idx |= d_u ? 1 << 2 : 0;

    kernel_ptrs_[kernel_idx]<<<blocks, tpb, 0, stream>>>(
        num_atoms_, cur_num_idxs_, d_x, d_box, d_p, d_bond_idxs_,
        d_system_idxs_, d_du_dx, d_du_dp, d_u);
    gpuErrchk(cudaPeekAtLastError());
  }
};

template <typename RealType>
void HarmonicBond<RealType>::set_idxs_device(const int num_idxs,
                                             const int *d_new_idxs,
                                             cudaStream_t stream) {
  if (max_idxs_ < num_idxs) {
    throw std::runtime_error(
        "set_idxs_device(): Max number of bonds " + std::to_string(max_idxs_) +
        " is less than new idxs " + std::to_string(num_idxs));
  }
  gpuErrchk(cudaMemcpyAsync(d_bond_idxs_, d_new_idxs,
                            num_idxs * IDXS_DIM * sizeof(*d_bond_idxs_),
                            cudaMemcpyDeviceToDevice, stream));
  cur_num_idxs_ = num_idxs;
}

template <typename RealType>
void HarmonicBond<RealType>::set_system_idxs_device(
    const int num_idxs, const int *d_new_system_idxs, cudaStream_t stream) {
  if (cur_num_idxs_ != num_idxs) {
    throw std::runtime_error("set_system_idxs_device(): num idxs must match");
  }
  gpuErrchk(cudaMemcpyAsync(d_system_idxs_, d_new_system_idxs,
                            num_idxs * sizeof(*d_system_idxs_),
                            cudaMemcpyDeviceToDevice, stream));
}

template <typename RealType> int HarmonicBond<RealType>::get_num_idxs() const {
  return cur_num_idxs_;
}

template <typename RealType> int *HarmonicBond<RealType>::get_idxs_device() {
  return d_bond_idxs_;
}

template <typename RealType>
int *HarmonicBond<RealType>::get_system_idxs_device() {
  return d_system_idxs_;
}

template <typename RealType>
std::vector<int> HarmonicBond<RealType>::get_idxs_host() const {
  return device_array_to_vector<int>(cur_num_idxs_ * IDXS_DIM, d_bond_idxs_);
}

template <typename RealType> int HarmonicBond<RealType>::num_systems() const {
  return num_systems_;
}

template class HarmonicBond<double>;
template class HarmonicBond<float>;

} // namespace tmd
