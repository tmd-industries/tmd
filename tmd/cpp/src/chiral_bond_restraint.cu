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

#include "assert.h"
#include "chiral_bond_restraint.hpp"
#include "gpu_utils.cuh"
#include "k_chiral_restraint.cuh"
#include "kernel_utils.cuh"
#include "math_utils.cuh"
#include <vector>

namespace tmd {

template <typename RealType>
ChiralBondRestraint<RealType>::ChiralBondRestraint(
    const int num_systems, const int num_atoms, const std::vector<int> &idxs,
    const std::vector<int> &signs, const std::vector<int> &system_idxs)
    : num_systems_(num_systems), num_atoms_(num_atoms), R_(idxs.size() / 4),
      kernel_ptrs_({// enumerate over every possible kernel combination
                    // U: Compute U
                    // X: Compute DU_DX
                    // P: Compute DU_DP                U  X  P
                    &k_chiral_bond_restraint<RealType, 0, 0, 0>,
                    &k_chiral_bond_restraint<RealType, 0, 0, 1>,
                    &k_chiral_bond_restraint<RealType, 0, 1, 0>,
                    &k_chiral_bond_restraint<RealType, 0, 1, 1>,
                    &k_chiral_bond_restraint<RealType, 1, 0, 0>,
                    &k_chiral_bond_restraint<RealType, 1, 0, 1>,
                    &k_chiral_bond_restraint<RealType, 1, 1, 0>,
                    &k_chiral_bond_restraint<RealType, 1, 1, 1>}) {

  if (idxs.size() % 4 != 0) {
    throw std::runtime_error("idxs.size() must be exactly 4*R!");
  }

  if (R_ != signs.size()) {
    throw std::runtime_error("signs.size() must be exactly R!");
  }

  for (auto s : signs) {
    if (s != -1 && s != 1) {
      throw std::runtime_error(
          "signs must be comprised exclusively of 1 or -1");
    }
  }

  cudaSafeMalloc(&d_idxs_, R_ * 4 * sizeof(*d_idxs_));
  gpuErrchk(cudaMemcpy(d_idxs_, &idxs[0], R_ * 4 * sizeof(*d_idxs_),
                       cudaMemcpyHostToDevice));

  cudaSafeMalloc(&d_signs_, R_ * sizeof(*d_signs_));
  gpuErrchk(cudaMemcpy(d_signs_, &signs[0], R_ * sizeof(*d_signs_),
                       cudaMemcpyHostToDevice));

  cudaSafeMalloc(&d_system_idxs_, R_ * sizeof(*d_system_idxs_));

  gpuErrchk(cudaMemcpy(d_system_idxs_, &system_idxs[0],
                       R_ * sizeof(*d_system_idxs_), cudaMemcpyHostToDevice));
};

template <typename RealType>
ChiralBondRestraint<RealType>::~ChiralBondRestraint() {
  gpuErrchk(cudaFree(d_idxs_));
  gpuErrchk(cudaFree(d_signs_));
  gpuErrchk(cudaFree(d_system_idxs_));
};

template <typename RealType>
void ChiralBondRestraint<RealType>::execute_device(
    const int batches, const int N, const int P, const RealType *d_x,
    const RealType *d_p, const RealType *d_box, unsigned long long *d_du_dx,
    unsigned long long *d_du_dp, int95_t *d_u, cudaStream_t stream) {

  if (N != num_atoms_) {
    throw std::runtime_error("N != num_atoms_");
  }
  if (P != R_) {
    throw std::runtime_error(
        "ChiralBondRestraint::execute_device(): expected P == R, got P=" +
        std::to_string(P) + ", R=" + std::to_string(R_));
  }

  if (d_u) {
    // The kernel accumulates term energies directly into d_u[system_idx]
    // with atomicSplit, so the output region must start at zero. Zeroing
    // here (rather than only when there are restraints) also gives the "no
    // restraints -> zero energy" semantics the old reduction produced.
    gpuErrchk(cudaMemsetAsync(d_u, 0, num_systems_ * sizeof(*d_u), stream));
  }

  if (R_ > 0) {
    const int tpb = DEFAULT_THREADS_PER_BLOCK;
    const int blocks = ceil_divide(R_, tpb);

    int kernel_idx = 0;
    kernel_idx |= d_du_dp ? 1 << 0 : 0;
    kernel_idx |= d_du_dx ? 1 << 1 : 0;
    kernel_idx |= d_u ? 1 << 2 : 0;

    kernel_ptrs_[kernel_idx]<<<blocks, tpb, 0, stream>>>(
        num_atoms_, R_, d_x, d_p, d_idxs_, d_signs_, d_system_idxs_, d_du_dx,
        d_du_dp, d_u);
    gpuErrchk(cudaPeekAtLastError());
  }
};

template <typename RealType>
int ChiralBondRestraint<RealType>::num_systems() const {
  return num_systems_;
}

template class ChiralBondRestraint<double>;
template class ChiralBondRestraint<float>;

} // namespace tmd
