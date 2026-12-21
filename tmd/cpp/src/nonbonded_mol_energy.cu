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

#include "gpu_utils.cuh"
#include "kernels/k_nonbonded.cuh"
#include "kernels/kernel_utils.cuh"
#include "math_utils.cuh"
#include "mol_utils.hpp"
#include "nonbonded_mol_energy.hpp"

const static int BLOCK_SIZE = 256; // 256 blocks appears fastest
const static int THREADS_PER_BLOCK =
    64; // 64 threads seem to produce the best outcome on Cuda Arch 8.6

namespace tmd {

template <typename RealType>
NonbondedMolEnergyPotential<RealType>::NonbondedMolEnergyPotential(
    const int N, const std::vector<std::vector<int>> &target_mols,
    const RealType cutoff)
    : N_(N), num_target_mols_(target_mols.size()),
      cutoff_(static_cast<RealType>(cutoff)) {
  verify_group_idxs(N_, target_mols);

  if (num_target_mols_ <= 0) {
    throw std::runtime_error("must provide at least one target mol");
  }

  std::array<std::vector<int>, 3> target_flattened_groups =
      prepare_group_idxs_for_gpu(target_mols);

  d_target_atom_idxs_.realloc(target_flattened_groups[0].size());
  d_target_atom_idxs_.copy_from(&target_flattened_groups[0][0]);

  d_target_mol_idxs_.realloc(target_flattened_groups[1].size());
  d_target_mol_idxs_.copy_from(&target_flattened_groups[1][0]);

  d_target_mol_offsets_.realloc(target_flattened_groups[2].size());
  d_target_mol_offsets_.copy_from(&target_flattened_groups[2][0]);

  // One energy slot per target atom; the first kernel atomicSplit-accumulates
  // pair contributions into it, and it is zeroed before every launch.
  d_atom_energy_buffer_.realloc(d_target_atom_idxs_.length);
};

template <typename RealType>
void NonbondedMolEnergyPotential<RealType>::mol_energies_device(
    const int N, const int target_mols,
    const RealType *d_coords,    // [N, 3]
    const RealType *d_params,    // [N, PARAMS_PER_ATOM]
    const RealType *d_box,       // [3, 3]
    int95_t *d_output_energies, // [target_mols]
    cudaStream_t stream) {
  if (N != N_) {
    throw std::runtime_error("N != N_");
  }

  if (target_mols != num_target_mols_) {
    throw std::runtime_error("target_mols != num_target_mols_");
  }

  const int tpb = THREADS_PER_BLOCK;
  // Brute force num_target_atoms X all atoms
  dim3 dimGrid(BLOCK_SIZE, BLOCK_SIZE, 1);

  // Zero the per-atom energy slots before the atomicSplit accumulation
  gpuErrchk(cudaMemsetAsync(d_atom_energy_buffer_.data, 0,
                            d_atom_energy_buffer_.size(), stream));

  // Compute the per atom energies of all of the molecules of interest
  k_compute_nonbonded_target_atom_energies<RealType, tpb>
      <<<dimGrid, tpb, 0, stream>>>(
          N, static_cast<int>(d_target_atom_idxs_.length),
          d_target_atom_idxs_.data, d_target_mol_idxs_.data,
          d_target_mol_offsets_.data, d_coords, d_params, d_box, cutoff_,
          d_atom_energy_buffer_.data);
  gpuErrchk(cudaPeekAtLastError());

  // One thread per mol sequentially sums its atoms' energies (WRITE)
  k_accumulate_atom_energies_to_per_mol_energies<RealType>
      <<<ceil_divide(target_mols, BLOCK_SIZE), BLOCK_SIZE, 0, stream>>>(
          target_mols, d_target_mol_offsets_.data, d_atom_energy_buffer_.data,
          d_output_energies);
  gpuErrchk(cudaPeekAtLastError());
}

template <typename RealType>
std::vector<int95_t> NonbondedMolEnergyPotential<RealType>::mol_energies_host(
    const int N, const int P, const RealType *h_coords,
    const RealType *h_params, const RealType *h_box) {
  DeviceBuffer<RealType> d_coords(N * 3);
  d_coords.copy_from(h_coords);
  DeviceBuffer<RealType> d_params(P);
  d_params.copy_from(h_params);
  DeviceBuffer<RealType> d_box(3 * 3);
  d_box.copy_from(h_box);

  DeviceBuffer<int95_t> d_output(num_target_mols_);

  std::vector<int95_t> h_output(num_target_mols_);

  cudaStream_t stream = static_cast<cudaStream_t>(0);

  this->mol_energies_device(N, num_target_mols_, d_coords.data, d_params.data,
                            d_box.data, d_output.data, stream);

  gpuErrchk(cudaStreamSynchronize(stream));

  d_output.copy_to(&h_output[0]);

  return h_output;
}

template class NonbondedMolEnergyPotential<float>;
template class NonbondedMolEnergyPotential<double>;

} // namespace tmd
