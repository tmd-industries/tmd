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

#include "device_buffer.hpp"
#include "energy_accum.hpp"
#include "fixed_point.hpp"
#include "potential.hpp"
#include "stream_manager.hpp"
#include <memory>
#include <vector>

namespace tmd {

template <typename RealType>
class FanoutSummedPotential : public Potential<RealType> {

private:
  const std::vector<std::shared_ptr<Potential<RealType>>> potentials_;
  const bool parallel_;
  const int num_systems_;
  DeviceBuffer<int95_t> d_u_buffer_;
  StreamManager manager_;

  DeviceBuffer<int> d_system_idxs_;
  EnergyAccumulator nrg_accum_;

public:
  FanoutSummedPotential(
      const std::vector<std::shared_ptr<Potential<RealType>>> &potentials,
      const bool parallel);

  ~FanoutSummedPotential();

  const std::vector<std::shared_ptr<Potential<RealType>>> &get_potentials();

  virtual int num_systems() const override;

  virtual void execute_device(const int batches, const int N, const int P,
                              const RealType *d_x, const RealType *d_p,
                              const RealType *d_box,
                              unsigned long long *d_du_dx,
                              unsigned long long *d_du_dp, int95_t *d_u,
                              cudaStream_t stream) override;

  void du_dp_fixed_to_float(const int N, const int P,
                            const unsigned long long *du_dp,
                            RealType *du_dp_float) override;
};

} // namespace tmd
