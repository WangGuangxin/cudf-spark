/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.nvidia.spark.rapids

import org.scalatest.funsuite.AnyFunSuite

class AdaptiveInitialPartitionsSuite extends AnyFunSuite {
  test("GpuAdaptiveInitialPartitions scales ceilings while respecting waves and hysteresis") {
    val gib = 1024L * 1024L * 1024L
    assert(GpuAdaptiveInitialPartitions.chooseInitialPartitions(
      BigInt(82L) * gib, ceiling = 4096, cpuSlots = 32, gpuSlots = 8,
      targetBatchBytes = gib) == 82)
    assert(GpuAdaptiveInitialPartitions.chooseInitialPartitions(
      BigInt(2L) * gib, ceiling = 200, cpuSlots = 32, gpuSlots = 8,
      targetBatchBytes = gib) == 32)
    // 170 > 200 * 3 / 4 (150), so keep 200 without churn
    assert(GpuAdaptiveInitialPartitions.chooseInitialPartitions(
      BigInt(170L) * gib, ceiling = 200, cpuSlots = 32, gpuSlots = 8,
      targetBatchBytes = gib) == 200)
  }
}
