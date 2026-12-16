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

package org.apache.spark.sql.rapids

import org.scalatest.funsuite.AnyFunSuite

class AdaptiveScanSplitSuite extends AnyFunSuite {
  test("chooseParquetSplitBytes scales narrow projections up to half targetBatch and keeps waves") {
    val mib = 1024L * 1024L
    val gib = 1024L * mib
    // Narrow 3-of-23 column scan on 190 GiB caps at 512 MiB (targetBatch / 2)
    val narrow = GpuFileSourceScanExec.chooseParquetSplitBytes(
      listedBytes = 190L * gib,
      sparkSplitBytes = 128L * mib,
      minWaves = 64L,
      fullSchemaWidth = 184,
      requiredSchemaWidth = 24,
      targetBatchBytes = gib)
    assert(narrow == 512L * mib)

    // Wide full-schema scan stops around 256 MiB to avoid oversized decoded GPU batches
    val wide = GpuFileSourceScanExec.chooseParquetSplitBytes(
      listedBytes = 190L * gib,
      sparkSplitBytes = 128L * mib,
      minWaves = 64L,
      fullSchemaWidth = 184,
      requiredSchemaWidth = 184,
      targetBatchBytes = gib)
    assert(wide == 256L * mib)

    // Small 4 GiB table keeps sparkSplitBytes (128 MiB) so cluster parallelism is preserved
    val small = GpuFileSourceScanExec.chooseParquetSplitBytes(
      listedBytes = 4L * gib,
      sparkSplitBytes = 128L * mib,
      minWaves = 64L,
      fullSchemaWidth = 184,
      requiredSchemaWidth = 24,
      targetBatchBytes = gib)
    assert(small == 128L * mib)
  }
}
