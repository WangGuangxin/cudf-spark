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

package com.nvidia.spark.rapids.fileio.iceberg;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.fileio.hadoop.OssDirectRangeReader;
import org.apache.iceberg.hadoop.HadoopInputFile;
import org.apache.iceberg.io.InputFile;

import java.io.IOException;
import java.util.List;
import java.util.OptionalLong;

/** Uses the OSS connector already selected by the Iceberg table for reads. */
public final class IcebergOssInputFile extends IcebergInputFile {
  private final OssDirectRangeReader reader;

  private IcebergOssInputFile(InputFile delegate, OptionalLong length, OssDirectRangeReader reader) {
    super(delegate, length);
    this.reader = reader;
  }

  static IcebergOssInputFile tryCreate(InputFile inputFile, OptionalLong length) {
    // Wrappers may transform the bytes returned by newStream (for example, decryption).
    if (inputFile.getClass() != HadoopInputFile.class) {
      return null;
    }
    HadoopInputFile hadoop = (HadoopInputFile) inputFile;
    if (hadoop.nativeCryptoParameters() != null) {
      return null;
    }
    OssDirectRangeReader reader = OssDirectRangeReader.create(
        hadoop.getFileSystem(), hadoop.getPath());
    return reader == null ? null : new IcebergOssInputFile(hadoop, length, reader);
  }

  @Override
  public void readTail(long size, HostMemoryBuffer output) throws IOException {
    OssDirectRangeReader.readTail(this, size, output);
  }

  @Override
  public void readVectored(HostMemoryBuffer output, List<CopyRange> ranges) throws IOException {
    int completed = OssDirectRangeReader.readRanges(reader, output, ranges);
    if (completed < ranges.size()) {
      super.readVectored(output, ranges.subList(completed, ranges.size()));
    }
  }
}
