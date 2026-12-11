/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.fileio.hadoop;

import ai.rapids.cudf.HostMemoryBuffer;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;

import java.io.IOException;
import java.util.List;

/** Uses the Hadoop OSS store for exact ranges and the Hadoop stream as a fallback. */
final class OssInputFile extends HadoopInputFile {
    private final OssDirectRangeReader directReader;

    OssInputFile(Path path, FileSystem fs, long length, int copyBufferSize) {
        super(path, fs, copyBufferSize, length);
        directReader = OssDirectRangeReader.create(fs, path);
    }

    @Override
    public void readTail(long size, HostMemoryBuffer output) throws IOException {
        OssDirectRangeReader.readTail(this, size, output);
    }

    @Override
    public void readVectored(HostMemoryBuffer output, List<CopyRange> ranges) throws IOException {
        int completed = OssDirectRangeReader.readRanges(directReader, output, ranges);
        if (completed < ranges.size()) {
            super.readVectored(output, ranges.subList(completed, ranges.size()));
        }
    }
}
