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

import java.io.EOFException;
import java.io.IOException;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/** Uses the Hadoop OSS store for exact ranges and the Hadoop stream as a fallback. */
final class OssInputFile extends HadoopInputFile {
    private final OssDirectRangeReader directReader;

    OssInputFile(Path path, FileSystem fs, long length, int copyBufferSize) {
        super(path, fs, copyBufferSize, length);
        directReader = OssDirectRangeReader.create(fs, path);
    }

    @Override
    public void readTail(long size, HostMemoryBuffer output) throws IOException {
        Objects.requireNonNull(output, "output");
        if (size < 0 || size > output.getLength()) {
            throw new IllegalArgumentException("Invalid destination size for OSS tail read");
        }
        if (size == 0) {
            return;
        }
        long fileLength = getLength();
        if (size > fileLength) {
            throw new EOFException("Cannot read a tail larger than the OSS object");
        }
        readVectored(output, Collections.singletonList(new CopyRange(fileLength - size, size, 0)));
    }

    @Override
    public void readVectored(HostMemoryBuffer output, List<CopyRange> ranges) throws IOException {
        long outputSize = output.getLength();
        boolean hasBytesToRead = false;
        for (CopyRange range : ranges) {
            long input = range.getInputOffset();
            long size = range.getLength();
            long destination = range.getOutputOffset();
            if (input < 0 || size < 0 || input > Long.MAX_VALUE - size || destination < 0
                    || size > outputSize - destination) {
                throw new IllegalArgumentException("Invalid OSS copy range");
            }
            hasBytesToRead |= size > 0;
        }
        if (!hasBytesToRead) {
            return;
        }
        int completed = 0;
        if (directReader != null) {
            for (CopyRange range : ranges) {
                if (range.getLength() > 0 && !directReader.tryRead(output, range)) {
                    break;
                }
                completed++;
            }
        }
        if (completed < ranges.size()) {
            super.readVectored(output, ranges.subList(completed, ranges.size()));
        }
    }
}
