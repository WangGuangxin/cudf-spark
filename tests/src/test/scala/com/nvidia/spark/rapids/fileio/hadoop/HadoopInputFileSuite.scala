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

package com.nvidia.spark.rapids.fileio.hadoop

import java.io.EOFException
import java.nio.file.Files
import java.util.{Arrays, Collections}

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.OssParallelRangeReader
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.scalatest.funsuite.AnyFunSuite

class HadoopInputFileSuite extends AnyFunSuite {
  test("copy buffer allocation is capped by the largest range") {
    val allocationSize = OssParallelRangeReader.getCopyBufferAllocationSize(
      Arrays.asList(new CopyRange(0, 1024, 0), new CopyRange(4096, 2048, 1024)),
      8 * 1024 * 1024)

    assertResult(2048)(allocationSize)
  }

  test("configured copy buffer size still limits large ranges") {
    val allocationSize = OssParallelRangeReader.getCopyBufferAllocationSize(
      Collections.singletonList(new CopyRange(0, 16 * 1024 * 1024, 0)),
      8 * 1024 * 1024)

    assertResult(8 * 1024 * 1024)(allocationSize)
  }

  test("parallel reads copy chunked ranges to their output offsets") {
    withParallelInputFile { input =>
      withResource(HostMemoryBuffer.allocate(9, false)) { output =>
        val bytesBefore = OssParallelRangeReader.getWorkerBytesRead
        input.readVectored(output, Arrays.asList(
          new CopyRange(20, 4, 5),
          new CopyRange(7, 5, 0)))
        val actual = new Array[Byte](9)
        output.getBytes(actual, 0, 0, actual.length)
        assert(actual.toSeq == Seq[Byte](7, 8, 9, 10, 11, 20, 21, 22, 23))
        assert(OssParallelRangeReader.getWorkerBytesRead - bytesBefore >= actual.length)
      }
    }
  }

  test("overlapping output ranges preserve serial copy order") {
    withParallelInputFile { input =>
      withResource(HostMemoryBuffer.allocate(4, false)) { output =>
        input.readVectored(output, Arrays.asList(
          new CopyRange(0, 4, 0),
          new CopyRange(10, 2, 1)))
        val actual = new Array[Byte](4)
        output.getBytes(actual, 0, 0, actual.length)
        assert(actual.toSeq == Seq[Byte](0, 10, 11, 3))
      }
    }
  }

  test("a short range read surfaces an IOException") {
    withParallelInputFile { input =>
      withResource(HostMemoryBuffer.allocate(6, false)) { output =>
        intercept[EOFException] {
          input.readVectored(output, Arrays.asList(
            new CopyRange(31, 3, 0),
            new CopyRange(1, 3, 3)))
        }
      }
    }
  }

  private def withParallelInputFile(testBody: HadoopInputFile => Unit): Unit = {
    val file = Files.createTempFile("parallel-hadoop-read", ".bin")
    try {
      Files.write(file, Array.tabulate[Byte](32)(_.toByte))
      val conf = new Configuration()
      conf.setInt("parquet.read.allocation.size", 2)
      testBody(HadoopInputFile.createWithParallelReads(new Path(file.toUri), conf))
    } finally {
      Files.deleteIfExists(file)
    }
  }
}
