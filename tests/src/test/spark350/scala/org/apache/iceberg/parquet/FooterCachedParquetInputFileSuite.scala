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

/*** spark-rapids-shim-json-lines
{"spark": "350"}
{"spark": "351"}
{"spark": "352"}
{"spark": "353"}
{"spark": "354"}
{"spark": "355"}
{"spark": "356"}
{"spark": "357"}
{"spark": "358"}
{"spark": "359"}
{"spark": "400"}
{"spark": "401"}
{"spark": "402"}
{"spark": "403"}
{"spark": "404"}
{"spark": "411"}
{"spark": "412"}
{"spark": "413"}
spark-rapids-shim-json-lines ***/
package org.apache.iceberg.parquet

import java.io.{ByteArrayInputStream, EOFException}

import com.nvidia.spark.rapids.Arm.withResource
import org.apache.iceberg.shaded.org.apache.parquet.io.{DelegatingSeekableInputStream, InputFile,
  SeekableInputStream}
import org.scalatest.funsuite.AnyFunSuite

class FooterCachedParquetInputFileSuite extends AnyFunSuite {
  private class CountingInputFile extends InputFile {
    var opens = 0
    var closes = 0

    override def getLength: Long = 6L

    private class CountingStream extends ByteArrayInputStream(Array[Byte](1, 2, 3, 90, 90, 90)) {
      def seek(offset: Long): Unit = { pos = offset.toInt }
      def position: Long = pos
      override def close(): Unit = { closes += 1 }
    }

    override def newStream(): SeekableInputStream = {
      opens += 1
      val stream = new CountingStream
      new DelegatingSeekableInputStream(stream) {
        override def getPos: Long = stream.position
        override def seek(offset: Long): Unit = stream.seek(offset)
      }
    }
  }

  test("footer reads keep file-relative offsets without opening the delegate") {
    val underlying = new CountingInputFile
    val input = new FooterCachedParquetInputFile(underlying, 6L, Array[Byte](4, 5, 6))
    withResource(input.newStream()) { stream =>
      stream.seek(4L)
      assert(stream.getPos == 4L)
      assert(stream.read() == 5)
      assert(stream.read() == 6)
      assert(stream.read() == -1)
    }
    assert(underlying.opens == 0)
  }

  test("a read across the cached tail boundary uses both sources on one stream") {
    val underlying = new CountingInputFile
    val input = new FooterCachedParquetInputFile(underlying, 6L, Array[Byte](4, 5, 6))
    withResource(input.newStream()) { stream =>
      stream.seek(1L)
      val output = new Array[Byte](5)
      stream.readFully(output)
      assert(output.toSeq == Seq[Byte](2, 3, 4, 5, 6))
      stream.seek(0L)
      assert(stream.read() == 1)
      intercept[EOFException] { stream.seek(7L) }
    }
    assert(underlying.opens == 1)
    assert(underlying.closes == 1)
  }
}
