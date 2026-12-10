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

package com.nvidia.spark.rapids.parquet

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.Files

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.hadoop.HadoopInputFile
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.parquet.hadoop.ParquetFileWriter.MAGIC
import org.scalatest.funsuite.AnyFunSuite

class ParquetFooterReadSuite extends AnyFunSuite {
  Seq(512, 35 * 1024).foreach { footerSize =>
    test(s"read a $footerSize byte footer using the planned file length") {
      withFooterFile(footerSize) { (input, fileSize, trailer) =>
        val result = ParquetFooterUtils.readFooterWithPlannedSize(input, fileSize)
        assert(result.isDefined)
        withResource(result.get) { buffer =>
          assert(buffer.getLength == MAGIC.length + trailer.length)
          assert(ParquetFooterUtils.readBytesFromBuffer(buffer, 0, MAGIC.length)
            .sameElements(MAGIC))
          assert(ParquetFooterUtils.readBytesFromBuffer(buffer, MAGIC.length, trailer.length)
            .sameElements(trailer))
        }
      }
    }
  }

  test("let the reader retry when the planned length is stale") {
    withFooterFile(512) { (input, fileSize, _) =>
      assert(ParquetFooterUtils.readFooterWithPlannedSize(input, fileSize - 1).isEmpty)
      assert(ParquetFooterUtils.readFooterWithPlannedSize(input, fileSize + 1).isEmpty)
    }
  }

  private def withFooterFile(footerSize: Int)(
      f: (HadoopInputFile, Long, Array[Byte]) => Unit): Unit = {
    val file = Files.createTempFile("parquet-footer", ".parquet")
    val trailerSize = ParquetFooterUtils.FooterLengthSize + MAGIC.length
    val trailer = ByteBuffer.allocate(footerSize + trailerSize).order(ByteOrder.LITTLE_ENDIAN)
      .put(Array.tabulate[Byte](footerSize)(i => (i % 251).toByte))
      .putInt(footerSize).put(MAGIC).array()
    try {
      val content = MAGIC ++ new Array[Byte](32 * 1024) ++ trailer
      Files.write(file, content)
      val input = HadoopInputFile.create(new Path(file.toUri), new Configuration())
      f(input, content.length.toLong, trailer)
    } finally {
      Files.deleteIfExists(file)
    }
  }
}
