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

package com.nvidia.spark.rapids.fileio

import java.io.IOException
import java.nio.charset.StandardCharsets.US_ASCII

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.hadoop.fs.aliyun.oss.AdbSparkOSSFileSystem
import org.scalatest.funsuite.AnyFunSuite

class OssFileIOSuite extends AnyFunSuite {
  test("the OSS route uses the Hadoop job configuration for reads and writes") {
    val conf = new Configuration(false)
    conf.set("fs.oss.impl", classOf[AdbSparkOSSFileSystem].getName)
    conf.setBoolean("fs.oss.impl.disable.cache", true)
    conf.setBoolean("fs.oss.test.job.config", true)
    val config = new FileIOConfig("ResolvingRapidsFileIO", FileIOConfig.IMPL_KEY,
      Map("oss.impl" -> "OssFileIO").asJava)
    val closesBefore = AdbSparkOSSFileSystem.closeCalls
    withResource(config.load(conf).asInstanceOf[ResolvingRapidsFileIO]) { io =>
      withResource(HostMemoryBuffer.allocate(4, false)) { output =>
        val path = new Path("oss://bucket/nested/a b.parquet")
        assert(!io.usesHadoop(path))
        assert(io.usesHadoop(new Path("file:///tmp/unrouted")))
        val file = io.newInputFile(path, 10)
        assert(file.getLength == 10)
        file.readTail(4, output)
        assert(bytes(output) == "6789")
        assert(AdbSparkOSSFileSystem.key == "nested/a b.parquet")
        assert(AdbSparkOSSFileSystem.start == 6 && AdbSparkOSSFileSystem.end == 9)
        assert(AdbSparkOSSFileSystem.openCalls == 0 && AdbSparkOSSFileSystem.statusCalls == 0)

        file.readVectored(output, Seq(new CopyRange(6, 2, 0), new CopyRange(0, 2, 2)).asJava)
        assert(bytes(output) == "6701")
        assert(AdbSparkOSSFileSystem.rangeCalls == 3)

        val partial = io.newInputFile("oss://bucket/partial", 10)
        partial.readVectored(output, Seq(new CopyRange(0, 2, 2), new CopyRange(6, 2, 0)).asJava)
        assert(bytes(output) == "6701")
        assert(AdbSparkOSSFileSystem.rangeCalls == 5)
        assert(AdbSparkOSSFileSystem.openCalls == 1)

        val fallback = io.newInputFile("oss://fallback/object")
        fallback.readTail(4, output)
        assert(bytes(output) == "6789")
        assert(AdbSparkOSSFileSystem.statusCalls == 1 && AdbSparkOSSFileSystem.openCalls == 2)
        assert(AdbSparkOSSFileSystem.rangeCalls == 5)
        assert(fallback.getLastModificationTime.getAsLong == 42)

        val broken = io.newInputFile("oss://bucket/read-error", 10)
        val failure = intercept[IOException] { broken.readTail(4, output) }
        assert(failure.getMessage == "OSS read failure")
        assert(AdbSparkOSSFileSystem.openCalls == 2)
      }

      val taskOutput = new Path("oss://bucket/_temporary/attempt_1/output")
      withResource(io.newOutputFile(taskOutput).create(true))(_.write(42))
      assert(AdbSparkOSSFileSystem.outputPath == taskOutput)
      assert(AdbSparkOSSFileSystem.overwrite && AdbSparkOSSFileSystem.written.size() == 1)

      val rangeCalls = AdbSparkOSSFileSystem.rangeCalls
      val statusCalls = AdbSparkOSSFileSystem.statusCalls
      val parquet = new Path("OSS://bucket/large-footer.parquet")
      val large = io.newInputFile(parquet, AdbSparkOSSFileSystem.PARQUET_LENGTH)
      withResource(ParquetFooterUtils.readFooterBufferFromInputFile(large, parquet)) { footer =>
        val footerLength = AdbSparkOSSFileSystem.FOOTER_LENGTH
        assert(footer.getLength == footerLength + 12)
        assert(footer.getByte(4) == 42 && footer.getByte(4 + footerLength - 1) == 43)
      }
      assert(AdbSparkOSSFileSystem.rangeCalls - rangeCalls == 2)
      assert(AdbSparkOSSFileSystem.start == AdbSparkOSSFileSystem.FOOTER_OFFSET)
      assert(AdbSparkOSSFileSystem.statusCalls == statusCalls)
      assert(AdbSparkOSSFileSystem.openCalls == 2)
    }
    assert(AdbSparkOSSFileSystem.closeCalls - closesBefore == 6)
  }

  private def bytes(buffer: HostMemoryBuffer): String = {
    val result = new Array[Byte](buffer.getLength.toInt)
    buffer.getBytes(result, 0, 0, result.length)
    new String(result, US_ASCII)
  }
}
