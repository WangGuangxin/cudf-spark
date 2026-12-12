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

package com.nvidia.spark.rapids.fileio

import java.io.IOException
import java.nio.charset.StandardCharsets.US_ASCII
import java.util.concurrent.CountDownLatch

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{PerfIO, PerfIOConf}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.hadoop.{HadoopFileIO, HadoopInputFile, OssInputFile}
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.hadoop.fs.aliyun.oss.AdbSparkOSSFileSystem
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf

class OssInputFileSuite extends AnyFunSuite with BeforeAndAfterEach {

  private def newHadoopConf(): Configuration = {
    val conf = new Configuration(false)
    conf.set("fs.oss.impl", classOf[AdbSparkOSSFileSystem].getName)
    conf.setBoolean("fs.oss.impl.disable.cache", true)
    conf
  }

  private def initOssPerfIO(enabled: Boolean): Unit = {
    val sparkConf = new SparkConf(false)
    sparkConf.set("spark.cudf.perfio.s3.enabled", "false")
    sparkConf.set("spark.cudf.perfio.gcs.enabled", "false")
    sparkConf.set("spark.cudf.perfio.oss.enabled", enabled.toString)
    PerfIO.initS3Client(PerfIOConf(sparkConf))
  }

  private def bytes(buffer: HostMemoryBuffer): String = {
    val result = new Array[Byte](buffer.getLength.toInt)
    buffer.getBytes(result, 0, 0, result.length)
    new String(result, US_ASCII)
  }

  override def afterEach(): Unit = {
    PerfIO.shutdownS3Client()
    super.afterEach()
  }

  test("HadoopFileIO routes oss paths to OssInputFile only when OSS PerfIO is enabled") {
    AdbSparkOSSFileSystem.reset()
    val conf = newHadoopConf()
    val io = new HadoopFileIO(conf)

    initOssPerfIO(enabled = false)
    assert(!RapidsInputFiles.isOssPerfEnabled())
    assert(io.newInputFile("oss://bucket/data.parquet").isInstanceOf[HadoopInputFile])

    initOssPerfIO(enabled = true)
    assert(RapidsInputFiles.isOssPerfEnabled())
    assert(io.newInputFile("oss://bucket/data.parquet").isInstanceOf[OssInputFile])
    assert(io.newInputFile("OSS://bucket/data.parquet", 16L).isInstanceOf[OssInputFile])
  }

  test("OssInputFile uses PerfIO parallel range GETs and falls back cleanly") {
    initOssPerfIO(enabled = true)
    val state = AdbSparkOSSFileSystem.reset()
    val conf = newHadoopConf()
    val io = new HadoopFileIO(conf)

    withResource(HostMemoryBuffer.allocate(6, false)) { output =>
      val path = new Path("oss://bucket/nested/a b.parquet")
      val file = io.newInputFile(path, 16L)
      assert(file.getLength == 16L)
      file.readTail(6, output)
      assert(bytes(output) == "ABCDEF")
      assert(state.key == "nested/a b.parquet")
      assert(state.start == 10 && state.end == 15)
      assert(state.openCalls.get() == 0 && state.statusCalls.get() == 0)

      state.concurrencyBarrier = new CountDownLatch(3)
      file.readVectored(output, Seq(
        new CopyRange(0, 2, 0),
        new CopyRange(10, 2, 2),
        new CopyRange(14, 2, 4)
      ).asJava)
      state.concurrencyBarrier = null
      assert(bytes(output) == "01ABEF")
      assert(state.maxConcurrentRanges.get() >= 2)
      assert(state.openCalls.get() == 0)
    }

    withResource(HostMemoryBuffer.allocate(4, false)) { output =>
      val fallback = io.newInputFile("oss://fallback/object")
      fallback.readTail(4, output)
      assert(bytes(output) == "CDEF")
      assert(state.statusCalls.get() >= 1 && state.openCalls.get() >= 1)

      val broken = io.newInputFile("oss://bucket/read-error", 16L)
      val err = intercept[IOException] { broken.readTail(4, output) }
      assert(err.getMessage.contains("OSS read failure"))
    }
  }

  test("OssInputFile reads large Parquet footers through PerfIO without HEAD RPC") {
    initOssPerfIO(enabled = true)
    val state = AdbSparkOSSFileSystem.reset()
    val conf = newHadoopConf()
    val io = new HadoopFileIO(conf)

    val parquet = new Path("OSS://bucket/large-footer.parquet")
    val large = io.newInputFile(parquet, AdbSparkOSSFileSystem.PARQUET_LENGTH)
    withResource(ParquetFooterUtils.readFooterBufferFromInputFile(large, parquet)) { footer =>
      assert(footer.getLength == AdbSparkOSSFileSystem.FOOTER_LENGTH + 12)
      assert(footer.getByte(4) == 42.toByte)
      assert(footer.getByte(4 + AdbSparkOSSFileSystem.FOOTER_LENGTH - 1) == 43.toByte)
    }
    assert(state.statusCalls.get() == 0)
    assert(state.openCalls.get() == 0)
    assert(state.rangeCalls.get() == 2)
  }
}
