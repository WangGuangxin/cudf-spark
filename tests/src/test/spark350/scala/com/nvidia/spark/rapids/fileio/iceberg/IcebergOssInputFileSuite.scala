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
{"spark":["350"],"carryForward":"all"}
{"spark":["400","411"],"carryForward":"sameMinor"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.fileio.iceberg

import java.io.File
import java.nio.charset.StandardCharsets.US_ASCII
import java.nio.file.Files
import java.util.concurrent.CountDownLatch

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{PerfIO, PerfIOConf}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path
import org.apache.hadoop.fs.aliyun.oss.AdbSparkOSSFileSystem
import org.apache.iceberg.hadoop.HadoopFileIO
import org.apache.iceberg.io.{InputFile, SeekableInputStream}
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession

class IcebergOssInputFileSuite extends AnyFunSuite with BeforeAndAfterEach {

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

  test("IcebergFileIO uses IcebergOssInputFile when OSS PerfIO is enabled") {
    val state = AdbSparkOSSFileSystem.reset()
    val conf = newHadoopConf()
    val hadoopIo = new HadoopFileIO(conf)
    val io = new IcebergFileIO(hadoopIo)

    initOssPerfIO(enabled = false)
    assert(!io.newInputFile("oss://bucket/data.parquet", 16L).isInstanceOf[IcebergOssInputFile])

    initOssPerfIO(enabled = true)
    val file = io.newInputFile("oss://bucket/data.parquet", 16L)
    assert(file.isInstanceOf[IcebergOssInputFile])
    assert(file.getLength == 16L)

    withResource(HostMemoryBuffer.allocate(6, false)) { out =>
      file.readTail(6, out)
      assert(bytes(out) == "ABCDEF")
      assert(state.statusCalls.get() == 0 && state.openCalls.get() == 0)

      state.concurrencyBarrier = new CountDownLatch(3)
      file.readVectored(out, Seq(
        new CopyRange(0, 2, 0),
        new CopyRange(10, 2, 2),
        new CopyRange(14, 2, 4)
      ).asJava)
      state.concurrencyBarrier = null
      assert(bytes(out) == "01ABEF")
      assert(state.maxConcurrentRanges.get() >= 2)
      assert(state.openCalls.get() == 0)
    }

    // Unsupported store falls back to plain IcebergInputFile
    assert(!io.newInputFile("oss://fallback/data.parquet", 16L).isInstanceOf[IcebergOssInputFile])

    // Wrapped/decrypting InputFile is never bypassed
    val wrapped = new InputFile {
      private val inner = hadoopIo.newInputFile("oss://bucket/data.parquet", 16L)
      override def getLength: Long = inner.getLength
      override def newStream(): SeekableInputStream = inner.newStream()
      override def location(): String = inner.location()
      override def exists(): Boolean = inner.exists()
    }
    assert(IcebergOssInputFile.tryCreate(wrapped, java.util.OptionalLong.of(16L)) == null)
  }

  test("GpuParquetIO.openOssReader serves cached OSS footer without opening Hadoop stream") {
    initOssPerfIO(enabled = true)
    val spark = SparkSession.builder()
      .master("local[1]")
      .appName("IcebergOssFooterReaderTest")
      .getOrCreate()
    val tmpDir = Files.createTempDirectory("iceberg-oss-footer").toFile
    try {
      spark.range(0, 20).toDF("id").coalesce(1).write.mode("overwrite")
        .parquet(tmpDir.getAbsolutePath)
      val parquetFile = tmpDir.listFiles()
        .find(f => f.getName.endsWith(".parquet"))
        .getOrElse(fail("Expected a written parquet file"))
      val rawBytes = Files.readAllBytes(parquetFile.toPath)

      val state = AdbSparkOSSFileSystem.reset()
      state.parquetBytes = rawBytes
      val conf = newHadoopConf()
      val io = new IcebergFileIO(new HadoopFileIO(conf))
      val ossPath = "oss://bucket/test.parquet"
      val inputFile = io.newInputFile(ossPath, rawBytes.length.toLong)
        .asInstanceOf[IcebergOssInputFile]

      withResource(GpuParquetIO.openOssReader(
        inputFile, new Path(ossPath), ParquetReadOptions.builder().build(), Map.empty)) { reader =>
        assert(reader.getRecordCount == 20L)
        assert(reader.getRowGroups.size() == 1)
      }
      assert(state.statusCalls.get() == 0)
      assert(state.openCalls.get() == 0)
      assert(state.rangeCalls.get() == 1)
    } finally {
      deleteRecursively(tmpDir)
      spark.stop()
    }
  }

  private def deleteRecursively(file: File): Unit = {
    if (file.isDirectory) {
      Option(file.listFiles()).foreach(_.foreach(deleteRecursively))
    }
    file.delete()
  }
}
