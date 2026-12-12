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

import java.io.File
import java.nio.file.Files

import com.nvidia.spark.rapids.{PerfIO, PerfIOConf}
import com.nvidia.spark.rapids.RapidsConf.ParquetFooterReaderType
import com.nvidia.spark.rapids.fileio.hadoop.HadoopFileIO
import com.nvidia.spark.rapids.shims.PartitionedFileUtilsShim
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.aliyun.oss.AdbSparkOSSFileSystem
import org.apache.parquet.hadoop.ParquetInputFormat
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.sources.GreaterThan
import org.apache.spark.sql.types.{IntegerType, StructField, StructType}

class OssParquetFooterAndFilterSuite extends AnyFunSuite with BeforeAndAfterEach {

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

  override def afterEach(): Unit = {
    PerfIO.shutdownS3Client()
    super.afterEach()
  }

  test("GpuParquetFileFilterHandler uses OSS footer prefetch and stats-only row group filtering") {
    initOssPerfIO(enabled = true)
    val spark = SparkSession.builder()
      .master("local[1]")
      .appName("OssStatsOnlyFilterTest")
      .getOrCreate()
    val tmpDir = Files.createTempDirectory("oss-stats-filter").toFile
    try {
      import spark.implicits._
      spark.range(0, 100).select($"id".cast("int").as("a"))
        .coalesce(1).write.mode("overwrite").parquet(tmpDir.getAbsolutePath)
      val parquetFile = tmpDir.listFiles()
        .find(f => f.getName.endsWith(".parquet"))
        .getOrElse(fail("Expected a written parquet file"))
      val rawBytes = Files.readAllBytes(parquetFile.toPath)

      val state = AdbSparkOSSFileSystem.reset()
      state.parquetBytes = rawBytes
      val conf = newHadoopConf()
      conf.setBoolean(ParquetInputFormat.DICTIONARY_FILTERING_ENABLED, false)
      conf.setBoolean(ParquetInputFormat.BLOOM_FILTERING_ENABLED, false)
      conf.setBoolean(ParquetInputFormat.STATS_FILTERING_ENABLED, true)

      val ossPath = "oss://bucket/test.parquet"
      val pf = PartitionedFileUtilsShim.newPartitionedFile(
        InternalRow.empty, ossPath, 0L, rawBytes.length.toLong)
      val schema = StructType(Seq(StructField("a", IntegerType, nullable = true)))
      val handler = GpuParquetFileFilterHandler(spark.sessionState.conf, Map.empty)
      val io = new HadoopFileIO(conf)

      val pruned = handler.filterBlocks(
        io, ParquetFooterReaderType.JAVA, pf, conf, Array(GreaterThan("a", 1000)), schema)
      assert(pruned.blocks.isEmpty)
      assert(state.openCalls.get() == 0)
      assert(state.rangeCalls.get() == 1)

      val kept = handler.filterBlocks(
        io, ParquetFooterReaderType.JAVA, pf, conf, Array(GreaterThan("a", 50)), schema)
      assert(kept.blocks.nonEmpty)
      assert(state.openCalls.get() == 0)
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
