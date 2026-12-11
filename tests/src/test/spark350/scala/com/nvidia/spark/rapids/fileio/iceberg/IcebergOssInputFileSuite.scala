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

import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets.US_ASCII
import java.nio.file.Files

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.commons.io.FileUtils
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.hadoop.fs.aliyun.oss.AdbSparkOSSFileSystem
import org.apache.iceberg.encryption.NativeFileCryptoParameters
import org.apache.iceberg.hadoop.HadoopInputFile
import org.apache.iceberg.io.{FileIO, InputFile, OutputFile}
import org.apache.iceberg.parquet.GpuParquetIO
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.parquet.example.data.simple.SimpleGroupFactory
import org.apache.parquet.hadoop.example.ExampleParquetWriter
import org.apache.parquet.schema.MessageTypeParser
import org.scalatest.funsuite.AnyFunSuite

class IcebergOssInputFileSuite extends AnyFunSuite {
  private val location = "oss://iceberg-suite/"

  private def withFileSystem[T](f: FileSystem => T): T = {
    val conf = new Configuration(false)
    conf.set("fs.oss.impl", classOf[AdbSparkOSSFileSystem].getName)
    conf.setBoolean("fs.oss.test.job.config", true)
    withResource(FileSystem.newInstance(new Path(location).toUri, conf))(f)
  }

  private def icebergFileIO(fs: FileSystem): FileIO = new FileIO {
    override def newInputFile(path: String): InputFile =
      HadoopInputFile.fromPath(new Path(path), fs)

    override def newInputFile(path: String, length: Long): InputFile =
      HadoopInputFile.fromPath(new Path(path), length, fs)

    override def newOutputFile(path: String): OutputFile = fail(s"Unexpected output $path")
    override def deleteFile(path: String): Unit = fail(s"Unexpected delete $path")
  }

  test("OSS reads reuse Iceberg's filesystem and planned length, with stream fallback") {
    val state = AdbSparkOSSFileSystem.reset()
    withFileSystem { fs =>
      val tableIO = icebergFileIO(fs)
      val io = new IcebergFileIO(tableIO, true)
      val file = io.newInputFile(location + "partial", 10)
      assert(file.isInstanceOf[IcebergOssInputFile])
      assert(file.getLength == 10)
      assert(file.getDelegate.asInstanceOf[HadoopInputFile].getFileSystem eq fs)
      withResource(HostMemoryBuffer.allocate(4, false)) { output =>
        file.readVectored(output, Seq(new CopyRange(0, 2, 2), new CopyRange(6, 2, 0)).asJava)
        val bytes = new Array[Byte](4)
        output.getBytes(bytes, 0, 0, 4)
        assert(new String(bytes, US_ASCII) == "6701")
        assert(state.rangeCalls == 2 && state.openCalls == 1 && state.statusCalls == 0)
        val ordinary = new IcebergFileIO(tableIO).newInputFile(location + "part", 10)
        ordinary.readTail(4, output)
        assert(state.rangeCalls == 2 && state.openCalls == 2)
      }
    }
    assert(state.closeCalls == 1)
  }

  test("native encryption retains the original Iceberg input") {
    AdbSparkOSSFileSystem.reset()
    withFileSystem { fs =>
      val delegate = HadoopInputFile.fromPath(new Path(location + "encrypted"), 10, fs)
      val crypto = NativeFileCryptoParameters.create(ByteBuffer.wrap(new Array[Byte](16))).build()
      delegate.setNativeCryptoParameters(crypto)
      assert(IcebergOssInputFile.tryCreate(delegate, java.util.OptionalLong.of(10)) == null)
    }
  }

  test("the legacy shaded Parquet reader opens an OSS footer without a metadata or stream request") {
    val state = AdbSparkOSSFileSystem.reset()
    val schema = MessageTypeParser.parseMessageType("message oss { required int32 id; }")
    val dir = Files.createTempDirectory("iceberg-oss-footer")
    try {
      val local = dir.resolve("part.parquet")
      withResource(ExampleParquetWriter.builder(new Path(local.toUri)).withType(schema).build()) {
        writer => writer.write(new SimpleGroupFactory(schema).newGroup().append("id", 42))
      }
      state.icebergParquet = Files.readAllBytes(local)
      withFileSystem { fs =>
        val io = new IcebergFileIO(icebergFileIO(fs), true)
        val file = io.newInputFile(location + "iceberg.parquet", state.icebergParquet.length)
          .asInstanceOf[IcebergOssInputFile]
        withResource(GpuParquetIO.openOssReader(file, new Path(file.path()),
            ParquetReadOptions.builder().build(), Map.empty)) { reader =>
          assert(reader.getFooter.getFileMetaData.getSchema.getName == "oss")
          assert(reader.getRowGroups.size() == 1)
        }
        assert(state.rangeCalls == 1)
        assert(state.statusCalls == 0 && state.openCalls == 0)
      }
    } finally {
      FileUtils.deleteDirectory(dir.toFile)
    }
  }
}
