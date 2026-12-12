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

package com.nvidia.spark.rapids.fileio.iceberg

import java.io.{EOFException, IOException}
import java.util.{List => JList, OptionalLong}

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{IntRangeWithOffset, OssRangeCopier, PerfIO, RangeWithOffset, SuffixRangeWithOffset}
import com.nvidia.spark.rapids.fileio.RapidsInputFiles
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.iceberg.hadoop.{HadoopInputFile => IcebergHadoopInputFile}
import org.apache.iceberg.io.InputFile

import org.apache.spark.TaskContext
import org.apache.spark.sql.rapids.GpuTaskMetrics

/**
 * OSS-backed `IcebergInputFile` that uses PerfIO direct parallel ranged GETs through
 * the Hadoop OSS connector already configured on the Iceberg table.
 */
final class IcebergOssInputFile private (
    delegate: IcebergHadoopInputFile,
    length: OptionalLong,
    fs: FileSystem,
    filePath: Path,
    hadoopConf: Configuration)
  extends IcebergInputFile(delegate, length) {

  @throws[IOException]
  override def readVectored(output: HostMemoryBuffer, ranges: JList[CopyRange]): Unit = {
    if (!ranges.isEmpty) {
      val perfRanges = ranges.asScala.map { r =>
        IntRangeWithOffset(r.getInputOffset, r.getLength, r.getOutputOffset)
      }.toSeq
      if (!tryReadWithPerfIO(output, perfRanges, getKnownLength.orElse(-1L))) {
        super.readVectored(output, ranges)
      }
    }
  }

  @throws[IOException]
  override def readTail(size: Long, output: HostMemoryBuffer): Unit = {
    require(size >= 0, s"length must be non-negative, actual: $size")
    if (size > 0) {
      val fileLen = getLength()
      if (size > fileLen) {
        throw new EOFException(s"Cannot read tail of $size bytes from $filePath of size $fileLen")
      }
      val perfRanges = Seq[RangeWithOffset](SuffixRangeWithOffset(size, /* destOffset */ 0L))
      if (!tryReadWithPerfIO(output, perfRanges, fileLen)) {
        super.readTail(size, output)
      }
    }
  }

  @throws[IOException]
  private def tryReadWithPerfIO(
      output: HostMemoryBuffer,
      ranges: Seq[RangeWithOffset],
      resolvedLength: Long): Boolean = {
    val result = PerfIO.readOssToHostMemory(
      fs, filePath, hadoopConf, output, ranges, resolvedLength)
    if (result.isDefined) {
      if (TaskContext.get() != null) {
        GpuTaskMetrics.get.recordPerfioOSSBackendOnce()
      }
      true
    } else {
      false
    }
  }
}

object IcebergOssInputFile {
  def tryCreate(inputFile: InputFile, length: OptionalLong): IcebergOssInputFile = {
    if (!RapidsInputFiles.isOssPerfEnabled()) {
      null
    } else if (inputFile.getClass != classOf[IcebergHadoopInputFile]) {
      // Wrappers may transform the bytes returned by newStream (for example, decryption).
      null
    } else {
      val hadoop = inputFile.asInstanceOf[IcebergHadoopInputFile]
      if (hadoop.nativeCryptoParameters() != null) {
        null
      } else {
        val fs = hadoop.getFileSystem()
        val path = hadoop.getPath()
        if (OssRangeCopier.supports(fs, path)) {
          new IcebergOssInputFile(hadoop, length, fs, path, hadoop.getConf())
        } else {
          null
        }
      }
    }
  }
}
