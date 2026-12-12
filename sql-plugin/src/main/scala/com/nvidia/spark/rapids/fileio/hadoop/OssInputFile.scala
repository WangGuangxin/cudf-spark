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

import java.io.{EOFException, IOException}
import java.net.URI
import java.util.OptionalLong

import scala.collection.JavaConverters._

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{IntRangeWithOffset, PerfIO, RangeWithOffset, SuffixRangeWithOffset}
import com.nvidia.spark.rapids.jni.fileio.{RapidsInputFile, SeekableInputStream}
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.Path

import org.apache.spark.sql.rapids.GpuTaskMetrics

/**
 * OSS-backed `RapidsInputFile` for Hadoop-conf-driven (non-Iceberg) reads.
 * `readVectored` and `readTail` issue direct byte-range GETs through PerfIO when
 * the underlying Hadoop OSS connector exposes a compatible store; otherwise they
 * fall back transparently to the standard `HadoopInputFile`.
 */
class OssInputFile private (
    delegate: HadoopInputFile,
    filePath: Path,
    hadoopConf: Configuration,
    knownLength: Long)
  extends RapidsInputFile {

  override def path(): String = delegate.path()

  @throws[IOException]
  override def getLength(): Long = {
    if (knownLength >= 0) knownLength else delegate.getLength()
  }

  @throws[IOException]
  override def getLastModificationTime(): OptionalLong = delegate.getLastModificationTime()

  @throws[IOException]
  override def open(): SeekableInputStream = delegate.open()

  @throws[IOException]
  override def readVectored(
      output: HostMemoryBuffer,
      copyRanges: java.util.List[RapidsInputFile.CopyRange]): Unit = {
    if (!copyRanges.isEmpty) {
      val ranges = copyRanges.asScala.map { r =>
        IntRangeWithOffset(r.getInputOffset, r.getLength, r.getOutputOffset)
      }.toSeq
      if (!tryReadWithPerfIO(output, ranges)) {
        delegate.readVectored(output, copyRanges)
      }
    }
  }

  @throws[IOException]
  override def readTail(length: Long, output: HostMemoryBuffer): Unit = {
    require(length >= 0, s"length must be non-negative, actual: $length")
    if (length > 0) {
      val fileLen = getLength()
      if (length > fileLen) {
        throw new EOFException(s"Cannot read tail of $length bytes from $filePath of size $fileLen")
      }
      val ranges = Seq[RangeWithOffset](
        SuffixRangeWithOffset(length, /* destOffset */ 0L))
      if (!tryReadWithPerfIO(output, ranges, fileLen)) {
        delegate.readTail(length, output)
      }
    }
  }

  @throws[IOException]
  private def tryReadWithPerfIO(
      output: HostMemoryBuffer,
      ranges: Seq[RangeWithOffset],
      resolvedLength: Long = knownLength): Boolean = {
    val result = PerfIO.readOssToHostMemory(
      delegate.getFileSystem, filePath, hadoopConf, output, ranges, resolvedLength)
    if (result.isDefined) {
      GpuTaskMetrics.get.recordPerfioOSSBackendOnce()
      true
    } else {
      false
    }
  }
}

object OssInputFile {
  private def normalizeOssScheme(filePath: Path): Path = {
    val uri = filePath.toUri
    val scheme = uri.getScheme
    if (scheme != null && scheme.equalsIgnoreCase("oss") && scheme != "oss") {
      new Path(URI.create("oss" + uri.toString.substring(scheme.length)))
    } else {
      filePath
    }
  }

  @throws[IOException]
  def create(filePath: Path, conf: Configuration): OssInputFile = {
    create(filePath, conf, -1L)
  }

  @throws[IOException]
  def create(filePath: Path, conf: Configuration, length: Long): OssInputFile = {
    val normalized = normalizeOssScheme(filePath)
    new OssInputFile(HadoopInputFile.create(normalized, conf), normalized, conf, length)
  }
}
