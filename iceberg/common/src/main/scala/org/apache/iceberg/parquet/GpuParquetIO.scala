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

package org.apache.iceberg.parquet

import java.io.{EOFException, IOException, InputStream}

import scala.util.control.NonFatal

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.IcebergInputFile
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils
import org.apache.hadoop.fs.Path
import org.apache.iceberg.io.InputFile
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.{ParquetFileReader, ParquetFileWriter}
import org.apache.iceberg.shaded.org.apache.parquet.io.{DelegatingSeekableInputStream,
  InputFile => ShadedInputFile, SeekableInputStream}

import org.apache.spark.internal.Logging

object GpuParquetIO extends Logging {
  def file(file: InputFile): ShadedInputFile = {
    GpuParquetIOAccess.file(file)
  }

  def file(file: IcebergInputFile): ShadedInputFile = {
    val length = file.getKnownLength
    if (length.isPresent) {
      GpuParquetIOAccess.file(file.getDelegate, length.getAsLong)
    } else {
      GpuParquetIOAccess.file(file.getDelegate)
    }
  }

  /**
   * Open a shaded `ParquetFileReader`. Footer caching is version-dependent and resolved via
   * `IcebergShimUtils.openParquetReader`: newer shims inject parsed metadata directly.
   */
  def openReader(
      inputFile: IcebergInputFile,
      filePath: Path,
      options: ParquetReadOptions,
      metrics: Map[String, GpuMetric]): ParquetFileReader = {
    ShimUtils.openParquetReader(inputFile, filePath, options, metrics)
  }

  def openReaderWithCachedTail(
      inputFile: IcebergInputFile,
      filePath: Path,
      options: ParquetReadOptions,
      metrics: Map[String, GpuMetric]): ParquetFileReader = {
    val length = inputFile.getKnownLength.getAsLong
    val cachedReader = try {
      ParquetFooterUtils.getOrCacheFooterBuffer(inputFile, metrics,
          ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath)).flatMap { footer =>
        withResource(footer) { buffer =>
          val tailLength = buffer.getLength - ParquetFileWriter.MAGIC.length
          if (tailLength <= 0 || tailLength > length || tailLength > Int.MaxValue) {
            None
          } else {
            val tail = new Array[Byte](tailLength.toInt)
            buffer.getBytes(tail, 0, ParquetFileWriter.MAGIC.length, tail.length)
            val cached = new FooterCachedParquetInputFile(
              file(inputFile.getDelegate), length, tail)
            Some(ParquetFileReader.open(cached, options))
          }
        }
      }
    } catch {
      case NonFatal(e) =>
        logDebug(s"Could not use the cached Iceberg Parquet footer for $filePath", e)
        None
    }
    // Without a cached footer, use Iceberg's original input adapter and filesystem length.
    // In particular, the Hadoop adapter opens the path returned by FileStatus.
    cachedReader.getOrElse(ParquetFileReader.open(file(inputFile.getDelegate), options))
  }
}

/** Serves the footer at its original offsets and opens the object only for other reads. */
private[parquet] final class FooterCachedParquetInputFile(
    underlying: => ShadedInputFile,
    length: Long,
    tail: Array[Byte]) extends ShadedInputFile {
  private val tailStart = length - tail.length
  private lazy val uncachedFile = underlying

  override def getLength: Long = length

  override def newStream(): SeekableInputStream = {
    val input = new TailCachedStream
    new DelegatingSeekableInputStream(input) {
      override def getPos: Long = {
        input.checkOpen()
        input.position
      }
      override def seek(offset: Long): Unit = {
        input.checkOpen()
        if (offset < 0 || offset > length) {
          throw new EOFException(s"Invalid Parquet file position $offset")
        }
        input.position = offset
      }
    }
  }

  private final class TailCachedStream extends InputStream {
    var position: Long = 0L
    private var remote: SeekableInputStream = _
    private var closed = false
    private val oneByte = new Array[Byte](1)

    override def read(): Int = {
      if (read(oneByte, 0, 1) == -1) -1 else oneByte(0) & 0xff
    }

    override def read(bytes: Array[Byte], offset: Int, count: Int): Int = {
      checkOpen()
      if (offset < 0 || count < 0 || offset > bytes.length - count) {
        throw new IndexOutOfBoundsException
      }
      if (count == 0) {
        return 0
      }
      if (position >= length) {
        return -1
      }
      val copied = if (position >= tailStart) {
        val size = math.min(count.toLong, length - position).toInt
        System.arraycopy(tail, (position - tailStart).toInt, bytes, offset, size)
        size
      } else {
        if (remote == null) {
          remote = uncachedFile.newStream()
        }
        if (remote.getPos != position) {
          remote.seek(position)
        }
        remote.read(bytes, offset, math.min(count.toLong, tailStart - position).toInt)
      }
      if (copied > 0) {
        position += copied
      }
      copied
    }

    override def close(): Unit = {
      if (!closed) {
        closed = true
        val stream = remote
        remote = null
        if (stream != null) {
          stream.close()
        }
      }
    }

    def checkOpen(): Unit = {
      if (closed) {
        throw new IOException("Parquet input stream is closed")
      }
    }
  }
}
