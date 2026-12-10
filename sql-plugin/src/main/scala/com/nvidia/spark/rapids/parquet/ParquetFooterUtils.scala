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

import java.io.EOFException
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.util.Arrays

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.{GpuMetric, HostAlloc, NoopMetric, NvtxRegistry, PerfIO, RapidsConf}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.filecache.FileCache
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile
import org.apache.hadoop.fs.Path
import org.apache.parquet.hadoop.ParquetFileWriter.MAGIC

/**
 * Shared helpers for reading and caching Parquet footer bytes.
 *
 * The buffer produced here is framed as `MAGIC + footer + footerLen + MAGIC`, i.e. a self-contained
 * mini Parquet tail that can be fed directly to `ParquetFileReader.readFooter` via an
 * `HMBInputFile`.
 */
object ParquetFooterUtils {
  val FooterLengthSize: Int = java.lang.Integer.BYTES
  private val InitialTailSize = 16 * 1024
  private val ParquetMagicEncrypted = "PARE".getBytes(StandardCharsets.US_ASCII)

  def verifyParquetMagic(filePath: Path, magic: Array[Byte]): Unit = {
    if (!Arrays.equals(MAGIC, magic)) {
      if (Arrays.equals(ParquetMagicEncrypted, magic)) {
        throw new RuntimeException("The GPU does not support reading encrypted Parquet files. " +
          s"To read encrypted or columnar encrypted files, disable the GPU Parquet reader via " +
          s"${RapidsConf.ENABLE_PARQUET_READ.key}.")
      } else {
        throw new RuntimeException(s"$filePath is not a Parquet file. Expected magic number " +
          s"at tail ${Arrays.toString(MAGIC)} but found ${Arrays.toString(magic)}")
      }
    }
  }

  def readBytesFromBuffer(buffer: HostMemoryBuffer, offset: Long, length: Int): Array[Byte] = {
    val bytes = new Array[Byte](length)
    buffer.getBytes(bytes, 0, offset, length)
    bytes
  }

  def footerIndex(
      filePath: Path,
      fileLen: Long,
      footerLength: Int,
      footerLengthSize: Int): Long = {
    val footerLengthIndex = fileLen - footerLengthSize - MAGIC.length
    val idx = footerLengthIndex - footerLength
    if (idx < MAGIC.length || idx >= footerLengthIndex) {
      throw new RuntimeException(s"corrupted file $filePath: the footer index is not within " +
        s"the file: $idx")
    }
    idx
  }

  /**
   * Use the size from Spark's file listing to read the footer and its trailer together. If the
   * footer is larger than the first read, keep the bytes already fetched and read only its prefix.
   * On an invalid trailer or a short read, let the caller retry with the current filesystem size.
   */
  private[rapids] def readFooterWithPlannedSize(
      inputFile: RapidsInputFile,
      fileSize: Long): Option[HostMemoryBuffer] = {
    val trailerSize = FooterLengthSize + MAGIC.length
    if (fileSize < MAGIC.length + trailerSize) {
      None
    } else {
      try {
        NvtxRegistry.PARQUET_READ_FOOTER_BYTES {
          val tailSize = math.min(fileSize, InitialTailSize.toLong).toInt
          withResource(HostAlloc.alloc(tailSize, preferPinned = false)) { tail =>
            withResource(inputFile.open()) { stream =>
              stream.seek(fileSize - tailSize)
              tail.copyFromStream(0, stream, tailSize)
            }
            val trailerOffset = tailSize - trailerSize
            val footerSize = tail.asByteBuffer(trailerOffset, FooterLengthSize)
              .order(ByteOrder.LITTLE_ENDIAN).getInt()
            val magic = readBytesFromBuffer(tail, tailSize - MAGIC.length, MAGIC.length)
            if (!Arrays.equals(magic, MAGIC) || footerSize <= 0 ||
                footerSize.toLong > fileSize - trailerSize - MAGIC.length) {
              None
            } else {
              val footerAndTrailerSize = footerSize.toLong + trailerSize
              val suffixSize = math.min(footerAndTrailerSize, tailSize.toLong)
              val prefixSize = footerAndTrailerSize - suffixSize
              val out = HostAlloc.alloc(MAGIC.length + footerAndTrailerSize, preferPinned = false)
              closeOnExcept(out) { _ =>
                out.setBytes(0, MAGIC, 0, MAGIC.length)
                if (prefixSize > 0) {
                  withResource(inputFile.open()) { stream =>
                    stream.seek(fileSize - footerAndTrailerSize)
                    out.copyFromStream(MAGIC.length, stream, prefixSize)
                  }
                }
                out.copyFromHostBuffer(
                  MAGIC.length + prefixSize, tail, tailSize - suffixSize, suffixSize)
                Some(out)
              }
            }
          }
        }
      } catch {
        case _: EOFException => None
      }
    }
  }

  /**
   * Read the Parquet footer bytes directly from a `RapidsInputFile` into a framed
   * `MAGIC + footer + footerLen + MAGIC` `HostMemoryBuffer`.
   */
  def readFooterBufferFromInputFile(
      inputFile: RapidsInputFile,
      filePath: Path): HostMemoryBuffer = {
    NvtxRegistry.PARQUET_READ_FOOTER_BYTES {
      PerfIO.readParquetFooterBuffer(inputFile, filePath, verifyParquetMagic)
    }
  }

  /**
   * Return a framed footer buffer (`MAGIC + footer + footerLen + MAGIC`) for `inputFile`,
   * serving from `FileCache` when present and populating the cache on miss. The `readFooterBuffer`
   * thunk is only evaluated on a miss and must return a buffer with the same framing.
   */
  def getFooterBuffer(
      inputFile: RapidsInputFile,
      metrics: Map[String, GpuMetric],
      readFooterBuffer: => HostMemoryBuffer): HostMemoryBuffer = {
    getOrCacheFooterBuffer(inputFile, metrics, readFooterBuffer).getOrElse {
      closeOnExcept(readFooterBuffer) { footer =>
        metrics.getOrElse(GpuMetric.FILECACHE_FOOTER_MISSES_SIZE, NoopMetric) += footer.getLength
        footer
      }
    }
  }

  /** Reads the footer only if the cache has it or grants a population token. */
  def getOrCacheFooterBuffer(
      inputFile: RapidsInputFile,
      metrics: Map[String, GpuMetric],
      readFooterBuffer: => HostMemoryBuffer): Option[HostMemoryBuffer] = {
    FileCache.get.getFooter(inputFile).map { footer =>
      metrics.getOrElse(GpuMetric.FILECACHE_FOOTER_HITS, NoopMetric) += 1
      metrics.getOrElse(GpuMetric.FILECACHE_FOOTER_HITS_SIZE, NoopMetric) += footer.getLength
      footer
    }.orElse {
      metrics.getOrElse(GpuMetric.FILECACHE_FOOTER_MISSES, NoopMetric) += 1
      val cacheToken = FileCache.get.startFooterCache(inputFile)
      cacheToken.map { token =>
        var needTokenCancel = true
        try {
          closeOnExcept(readFooterBuffer) { footer =>
            metrics.getOrElse(GpuMetric.FILECACHE_FOOTER_MISSES_SIZE, NoopMetric) +=
              footer.getLength
            token.complete(footer.slice(0, footer.getLength))
            needTokenCancel = false
            footer
          }
        } finally {
          if (needTokenCancel) {
            token.cancel()
          }
        }
      }
    }
  }
}
