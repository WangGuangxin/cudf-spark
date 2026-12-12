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

import java.io.{EOFException, InputStream, IOException}

import scala.collection.JavaConverters._
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.GpuMetric
import com.nvidia.spark.rapids.fileio.iceberg.{IcebergInputFile, IcebergOssInputFile}
import com.nvidia.spark.rapids.iceberg.ShimUtils
import com.nvidia.spark.rapids.parquet.ParquetFooterUtils
import org.apache.hadoop.fs.Path
import org.apache.iceberg.Schema
import org.apache.iceberg.io.InputFile
import org.apache.iceberg.mapping.NameMapping
import org.apache.iceberg.shaded.org.apache.parquet.ParquetReadOptions
import org.apache.iceberg.shaded.org.apache.parquet.hadoop.{ParquetFileReader, ParquetFileWriter}
import org.apache.iceberg.shaded.org.apache.parquet.io.{DelegatingSeekableInputStream,
  InputFile => ShadedInputFile, SeekableInputStream}
import org.apache.iceberg.shaded.org.apache.parquet.schema.{GroupType => ShadedGroupType,
  MessageType => ShadedMessageType, OriginalType, Type => ShadedType}

import org.apache.spark.internal.Logging

object GpuParquetIO extends Logging {
  /**
   * Retain a physical carrier for deletion-vector reads with no projected data columns.
   * Only its row count is used. Preserve repetition, field IDs and LIST/MAP shapes, but use
   * ordinary groups for logical leaves such as Variant so no value reconstruction is needed.
   *
   * @param fileSchema physical Parquet schema with field IDs already assigned
   * @return a nonempty physical projection whose temporary column is discarded after reading
   */
  def projectRowCountSchema(fileSchema: ShadedMessageType): ShadedMessageType = {
    def project(field: ShadedType, mapEntries: Boolean = false): ShadedType = {
      if (field.isPrimitive) {
        field
      } else {
        val group = field.asGroupType()
        val fields = group.getFields.asScala
        val children = group.getOriginalType match {
          case OriginalType.MAP => fields.map(project(_, mapEntries = true))
          case OriginalType.MAP_KEY_VALUE if fields.size == 1 =>
            fields.map(project(_, mapEntries = true))
          case OriginalType.MAP_KEY_VALUE => fields.map(project(_))
          case _ if mapEntries => fields.map(project(_))
          case _ => fields.take(1).map(project(_))
        }
        // Preserve LIST/MAP annotations, but use an ordinary group for VARIANT. Its first
        // physical child (normally metadata) needs no reconstruction, even for shredded input.
        val projected = if (group.getOriginalType == null) {
          new ShadedGroupType(group.getRepetition, group.getName, children.asJava)
        } else {
          group.withNewFields(children.asJava)
        }
        Option(group.getId).map(id => projected.withId(id.intValue())).getOrElse(projected)
      }
    }

    new ShadedMessageType(fileSchema.getName, project(fileSchema.getType(0)))
  }

  /**
   * Assign field IDs where needed and prune a Parquet schema to the required Iceberg schema.
   * Execution uses this projection for files with IDs, a name mapping, or fallback IDs.
   * Prepare the schema after ID assignment and before pruning it to the requested columns.
   *
   * @param fileSchema physical Parquet schema
   * @param requiredSchema Iceberg schema to project
   * @param nameMapping optional mapping used when the file schema has no field IDs
   * @param prepareSchema validate and normalize requested fields before Iceberg pruning
   * @return the prepared schema with field IDs and the pruned schema, in that order
   */
  def projectAndPruneSchema(
      fileSchema: ShadedMessageType,
      requiredSchema: Schema,
      nameMapping: Option[NameMapping],
      prepareSchema: ShadedMessageType => ShadedMessageType = schema => schema):
      (ShadedMessageType, ShadedMessageType) = {
    if (ParquetSchemaUtil.hasIds(fileSchema)) {
      val prepared = prepareSchema(fileSchema)
      (prepared, ShimUtils.pruneColumns(prepared, requiredSchema, false))
    } else if (nameMapping.isDefined) {
      val typeWithIds = prepareSchema(
        ParquetSchemaUtil.applyNameMapping(fileSchema, nameMapping.get))
      (typeWithIds, ShimUtils.pruneColumns(typeWithIds, requiredSchema, false))
    } else {
      val typeWithIds = prepareSchema(ParquetSchemaUtil.addFallbackIds(fileSchema))
      (typeWithIds, ShimUtils.pruneColumns(typeWithIds, requiredSchema, true))
    }
  }

  def file(file: InputFile): ShadedInputFile = {
    GpuParquetIOAccess.file(file)
  }

  /**
   * Open a shaded `ParquetFileReader`. Footer caching is version-dependent and resolved via
   * `IcebergShimUtils.openParquetReader`: 1.10.x overrides it to cache via `FileCache`, while
   * 1.6.x / 1.9.x inherit the no-cache default (their shaded parquet has no way to inject a
   * pre-parsed footer).
   */
  def openReader(
      inputFile: IcebergInputFile,
      filePath: Path,
      options: ParquetReadOptions,
      metrics: Map[String, GpuMetric]): ParquetFileReader = {
    ShimUtils.openParquetReader(inputFile, filePath, options, metrics)
  }

  /** Supplies an in-memory footer to Iceberg versions without a parsed-footer constructor. */
  def openOssReader(
      inputFile: IcebergOssInputFile,
      filePath: Path,
      options: ParquetReadOptions,
      metrics: Map[String, GpuMetric]): ParquetFileReader = {
    val reader = try {
      val length = inputFile.getLength
      withResource(ParquetFooterUtils.getFooterBuffer(inputFile, metrics,
          ParquetFooterUtils.readFooterBufferFromInputFile(inputFile, filePath))) { footer =>
        val headerLength = ParquetFileWriter.MAGIC.length
        val tailLength = footer.getLength - headerLength
        if (tailLength <= 0 || tailLength > length || tailLength > Int.MaxValue) {
          None
        } else {
          val tail = new Array[Byte](tailLength.toInt)
          footer.getBytes(tail, 0, headerLength, tail.length)
          val cached = new FooterCachedParquetInputFile(file(inputFile.getDelegate), length, tail)
          Some(ParquetFileReader.open(cached, options))
        }
      }
    } catch {
      case NonFatal(e) =>
        logDebug(s"Could not use the cached Iceberg OSS footer for $filePath", e)
        None
    }
    reader.getOrElse(ParquetFileReader.open(file(inputFile.getDelegate), options))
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
        0
      } else if (position >= length) {
        -1
      } else {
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
