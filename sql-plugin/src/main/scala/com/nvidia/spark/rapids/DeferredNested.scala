/*
 * Copyright (c) 2021-2025, NVIDIA CORPORATION. All rights reserved.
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

package com.nvidia.spark.rapids

import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector => CudfColumn, ColumnView, DType, OutOfBoundsPolicy, Scalar, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.apache.spark.TaskContext
import org.apache.spark.sql.types.{ArrayType, DataType, StringType, StructType}
import org.apache.spark.sql.vectorized.{ColumnarBatch, ColumnVector}

private[rapids] class DeferredNested(
    val rows: Int,
    val estimatedBytes: Long,
    val singletonList: Boolean,
    fetch: (Int, Int) => CudfColumn,
    fetchFields: (Seq[Int], Int, Int) => Array[CudfColumn],
    release: () => Unit,
    val nonNull: Boolean = true) extends GpuColumnVector.DeferredColumn {
  private val requested = mutable.Map.empty[Int, Int]
  private val ready = mutable.Map.empty[Int, CudfColumn]

  override def getRowCount: Long = rows
  override def getEstimatedBytes: Long = estimatedBytes
  override def knownNotNull(): Boolean = nonNull
  override def load(): CudfColumn = fetch(0, rows)

  def loadRange(start: Int, end: Int): CudfColumn = fetch(start, end)
  def loadFields(fields: Seq[Int], start: Int, end: Int): Array[CudfColumn] =
    fetchFields(fields, start, end)

  def requestField(ordinal: Int, dataType: DataType, owner: GpuColumnVector): GpuColumnVector = {
    val retained = owner.incRefCount()
    synchronized {
      requested(ordinal) = requested.getOrElse(ordinal, 0) + 1
    }
    val field = new GpuColumnVector.DeferredColumn {
      override def getRowCount: Long = rows
      override def getEstimatedBytes: Long = rows.toLong * dataType.defaultSize
      override def load(): CudfColumn = DeferredNested.this.synchronized {
        if (!ready.contains(ordinal)) {
          val fields = requested.keysIterator.filterNot(ready.contains).toList.sorted
          val loaded = fetchFields(fields, 0, rows)
          assert(fields.length == loaded.length)
          fields.iterator.zip(loaded).foreach { case (index, column) => ready(index) = column }
        }
        ready(ordinal).incRefCount()
      }
      override def close(): Unit = {
        try {
          DeferredNested.this.synchronized {
            val refs = requested(ordinal) - 1
            if (refs == 0) {
              requested.remove(ordinal)
              ready.remove(ordinal).foreach(_.close())
            } else {
              requested(ordinal) = refs
            }
          }
        } finally {
          retained.close()
        }
      }
    }
    new GpuColumnVector(dataType, field)
  }

  override def close(): Unit = {
    try ready.values.toSeq.safeClose() finally release()
  }
}

object DeferredNested {
  private def get(cv: GpuColumnVector): Option[DeferredNested] = cv.getDeferredColumn match {
    case nested: DeferredNested => Some(nested)
    case _ => None
  }

  def isDeferred(cv: ColumnVector): Boolean = cv match {
    case gpu: GpuColumnVector => gpu.getDeferredColumn.isInstanceOf[DeferredNested]
    case _ => false
  }

  private lazy val stringGatherEnabled = org.apache.spark.SparkEnv.get.conf
    .getBoolean("spark.rapids.sql.runtime.deferredStringGather.enabled", false)

  private def deferAsGatheredString(origin: GpuColumnVector, map: CudfColumn,
      size: Long): GpuColumnVector = {
    new GpuColumnVector(origin.dataType(), new GatheredString(origin, map, size))
  }

  private final class GatheredString(val origin: GpuColumnVector, val indices: CudfColumn,
      bytes: Long) extends DeferredNested(indices.getRowCount.toInt, bytes,
      singletonList = false,
      (start, end) => {
        val requested = if (start == 0 && end == indices.getRowCount) {
          indices.incRefCount()
        } else {
          indices.subVector(start, end)
        }
        withResource(requested) { map =>
          gatherOne(origin.getBase, map, OutOfBoundsPolicy.NULLIFY)
        }
      },
      (_, _, _) => throw new UnsupportedOperationException("A string has no struct fields"),
      () => {
        try origin.close() finally indices.close()
      },
      nonNull = false) {

    def rowWidthInBits(): CudfColumn = {
      withResource(new Table(origin.getBase)) { table =>
        withResource(table.rowBitCount()) { widths =>
          withResource(gatherOne(widths, indices, OutOfBoundsPolicy.NULLIFY)) { projected =>
            withResource(Scalar.fromInt(0)) { zero =>
              withResource(projected.replaceNulls(zero))(_.castTo(DType.INT64))
            }
          }
        }
      }
    }
  }

  private def gatherOne(values: CudfColumn, map: ColumnView,
      policy: OutOfBoundsPolicy): CudfColumn = {
    withResource(new Table(values)) { table =>
      withResource(table.gather(map, policy))(_.getColumn(0).incRefCount())
    }
  }

  private def composeGatheredString(input: GpuColumnVector, map: CudfColumn,
      policy: OutOfBoundsPolicy): GpuColumnVector = {
    val rows = map.getRowCount
    val current = get(input)
    val oldBytes = current.map(_.estimatedBytes).getOrElse(input.getBase.getDeviceMemorySize)
    val estimated = math.max(1L, oldBytes / math.max(1L, input.getRowCount) * rows)
    current match {
      case Some(gathered: GatheredString) =>
        val rebased = withResource(gatherOne(gathered.indices, map, policy)) { indices =>
          withResource(Scalar.fromInt(Int.MinValue))(indices.replaceNulls)
        }
        closeOnExcept(rebased) { _ =>
          val original = gathered.origin.incRefCount()
          closeOnExcept(original)(_ => deferAsGatheredString(original, rebased, estimated))
        }
      case _ =>
        val indices = map.incRefCount()
        closeOnExcept(indices) { _ =>
          val original = input.incRefCount()
          closeOnExcept(original)(_ => deferAsGatheredString(original, indices, estimated))
        }
    }
  }

  def gatherWithDeferredStrings(input: ColumnarBatch, map: ColumnView, policy: OutOfBoundsPolicy)
      : Option[ColumnarBatch] = {
    if (!stringGatherEnabled || map.getRowCount < 65536) return None
    val columns = GpuColumnVector.extractColumns(input)
    val isString = columns.map(_.dataType() == StringType)
    if (!isString.exists(identity)) return None
    val plain = columns.zip(isString).collect { case (column, false) => column.getBase }
    val gathered = if (plain.isEmpty) None else {
      Some(withResource(new Table(plain: _*))(_.gather(map, policy)))
    }
    Some(withResource(gathered) { _ =>
      withResource(map.copyToColumnVector()) { indices =>
        var plainIndex = 0
        val output = columns.indices.safeMap { i =>
          val inputCol = columns(i)
          if (isString(i)) {
            composeGatheredString(inputCol, indices, policy): ColumnVector
          } else {
            val column = gathered.get.getColumn(plainIndex).incRefCount()
            plainIndex += 1
            closeOnExcept(column)(c => GpuColumnVector.from(c, inputCol.dataType())): ColumnVector
          }
        }
        new ColumnarBatch(output.toArray, map.getRowCount.toInt)
      }
    })
  }

  def rowBitCounts(batch: ColumnarBatch): CudfColumn = {
    val all = GpuColumnVector.extractColumns(batch)
    val (strings, direct) = all.partition(c => get(c).exists(_.isInstanceOf[GatheredString]))
    val plain = if (direct.isEmpty) {
      withResource(Scalar.fromLong(0))(CudfColumn.fromScalar(_, batch.numRows()))
    } else {
      withResource(new Table(direct.map(_.getBase): _*)) { table =>
        withResource(table.rowBitCount())(_.castTo(DType.INT64))
      }
    }
    var accumulated = plain
    try {
      strings.foreach { column =>
        val state = get(column).get.asInstanceOf[GatheredString]
        withResource(state.rowWidthInBits()) { size =>
          val updated = accumulated.add(size, DType.INT64)
          accumulated.close()
          accumulated = updated
        }
      }
      accumulated.incRefCount()
    } finally {
      accumulated.close()
    }
  }

  def isSingletonList(cv: GpuColumnVector): Boolean = get(cv).exists(_.singletonList)

  def hasDeferred(batch: ColumnarBatch): Boolean =
    (0 until batch.numCols()).exists(i => isDeferred(batch.column(i)))

  def source(dataType: ArrayType, rows: Int, estimatedBytes: Long,
      load: (Int, Int) => CudfColumn, loadFields: (Seq[Int], Int, Int) => Array[CudfColumn]): GpuColumnVector = {
    new GpuColumnVector(dataType,
      new DeferredNested(rows, estimatedBytes, singletonList = true, load, loadFields, () => ()))
  }

  def extractField(cv: GpuColumnVector, ordinal: Int, dataType: DataType)
      : Option[GpuColumnVector] =
    get(cv).filterNot(_.singletonList).map(_.requestField(ordinal, dataType, cv))

  def materializeScalarFields(batch: ColumnarBatch): Unit = {
    var i = 0
    while (i < batch.numCols()) {
      batch.column(i) match {
        case cv: GpuColumnVector if cv.getDeferredColumn != null && !isDeferred(cv) => cv.getBase
        case _ =>
      }
      i += 1
    }
  }

  private def gatherColumns(values: Array[CudfColumn], gather: CudfColumn): Array[CudfColumn] = {
    withResource(values) { _ =>
      withResource(new Table(values: _*)) { table =>
        withResource(table.gather(gather)) { selected =>
          values.indices.safeMap(i => selected.getColumn(i).incRefCount()).toArray
        }
      }
    }
  }

  private def retainRange(original: GpuColumnVector, start: Int, end: Int): CudfColumn = {
    if (start == 0 && end == original.getRowCount) {
      original.getBase.incRefCount()
    } else {
      get(original).get.loadRange(start, end)
    }
  }

  private def selectRange(selection: CudfColumn, from: Int, until: Int)
      (read: (Int, Int) => Array[CudfColumn]): Array[CudfColumn] = {
    if (from == until) {
      return read(0, 0)
    }
    val selectionView = if (from == 0 && until == selection.getRowCount) {
      selection.incRefCount()
    } else {
      selection.subVector(from, until)
    }
    withResource(selectionView) { rows =>
      val start = withResource(rows.getScalarElement(0))(_.getInt)
      val end = withResource(rows.getScalarElement(until - from - 1))(_.getInt + 1)
      if (end - start == until - from) {
        // An ordered, unique gather map with an interval of this size is contiguous.
        read(start, end)
      } else {
        val rebased = withResource(Scalar.fromInt(start))(rows.sub(_, DType.INT32))
        withResource(rebased) { indices => gatherColumns(read(start, end), indices) }
      }
    }
  }

  private final class DeferredSelection(mask: CudfColumn, val rows: Int)
      extends AutoCloseable {
    private var refs = 1
    private var mapped: CudfColumn = null

    def retain(): DeferredSelection = synchronized {
      require(refs > 0, "Retaining a closed selection")
      refs += 1
      this
    }

    def indices: CudfColumn = synchronized {
      require(refs > 0, "Reading a closed selection")
      if (mapped == null) {
        val ids = withResource(Scalar.fromInt(0)) { zero =>
          CudfColumn.sequence(zero, mask.getRowCount.toInt)
        }
        mapped = withResource(ids) { _ =>
          withResource(new Table(ids)) { table =>
            withResource(table.filter(mask))(_.getColumn(0).incRefCount())
          }
        }
      }
      mapped
    }

    override def close(): Unit = synchronized {
      require(refs > 0, "Closing a released selection")
      refs -= 1
      if (refs == 0) {
        try {
          if (mapped != null) mapped.close()
        } finally {
          mask.close()
        }
      }
    }
  }

  private def select(cv: GpuColumnVector, selection: DeferredSelection): GpuColumnVector = {
    val deferred = get(cv).get
    val rows = selection.rows
    val original = cv.incRefCount()
    selection.retain()
    val load = (start: Int, end: Int) => selectRange(selection.indices, start, end) { (from, until) =>
      Array(retainRange(original, from, until))
    }.head
    val loadFields = (fields: Seq[Int], start: Int, end: Int) =>
      selectRange(selection.indices, start, end)((from, until) => deferred.loadFields(fields, from, until))
    val release = () => {
      try original.close() finally selection.close()
    }
    new GpuColumnVector(cv.dataType(), new DeferredNested(rows,
      deferred.estimatedBytes * rows / math.max(1, deferred.rows), deferred.singletonList,
      load, loadFields, release, deferred.nonNull))
  }

  def filter(mask: CudfColumn, batch: ColumnarBatch): ColumnarBatch = {
    val inputs = GpuColumnVector.extractColumns(batch)
    val direct = inputs.filterNot(isDeferred).map(_.getBase)
    val filtered = if (direct.isEmpty) {
      None
    } else {
      Some(withResource(new Table(direct: _*))(_.filter(mask)))
    }
    withResource(filtered) { _ =>
      val rows = filtered.map(_.getRowCount.toInt).getOrElse {
        withResource(mask.sum(DType.INT32))(sum => if (sum.isValid) sum.getInt else 0)
      }
      withResource(new DeferredSelection(mask.incRefCount(), rows)) { selection =>
        var scalarColumn = 0
        val columns = inputs.safeMap { input =>
          if (isDeferred(input)) {
            select(input, selection)
          } else {
            val values = filtered.get.getColumn(scalarColumn).incRefCount()
            scalarColumn += 1
            closeOnExcept(values)(v => GpuColumnVector.from(v, input.dataType()))
          }
        }
        new ColumnarBatch(columns.map(c => c: ColumnVector), rows)
      }
    }
  }

  def canConcat(batches: Array[ColumnarBatch]): Boolean = {
    batches.length > 1 && batches.forall(hasDeferred) &&
      (0 until batches.head.numCols()).forall { column =>
        val first = isDeferred(batches.head.column(column))
        batches.forall(batch => isDeferred(batch.column(column)) == first)
      }
  }

  private def contiguousPieces(sizes: Array[Int], start: Int, end: Int)
      : Seq[(Int, Int, Int)] = {
    if (start == end) return Seq((0, 0, 0))
    var position = 0
    sizes.indices.flatMap { i =>
      val begin = position
      position += sizes(i)
      val from = math.max(0, start - begin)
      val until = math.min(sizes(i), end - begin)
      Option.when(from < until)((i, from, until))
    }
  }

  def concatAndClose(batches: Array[ColumnarBatch]): ColumnarBatch = {
    withResource(batches) { _ =>
      val totalRows = batches.iterator.map(_.numRows().toLong).sum
      require(totalRows <= Int.MaxValue, s"Too many rows in concatenated batch: $totalRows")
      val columns = (0 until batches.head.numCols()).safeMap { index =>
        val inputs = batches.map(_.column(index).asInstanceOf[GpuColumnVector])
        val dataType = inputs.head.dataType()
        if (isDeferred(inputs.head)) {
          val originals = inputs.safeMap(_.incRefCount())
          closeOnExcept(originals) { _ =>
            val states = originals.map(cv => get(cv).get)
            val sizes = states.map(_.rows)
            val fetch = (start: Int, end: Int) => {
              val values = contiguousPieces(sizes, start, end).safeMap { case (i, lower, upper) =>
                retainRange(originals(i), lower, upper)
              }
              withResource(values) { columns =>
                if (columns.length == 1) columns.head.incRefCount()
                else CudfColumn.concatenate(columns.toArray: _*)
              }
            }
            val fetchFields = (fields: Seq[Int], start: Int, end: Int) => {
              val parts = mutable.ArrayBuffer.empty[Array[CudfColumn]]
              try {
                contiguousPieces(sizes, start, end).foreach { case (i, lower, upper) =>
                  parts += states(i).loadFields(fields, lower, upper)
                }
                fields.indices.safeMap { i =>
                  if (parts.length == 1) parts.head(i).incRefCount()
                  else CudfColumn.concatenate(parts.iterator.map(_(i)).toArray: _*)
                }.toArray
              } finally {
                parts.iterator.flatten.toSeq.safeClose()
              }
            }
            new GpuColumnVector(dataType, new DeferredNested(totalRows.toInt,
              states.map(_.estimatedBytes).sum, states.head.singletonList, fetch, fetchFields,
              () => originals.safeClose(), states.forall(_.nonNull)))
          }
        } else {
          val column = CudfColumn.concatenate(inputs.map(_.getBase): _*)
          closeOnExcept(column)(c => GpuColumnVector.from(c, dataType))
        }
      }
      new ColumnarBatch(columns.map(c => c: ColumnVector).toArray, totalRows.toInt)
    }
  }

  private def sliceColumn(input: GpuColumnVector, start: Int, end: Int): GpuColumnVector = {
    get(input) match {
      case None =>
        val values = input.getBase.subVector(start, end)
        closeOnExcept(values)(c => GpuColumnVector.from(c, input.dataType()))
      case Some(gathered: GatheredString) =>
        val indices = gathered.indices.subVector(start, end)
        closeOnExcept(indices) { _ =>
          val origin = gathered.origin.incRefCount()
          val size = gathered.estimatedBytes * (end - start) / math.max(1, gathered.rows)
          closeOnExcept(origin)(_ => deferAsGatheredString(origin, indices, size))
        }
      case Some(deferred) =>
        val original = input.incRefCount()
        val size = deferred.estimatedBytes * (end - start) / math.max(1, deferred.rows)
        val load = (from: Int, until: Int) => retainRange(original, start + from, start + until)
        val loadFields = (fields: Seq[Int], from: Int, until: Int) =>
          deferred.loadFields(fields, start + from, start + until)
        new GpuColumnVector(input.dataType(), new DeferredNested(end - start, size,
          deferred.singletonList, load, loadFields, () => original.close(), deferred.nonNull))
    }
  }

  def splitBatchAt(batch: ColumnarBatch, splitIndices: Seq[Int]): Array[ColumnarBatch] = {
    val starts = 0 +: splitIndices
    val ends = splitIndices :+ batch.numRows()
    starts.zip(ends).safeMap { case (start, end) =>
      val columns = GpuColumnVector.extractColumns(batch).safeMap { column =>
        sliceColumn(column, start, end): ColumnVector
      }
      new ColumnarBatch(columns, end - start)
    }.toArray
  }

  def explode(batch: ColumnarBatch, index: Int): Option[ColumnarBatch] = {
    val input = batch.column(index).asInstanceOf[GpuColumnVector]
    get(input).filter(_.singletonList).map { deferred =>
      val struct = input.dataType().asInstanceOf[ArrayType].elementType.asInstanceOf[StructType]
      val original = input.incRefCount()
      val load = (start: Int, end: Int) => {
        withResource(retainRange(original, start, end))(_.referenceChild(0))
      }
      val values = new GpuColumnVector(struct, new DeferredNested(deferred.rows,
        deferred.estimatedBytes, singletonList = false, load, deferred.loadFields,
        () => original.close()))
      closeOnExcept(values) { _ =>
        val result = (0 until batch.numCols()).safeMap { i =>
          if (i == index) values.incRefCount()
          else batch.column(i).asInstanceOf[GpuColumnVector].incRefCount()
        }
        values.close()
        new ColumnarBatch(result.map(c => c: ColumnVector).toArray, batch.numRows())
      }
    }
  }

  /** Make the ordinary columns spillable while keeping the deferred recipes in JVM memory. */
  def makeSpillable(batch: ColumnarBatch, priority: Long): SpillableColumnarBatch = {
    withResource(batch) { _ =>
      val columns = GpuColumnVector.extractColumns(batch)
      val positions = columns.indices.filter(i => isDeferred(columns(i))).toArray
      val plain = columns.filterNot(isDeferred)
      val direct = plain.safeMap(c => c.incRefCount(): ColumnVector)
      val resultRows = batch.numRows()
      val scalarBatch = SpillableColumnarBatch(new ColumnarBatch(direct, resultRows), priority)
      closeOnExcept(scalarBatch) { _ =>
        val retained = positions.safeMap(i => columns(i).incRefCount())
        closeOnExcept(retained) { _ =>
          new DeferredSpillable(scalarBatch, positions, retained, GpuColumnVector.extractTypes(batch),
            GpuColumnVector.getTotalDeviceMemoryUsed(batch), resultRows)
        }
      }
    }
  }

  private final class DeferredSpillable(
      plain: SpillableColumnarBatch,
      positions: Array[Int],
      delayed: Array[GpuColumnVector],
      override val dataTypes: Array[DataType],
      override val sizeInBytes: Long,
      rows: Int) extends SpillableColumnarBatch {
    private var refs = 1
    override def numRows(): Int = rows
    override def setSpillPriority(priority: Long): Unit = plain.setSpillPriority(priority)
    override def incRefCount(): SpillableColumnarBatch = synchronized {
      require(refs > 0, "Retaining a closed batch")
      refs += 1
      this
    }
    override def getColumnarBatch(): ColumnarBatch = synchronized {
      require(refs > 0, "Reading a closed batch")
      GpuSemaphore.acquireIfNecessary(TaskContext.get())
      withResource(plain.getColumnarBatch()) { scalars =>
        var nextScalar = 0
        var nextDelayed = 0
        val columns = dataTypes.indices.safeMap { index =>
          if (nextDelayed < positions.length && positions(nextDelayed) == index) {
            val c = delayed(nextDelayed).incRefCount()
            nextDelayed += 1
            c: ColumnVector
          } else {
            val c = scalars.column(nextScalar).asInstanceOf[GpuColumnVector].incRefCount()
            nextScalar += 1
            c: ColumnVector
          }
        }
        new ColumnarBatch(columns.toArray, rows)
      }
    }
    override def close(): Unit = synchronized {
      require(refs > 0, "Closing a released batch")
      refs -= 1
      if (refs == 0) {
        try plain.close() finally delayed.safeClose()
      }
    }
  }
}
