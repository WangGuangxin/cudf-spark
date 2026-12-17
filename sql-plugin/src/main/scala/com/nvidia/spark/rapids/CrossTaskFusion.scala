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

package com.nvidia.spark.rapids

import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.Table
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.GpuMetric._
import com.nvidia.spark.rapids.PreProjectSplitIterator.KEY_NUM_PRE_SPLIT
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.lore.GpuLore.{LORE_DUMP_PATH_TAG, LORE_DUMP_RDD_TAG}
import com.nvidia.spark.rapids.shims.GpuBatchScanExecBase

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.rapids.GpuFileSourceScanExec
import org.apache.spark.sql.rapids.execution.GpuBroadcastHashJoinExecBase
import org.apache.spark.sql.types.{DataType, IntegerType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Fuses a linear map-stage pipeline (Parquet Scan -> Filter / Project / CoalesceBatches /
 * BroadcastHashJoin* -> optional Partial HashAggregate) across concurrent tasks on one executor.
 *
 * Instead of splitting back to per-task tables after the first projection, a compact INT32
 * task-owner column travels alongside the merged batch through intermediate filters, projections
 * and broadcast hash joins, splitting once at the end (or after partial aggregation, when row
 * count has already collapsed).
 */
object CrossTaskFusion {
  private val current = new ThreadLocal[Pipeline]()

  def enabled(conf: org.apache.spark.sql.internal.SQLConf): Boolean =
    CrossTaskBatcher.enabled(conf)

  def shuffleSlicingEnabled(conf: org.apache.spark.sql.internal.SQLConf): Boolean =
    RapidsConf.CROSS_TASK_SHUFFLE_SLICING.get(conf)

  def anyScanBatchingEnabled(conf: org.apache.spark.sql.internal.SQLConf): Boolean =
    enabled(conf) || shuffleSlicingEnabled(conf)

  def active(scanId: Long): Option[Pipeline] = Option(current.get()).filter(_.scanId == scanId)

  private[rapids] def during[T](pipeline: Pipeline)(body: => T): T = {
    val previous = current.get()
    current.set(pipeline)
    try body finally {
      if (previous == null) current.remove() else current.set(previous)
    }
  }

  // Own the columns in the same way as a regular ColumnarBatch. Only the immediate consumer
  // sees the marker. Returning an ordinary batch on the slow path is always unambiguous.
  class Done(
      batch: ColumnarBatch,
      val inputRows: Int,
      val emptyReduction: Boolean = false)
      extends ColumnarBatch(Array.tabulate(batch.numCols())(batch.column), batch.numRows())

  final class PrePartitionedBatch(
      private val partitions: Array[(ColumnarBatch, Int)],
      totalRows: Int,
      inputRows: Int,
      emptyReduction: Boolean = false)
      extends Done(new ColumnarBatch(Array.empty, totalRows), inputRows, emptyReduction) {
    private var taken = false

    def takePartitions(): Array[(ColumnarBatch, Int)] = {
      if (taken) {
        Array.empty
      } else {
        taken = true
        partitions
      }
    }

    override def close(): Unit = {
      super.close()
      if (!taken) {
        taken = true
        partitions.map(_._1).safeClose()
      }
    }
  }

  final class Ready(batch: ColumnarBatch) extends SingleGpuColumnarBatchIterator(batch)

  final case class GroupResult(
      tables: Array[Table],
      emptyReductions: Array[Boolean],
      hostPartitions: Option[Array[Array[(ColumnarBatch, Int)]]] = None)

  final case class GroupSlice(
      batch: ColumnarBatch,
      taskIds: GpuColumnVector,
      ordered: Boolean) extends AutoCloseable {
    override def close(): Unit = Seq[AutoCloseable](batch, taskIds).safeClose()
  }

  case class Step(bound: GpuTieredProject, rows: GpuMetric, batches: GpuMetric, time: GpuMetric) {
    def record(batch: ColumnarBatch): Unit = {
      rows += batch.numRows()
      batches += 1
    }
  }

  sealed trait StepOp extends Serializable {
    def evalGroup(
        batch: ColumnarBatch,
        taskIds: GpuColumnVector,
        ordered: Boolean,
        numTasks: Int): (ColumnarBatch, GpuColumnVector, Boolean)

    def evalGroupSlices(slice: GroupSlice, numTasks: Int): Seq[GroupSlice] = {
      val (nextBatch, nextIds, nextOrdered) =
        evalGroup(slice.batch, slice.taskIds, slice.ordered, numTasks)
      Seq(GroupSlice(nextBatch, nextIds, nextOrdered))
    }

    def evalFallback(iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch]
  }

  final case class FilterOp(
      bound: GpuTieredProject,
      rows: GpuMetric,
      batches: GpuMetric,
      time: GpuMetric,
      predicate: Option[CrossTaskExpressions.Plan] = None) extends StepOp {

    override def evalGroup(
        batch: ColumnarBatch,
        taskIds: GpuColumnVector,
        ordered: Boolean,
        numTasks: Int): (ColumnarBatch, GpuColumnVector, Boolean) = {
      time.ns {
        val maskOpt = closeOnExcept(Seq[AutoCloseable](batch, taskIds)) { _ =>
          GpuFilter.computeCheckedFilterMask(bound, batch)
        }
        val (outBatch, outIds) = maskOpt match {
          case None => (batch, taskIds)
          case Some(mask) =>
            val types = GpuColumnVector.extractTypes(batch)
            val width = batch.numCols()
            val kept = withResource(Seq[AutoCloseable](mask, batch, taskIds)) { _ =>
              val rawCols = (0 until width).map(i =>
                batch.column(i).asInstanceOf[GpuColumnVector].getBase) :+ taskIds.getBase
              withResource(new Table(rawCols: _*))(_.filter(mask))
            }
            withResource(kept) { _ =>
              val newIds = GpuColumnVector.from(kept.getColumn(width).incRefCount(), IntegerType)
              closeOnExcept(newIds) { _ =>
                val newCols = types.indices.safeMap { i =>
                  GpuColumnVector.from(kept.getColumn(i).incRefCount(), types(i))
                }
                (new ColumnarBatch(newCols.toArray, kept.getRowCount.toInt), newIds)
              }
            }
        }
        rows += outBatch.numRows()
        batches += numTasks
        (outBatch, outIds, ordered)
      }
    }

    override def evalFallback(iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] =
      iter.flatMap(b => GpuFilter.filterWithMask(b, bound, rows, batches, time, predicate))
  }

  final case class ProjectOp(
      groupBound: GpuTieredProject,
      singleBound: GpuTieredProject,
      preSplit: Boolean,
      splits: GpuMetric,
      rows: GpuMetric,
      batches: GpuMetric,
      time: GpuMetric) extends StepOp {

    override def evalGroup(
        batch: ColumnarBatch,
        taskIds: GpuColumnVector,
        ordered: Boolean,
        numTasks: Int): (ColumnarBatch, GpuColumnVector, Boolean) = {
      time.ns {
        val projected = closeOnExcept(taskIds) { _ =>
          withResource(batch) { _ =>
            groupBound.project(batch)
          }
        }
        rows += projected.numRows()
        batches += numTasks
        (projected, taskIds, ordered)
      }
    }

    override def evalFallback(iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = {
      val inputs = if (preSplit) {
        new PreProjectSplitIterator(iter, singleBound, time, splits)
      } else {
        iter
      }
      inputs.flatMap { input =>
        val sb = SpillableColumnarBatch(input, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)
        singleBound.projectAndCloseStreamingWithSplitRetry(sb,
          allowMultipleOutputBatches = preSplit).map { result =>
          rows += result.numRows()
          batches += 1
          result
        }
      }
    }
  }

  final case class BroadcastJoinOp(
      runGroupJoin: (ColumnarBatch, GpuColumnVector, Int) => (ColumnarBatch, GpuColumnVector),
      runFallbackJoin: Iterator[ColumnarBatch] => Iterator[ColumnarBatch]) extends StepOp {

    override def evalGroup(
        batch: ColumnarBatch,
        taskIds: GpuColumnVector,
        ordered: Boolean,
        numTasks: Int): (ColumnarBatch, GpuColumnVector, Boolean) = {
      val (joined, joinedIds) = runGroupJoin(batch, taskIds, numTasks)
      (joined, joinedIds, false)
    }

    override def evalFallback(iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] =
      runFallbackJoin(iter)
  }

  final case class ExpandOp(
      preBound: Option[GpuTieredProject],
      groupProjections: Seq[GpuTieredProject],
      outputTypes: Array[DataType],
      targetBatchSize: Long,
      numInputRows: GpuMetric,
      numInputBatches: GpuMetric,
      numOutputRows: GpuMetric,
      numOutputBatches: GpuMetric,
      opTime: GpuMetric,
      preprojectTime: GpuMetric) extends StepOp {

    override def evalGroup(
        batch: ColumnarBatch,
        taskIds: GpuColumnVector,
        ordered: Boolean,
        numTasks: Int): (ColumnarBatch, GpuColumnVector, Boolean) = {
      val slices = evalGroupSlices(GroupSlice(batch, taskIds, ordered), numTasks)
      require(slices.length == 1)
      val head = slices.head
      (head.batch, head.taskIds, head.ordered)
    }

    override def evalGroupSlices(slice: GroupSlice, numTasks: Int): Seq[GroupSlice] = {
      val numProjs = groupProjections.length
      numInputBatches += numTasks
      numInputRows += slice.batch.numRows()

      val baseBatch = preBound match {
        case Some(pre) =>
          GpuMetric.ns(opTime, preprojectTime) {
            closeOnExcept(slice.taskIds) { _ =>
              withResource(slice.batch) { b =>
                pre.project(b)
              }
            }
          }
        case None => slice.batch
      }

      val inRows = baseBatch.numRows()
      if (inRows == 0) {
        withResource(baseBatch) { _ =>
          withResource(slice.taskIds) { _ =>
            val emptyCols = outputTypes.safeMap(dt => GpuColumnVector.fromNull(0, dt))
            closeOnExcept(new ColumnarBatch(emptyCols.toArray, 0)) { emptyBatch =>
              val emptyIds = GpuColumnVector.fromNull(0, IntegerType)
              numOutputBatches += numTasks.toLong * numProjs
              Seq(GroupSlice(emptyBatch, emptyIds, slice.ordered && numProjs <= 1))
            }
          }
        }
      } else {
        withResource(baseBatch) { _ =>
          withResource(slice.taskIds) { _ =>
            val firstBatch = opTime.ns(groupProjections.head.project(baseBatch))
            if (numProjs == 1) {
              closeOnExcept(firstBatch) { _ =>
                val outIds = slice.taskIds.incRefCount()
                numOutputRows += firstBatch.numRows()
                numOutputBatches += numTasks
                Seq(GroupSlice(firstBatch, outIds, slice.ordered))
              }
            } else {
              val firstBytes = GpuColumnVector.getTotalDeviceMemoryUsed(firstBatch)
              val maxByRows = (Int.MaxValue.toLong / inRows.toLong).min(numProjs.toLong).toInt
              val maxByBytes = if (firstBytes <= 0L) {
                numProjs
              } else {
                (targetBatchSize / firstBytes).max(1L).min(numProjs.toLong).toInt
              }
              val chunkProjs = math.min(maxByRows, maxByBytes)
              var pendingFirstOpt: Option[ColumnarBatch] = Some(firstBatch)
              val builtSlices = ArrayBuffer.empty[GroupSlice]
              closeOnExcept(builtSlices) { _ =>
                closeOnExcept(pendingFirstOpt) { _ =>
                  var startProj = 0
                  while (startProj < numProjs) {
                    val endProj = math.min(numProjs, startProj + chunkProjs)
                    val projIndices = startProj until endProj
                    val chunkTables = projIndices.safeMap { p =>
                      val pb = if (p == 0) {
                        val b = pendingFirstOpt.get
                        pendingFirstOpt = None
                        b
                      } else {
                        opTime.ns(groupProjections(p).project(baseBatch))
                      }
                      withResource(pb)(GpuColumnVector.from)
                    }
                    val chunkSlice = withResource(chunkTables) { tables =>
                      val mergedBatch = if (tables.size == 1) {
                        GpuColumnVector.from(tables.head, outputTypes)
                      } else {
                        withResource(Table.concatenate(tables: _*)) { mt =>
                          GpuColumnVector.from(mt, outputTypes)
                        }
                      }
                      closeOnExcept(mergedBatch) { mb =>
                        val mergedIds = if (tables.size == 1) {
                          slice.taskIds.incRefCount()
                        } else {
                          val copies = Seq.fill(tables.size)(slice.taskIds.getBase)
                          GpuColumnVector.from(
                            ai.rapids.cudf.ColumnVector.concatenate(copies: _*), IntegerType)
                        }
                        numOutputRows += mb.numRows()
                        GroupSlice(mb, mergedIds, ordered = false)
                      }
                    }
                    builtSlices += chunkSlice
                    startProj = endProj
                  }
                }
                numOutputBatches += numTasks.toLong * numProjs
                builtSlices.toSeq
              }
            }
          }
        }
      }
    }

    override def evalFallback(iter: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = {
      val preprojected = preBound match {
        case Some(pre) =>
          iter.map { cb =>
            GpuMetric.ns(opTime, preprojectTime) {
              pre.projectAndCloseWithRetrySingleBatch(
                SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY))
            }
          }
        case None => iter
      }
      new GpuExpandIterator(
        groupProjections,
        Map(
          NUM_INPUT_BATCHES -> numInputBatches,
          NUM_OUTPUT_BATCHES -> numOutputBatches,
          NUM_INPUT_ROWS -> numInputRows,
          NUM_OUTPUT_ROWS -> numOutputRows,
          OP_TIME_LEGACY -> opTime),
        preprojected)
    }
  }

  final case class TerminalShuffleOp(
      partitioner: GpuHashPartitioningBase,
      partitionTime: GpuMetric) extends Serializable {
    def partitionGroup(
        batch: ColumnarBatch,
        taskIds: GpuColumnVector,
        numTasks: Int): Array[Array[(ColumnarBatch, Int)]] =
      partitioner.partitionGroupToHostAndClose(batch, taskIds, numTasks, partitionTime)

    def partitionGroupSlices(
        slices: Seq[GroupSlice],
        numTasks: Int): Array[Array[(ColumnarBatch, Int)]] = {
      if (slices.length == 1) {
        val head = slices.head
        partitionGroup(head.batch, head.taskIds, numTasks)
      } else {
        val perSlice = ArrayBuffer.empty[Array[Array[(ColumnarBatch, Int)]]]
        var i = 0
        try {
          while (i < slices.length) {
            val s = slices(i)
            i += 1
            perSlice += partitionGroup(s.batch, s.taskIds, numTasks)
          }
          val merged = Array.tabulate(numTasks) { t =>
            perSlice.iterator.flatMap(_(t).iterator).toArray
          }
          perSlice.clear()
          merged
        } catch {
          case t: Throwable =>
            while (i < slices.length) {
              withResource(slices(i))(_ => ())
              i += 1
            }
            perSlice.foreach(_.foreach(_.map(_._1).safeClose()))
            throw t
        }
      }
    }
  }

  trait PartialAggOp extends Serializable {
    def outputTypes: Array[DataType]
    def allowsPrePartitionedShuffle: Boolean = false
    def evaluateGroup(
        batch: ColumnarBatch,
        taskIds: GpuColumnVector,
        numTasks: Int): GroupResult
    def evaluateGroupSlices(slices: Seq[GroupSlice], numTasks: Int): GroupResult = {
      require(slices.length == 1)
      val head = slices.head
      evaluateGroup(head.batch, head.taskIds, numTasks)
    }
    def evaluateGroupSlicesAndShuffle(
        slices: Seq[GroupSlice],
        numTasks: Int,
        shuffleOp: TerminalShuffleOp): GroupResult =
      throw new UnsupportedOperationException("Pre-partitioned shuffle not supported")
    def consumeTask(
        source: Iterator[ColumnarBatch],
        scanRows: GpuMetric,
        fallbackSteps: ColumnarBatch => Iterator[ColumnarBatch]): Iterator[ColumnarBatch]
  }

  private def stepSlices(
      slices: Seq[GroupSlice],
      op: StepOp,
      numTasks: Int): Seq[GroupSlice] = {
    val produced = ArrayBuffer.empty[GroupSlice]
    var i = 0
    try {
      while (i < slices.length) {
        val cur = slices(i)
        i += 1
        produced ++= op.evalGroupSlices(cur, numTasks)
      }
      produced.toSeq
    } catch {
      case t: Throwable =>
        while (i < slices.length) {
          withResource(slices(i))(_ => ())
          i += 1
        }
        produced.safeClose()
        throw t
    }
  }

  private def splitSliceToTables(
      slice: GroupSlice,
      counts: Array[Long],
      numTasks: Int): Array[Table] = {
    withResource(slice) { s =>
      withResource(GpuColumnVector.from(s.batch)) { table =>
        if (s.ordered) {
          if (s.taskIds.getRowCount == counts.sum) {
            val boundaries = counts.scanLeft(0L)(_ + _).tail.init.map(_.toInt)
            CrossTaskBatcher.split(table, boundaries)
          } else {
            val boundaries = CrossTaskProjection.orderedTaskBoundaries(
              s.taskIds.getBase, numTasks)
            CrossTaskBatcher.split(table, boundaries)
          }
        } else {
          CrossTaskBatcher.partitionByTaskId(table, s.taskIds.getBase, numTasks)
        }
      }
    }
  }

  final case class Pipeline(
      scanId: Long,
      operatorId: Int,
      inputTypes: Array[DataType],
      outputTypes: Array[DataType],
      steps: Seq[StepOp],
      terminalAgg: Option[PartialAggOp],
      scanRows: GpuMetric,
      terminalShuffle: Option[TerminalShuffleOp] = None) {

    def hasJoinsOrAgg: Boolean =
      terminalAgg.isDefined || terminalShuffle.isDefined || steps.exists {
        case _: BroadcastJoinOp | _: ExpandOp => true
        case _ => false
      }

    def estimatedTaskBytes(scanBytes: Long, scanRows: Long): Long = {
      if (terminalAgg.isDefined || steps.exists(_.isInstanceOf[ExpandOp])) {
        scanBytes
      } else {
        val outWidth = outputTypes.iterator.map(_.defaultSize.toLong).sum
        scanBytes.max(scanRows * outWidth)
      }
    }

    def evaluateWithCounts(input: ColumnarBatch, counts: Array[Long]): GroupResult = {
      val numTasks = counts.length
      val taskIds = closeOnExcept(input)(_ => CrossTaskProjection.makeTaskIds(counts))
      var curSlices: Seq[GroupSlice] = Seq(GroupSlice(input, taskIds, ordered = true))
      var idx = 0
      while (idx < steps.length) {
        curSlices = stepSlices(curSlices, steps(idx), numTasks)
        idx += 1
      }

      (terminalAgg, terminalShuffle) match {
        case (Some(agg), Some(shuf)) =>
          agg.evaluateGroupSlicesAndShuffle(curSlices, numTasks, shuf)
        case (Some(agg), None) =>
          agg.evaluateGroupSlices(curSlices, numTasks)
        case (None, Some(shuf)) =>
          val hostParts = shuf.partitionGroupSlices(curSlices, numTasks)
          GroupResult(Array.empty, Array.fill(numTasks)(false), Some(hostParts))
        case (None, None) =>
          if (curSlices.length == 1) {
            val tables = splitSliceToTables(curSlices.head, counts, numTasks)
            GroupResult(tables, Array.fill(numTasks)(false))
          } else {
            val perSliceParts = ArrayBuffer.empty[Array[Table]]
            var sIdx = 0
            val tables = try {
              while (sIdx < curSlices.length) {
                val cur = curSlices(sIdx)
                sIdx += 1
                perSliceParts += splitSliceToTables(cur, counts, numTasks)
              }
              (0 until numTasks).toArray.safeMap { t =>
                Table.concatenate(perSliceParts.map(_(t)).toSeq: _*)
              }
            } finally {
              while (sIdx < curSlices.length) {
                withResource(curSlices(sIdx))(_ => ())
                sIdx += 1
              }
              perSliceParts.foreach(_.safeClose())
            }
            GroupResult(tables, Array.fill(numTasks)(false))
          }
      }
    }

    def evaluate(input: ColumnarBatch, offsets: Array[Int]): Array[Table] = {
      val total = input.numRows().toLong
      val starts = 0L +: offsets.map(_.toLong)
      val ends = offsets.map(_.toLong) :+ total
      val counts = starts.zip(ends).map { case (s, e) => e - s }
      evaluateWithCounts(input, counts).tables
    }

    private def fallbackSteps(batch: ColumnarBatch): Iterator[ColumnarBatch] = {
      steps.foldLeft(Iterator.single(batch))((it, op) => op.evalFallback(it))
    }

    def consume(source: Iterator[ColumnarBatch]): Iterator[ColumnarBatch] = {
      val scoped = new Iterator[ColumnarBatch] {
        override def hasNext: Boolean = during(Pipeline.this)(source.hasNext)
        override def next(): ColumnarBatch = during(Pipeline.this)(source.next())
      }
      terminalAgg match {
        case Some(agg) =>
          agg.consumeTask(scoped, scanRows, fallbackSteps)
        case None =>
          scoped.flatMap {
            case result: Done =>
              scanRows += result.inputRows - result.numRows()
              Iterator.single(result)
            case other =>
              fallbackSteps(other)
          }
      }
    }
  }

  object Pipeline {
    def apply(
        scanId: Long,
        operatorId: Int,
        inputTypes: Array[DataType],
        outputTypes: Array[DataType],
        predicate: Option[Step],
        project: Option[Step],
        scanRows: GpuMetric,
        preSplit: Boolean,
        splits: GpuMetric): Pipeline = {
      val ops = new ArrayBuffer[StepOp](2)
      predicate.foreach { s =>
        ops += FilterOp(s.bound, s.rows, s.batches, s.time)
      }
      project.foreach { s =>
        ops += ProjectOp(s.bound, s.bound, preSplit, splits, s.rows, s.batches, s.time)
      }
      Pipeline(scanId, operatorId, inputTypes, outputTypes, ops.toSeq, None, scanRows)
    }
  }

  def dumping(node: SparkPlan): Boolean =
    node.getTagValue(LORE_DUMP_PATH_TAG).isDefined || node.getTagValue(LORE_DUMP_RDD_TAG).isDefined

  def keepProjectAboveCoalesce(spec: CrossTaskProjection, child: SparkPlan): Boolean = {
    child match {
      case GpuCoalesceBatches(GpuFilterExec(_, scan: GpuFileSourceScanExec), TargetSize(goal))
          if scan.relation.fileFormat.isInstanceOf[GpuReadParquetFileFormat] =>
        spec.preferCoalescedInput(RapidsConf.MAX_READER_BATCH_SIZE_ROWS.get(scan.conf),
          RapidsConf.MAX_READER_BATCH_SIZE_BYTES.get(scan.conf), goal)
      case _ => false
    }
  }

  def executeShuffleChain(
      exchangeNode: GpuExec,
      childPlan: SparkPlan,
      shuffleOp: TerminalShuffleOp): Option[RDD[ColumnarBatch]] = {
    if (!shuffleSlicingEnabled(exchangeNode.conf) || dumping(exchangeNode)) {
      None
    } else {
      val outTypes = childPlan.output.map(_.dataType).toArray
      if (outTypes.isEmpty || !outTypes.forall(CrossTaskProjection.supportedType)) {
        None
      } else {
        val (terminalAgg, startNode) = childPlan match {
          case agg: GpuHashAggregateExec =>
            agg.crossTaskAggStep().filter(_.allowsPrePartitionedShuffle) match {
              case Some(aggStep) => (Some(aggStep), agg.child)
              case None => (None, childPlan)
            }
          case _ => (None, childPlan)
        }
        if (childPlan.isInstanceOf[GpuHashAggregateExec] && terminalAgg.isEmpty) {
          None
        } else {
          buildChainRdd(startNode, outTypes, exchangeNode.id, terminalAgg, None, Some(shuffleOp))
        }
      }
    }
  }

  /**
   * Walk down from a candidate top operator (`GpuHashAggregateExec`,
   * `GpuBroadcastHashJoinExecBase`, `GpuExpandExec`, `GpuProjectExec`, or `GpuFilterExec`) to a
   * `GpuFileSourceScanExec` over Parquet, collecting intermediate stages.
   */
  def executeChain(topNode: GpuExec): Option[RDD[ColumnarBatch]] = {
    if (!CrossTaskBatcher.enabled(topNode.conf) || dumping(topNode)) {
      None
    } else {
      val topSpec: Option[(Option[PartialAggOp], SparkPlan, Array[DataType], Int,
          Option[GpuCoalesceBatches])] = topNode match {
        case agg: GpuHashAggregateExec =>
          agg.crossTaskAggStep().map { aggStep =>
            (Some(aggStep), agg.child, aggStep.outputTypes, agg.id, None)
          }
        case _ =>
          val outTypes = topNode.output.map(_.dataType).toArray
          if (outTypes.isEmpty || !outTypes.forall(CrossTaskProjection.supportedType)) {
            None
          } else {
            val trailing = topNode match {
              case p: GpuProjectExec =>
                p.child match {
                  case c: GpuCoalesceBatches if c.goal.isInstanceOf[TargetSize] && !dumping(c) =>
                    Some(c)
                  case _ => None
                }
              case _ => None
            }
            Some((None, topNode, outTypes, topNode.id, trailing))
          }
      }

      topSpec.flatMap { case (terminalAgg, startNode, topOutputTypes, topId, trailingCoalesce) =>
        buildChainRdd(startNode, topOutputTypes, topId, terminalAgg, trailingCoalesce, None)
      }
    }
  }

  private def buildChainRdd(
      startNode: SparkPlan,
      topOutputTypes: Array[DataType],
      topId: Int,
      terminalAgg: Option[PartialAggOp],
      trailingCoalesce: Option[GpuCoalesceBatches],
      terminalShuffle: Option[TerminalShuffleOp]): Option[RDD[ColumnarBatch]] = {
    val reversedOps = new ArrayBuffer[StepOp]()
    var cur: SparkPlan = startNode
    var reachedScan: Option[GpuExec] = None
    var supportedChain = true

    while (supportedChain && reachedScan.isEmpty) {
      if (dumping(cur)) {
        supportedChain = false
      } else {
        cur match {
          case scan: GpuFileSourceScanExec
              if !scan.queryUsesInputFile && !scan.queryUsesInputFileName &&
                scan.relation.fileFormat.isInstanceOf[GpuReadParquetFileFormat] &&
                scan.output.nonEmpty &&
                scan.output.forall(a => CrossTaskProjection.supportedType(a.dataType)) =>
            reachedScan = Some(scan)

          case scan: GpuBatchScanExecBase
              if scan.scan.supportsCrossTaskFusion &&
                scan.output.nonEmpty &&
                scan.output.forall(a => CrossTaskProjection.supportedType(a.dataType)) =>
            reachedScan = Some(scan)

          case c: GpuCoalesceBatches if c.goal.isInstanceOf[TargetSize] =>
            cur = c.child

          case f: GpuFilterExec =>
            val bound = GpuBindReferences.bindGpuReferencesTiered(
              Seq(f.condition), f.child.output, f.conf, f.allMetrics)
            if (CrossTaskProjection.supported(bound) &&
                f.child.output.forall(a => CrossTaskProjection.supportedType(a.dataType))) {
              reversedOps += FilterOp(
                bound,
                f.gpuLongMetric(NUM_OUTPUT_ROWS),
                f.gpuLongMetric(NUM_OUTPUT_BATCHES),
                f.gpuLongMetric(OP_TIME_LEGACY),
                CrossTaskExpressions.predicate(f, bound))
              cur = f.child
            } else {
              supportedChain = false
            }

          case p: GpuProjectExec =>
            val groupBound = GpuBindReferences.bindGpuReferencesTiered(
              p.projectList, p.child.output, p.conf, p.allMetrics)
            if ((p.projectList.isEmpty || CrossTaskProjection.supported(groupBound)) &&
                p.child.output.forall(a => CrossTaskProjection.supportedType(a.dataType)) &&
                p.output.forall(a => CrossTaskProjection.supportedType(a.dataType))) {
              val singleBound = GpuBindReferences.bindGpuReferencesTiered(
                p.projectList, p.child.output, p.conf, p.allMetrics,
                enableAst = RapidsConf.ENABLE_PROJECT_AST.get(p.conf),
                enableAstJit = RapidsConf.ENABLE_PROJECT_AST_JIT.get(p.conf))
              reversedOps += ProjectOp(
                groupBound,
                singleBound,
                p.enablePreSplit,
                p.allMetrics.getOrElse(KEY_NUM_PRE_SPLIT, NoopMetric),
                p.gpuLongMetric(NUM_OUTPUT_ROWS),
                p.gpuLongMetric(NUM_OUTPUT_BATCHES),
                p.gpuLongMetric(OP_TIME_LEGACY))
              cur = p.child
            } else {
              supportedChain = false
            }

          case bhj: GpuBroadcastHashJoinExecBase =>
            bhj.crossTaskJoinStep() match {
              case Some((joinOp, nextPlan)) =>
                reversedOps += joinOp
                cur = nextPlan
              case None =>
                supportedChain = false
            }

          case expand: GpuExpandExec =>
            expand.crossTaskExpandStep() match {
              case Some(expandOp) =>
                reversedOps += expandOp
                cur = expand.child
              case None =>
                supportedChain = false
            }

          case _ =>
            supportedChain = false
        }
      }
    }

    reachedScan.flatMap { scan =>
      val ops = reversedOps.reverse.toSeq
      if (ops.isEmpty && terminalAgg.isEmpty && terminalShuffle.isEmpty) {
        None
      } else {
        val scanIdOpt = scan.allMetrics.get(NUM_OUTPUT_BATCHES).collect {
          case WrappedGpuMetric(metric, _) => metric.id
        }
        scanIdOpt.map { id =>
          val scanInputTypes = scan.output.map(_.dataType).toArray
          val pipeline = Pipeline(
            id,
            topId,
            scanInputTypes,
            topOutputTypes,
            ops,
            terminalAgg,
            scan.gpuLongMetric(NUM_OUTPUT_ROWS),
            terminalShuffle)
          val fusedRdd = scan.executeColumnar().mapPartitions(pipeline.consume)
          trailingCoalesce match {
            case Some(c) if terminalAgg.isEmpty && terminalShuffle.isEmpty =>
              c.coalesceProjected(fusedRdd, topOutputTypes)
            case _ =>
              fusedRdd
          }
        }
      }
    }
  }
}
