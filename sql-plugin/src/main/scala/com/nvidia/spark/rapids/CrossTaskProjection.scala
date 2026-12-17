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

import ai.rapids.cudf.{ColumnVector, Scalar, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit

import org.apache.spark.TaskContext
import org.apache.spark.sql.catalyst.expressions.{Expression, PlanExpression}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.isTimestampNTZ
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

/** Stateless, deterministic row-local expressions may run on a shared group batch. */
object CrossTaskProjection {
  private type Key = ((Int, Int), Int)
  private val projects = new CrossTaskBatcher[Key, Table, Table]("project")
  private val filters = new CrossTaskBatcher[Key, Table, Table]("filter")

  def supportedType(dataType: DataType): Boolean = dataType match {
    case BooleanType | ByteType | ShortType | IntegerType | LongType |
         FloatType | DoubleType | DateType | TimestampType |
         StringType | BinaryType | _: DecimalType |
         GpuUnsignedIntegerType | GpuUnsignedLongType => true
    case other if isTimestampNTZ(other) => true
    case _ => false
  }

  def fixed(dataType: DataType): Boolean = supportedType(dataType)

  def supportedExpr(expr: Expression): Boolean = expr match {
    case _: GpuNondeterministic | _: PlanExpression[_] | _: AutoCloseable => false
    case g: GpuExpression =>
      g.deterministic && supportedType(g.dataType) && g.children.forall(supportedExpr)
    case _ => false
  }

  def supported(project: GpuTieredProject): Boolean =
    project.exprTiers.nonEmpty && project.exprTiers.forall(_.forall(supportedExpr))

  def plan(conf: SQLConf, id: Int, project: GpuTieredProject, input: => Seq[DataType],
      output: => Seq[DataType], filter: Boolean): Option[CrossTaskProjection] = {
    if (CrossTaskBatcher.enabled(conf) && supported(project) && input.nonEmpty &&
        input.forall(supportedType) && output.nonEmpty && output.forall(supportedType)) {
      Some(CrossTaskProjection(id, input.toArray, output.toArray, filter,
        RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)))
    } else {
      None
    }
  }

  /** Build an INT32 task-owner column of length sum(counts) with values 0 .. counts.size - 1. */
  def makeTaskIds(counts: Seq[Long]): GpuColumnVector = {
    val parts = counts.zipWithIndex.safeMap { case (n, idx) =>
      withResource(Scalar.fromInt(idx)) { s =>
        ColumnVector.fromScalar(s, n.toInt)
      }
    }
    withResource(parts) { _ =>
      val cv = if (parts.size == 1) {
        parts.head.incRefCount()
      } else {
        ColumnVector.concatenate(parts: _*)
      }
      GpuColumnVector.from(cv, IntegerType)
    }
  }

  /** Split boundaries for monotonic task IDs in [0, numTasks). */
  def orderedTaskBoundaries(ids: ColumnVector, numTasks: Int): Array[Int] = {
    if (numTasks <= 1) {
      Array.emptyIntArray
    } else {
      val boundaries = Array.tabulate(numTasks - 1)(_ + 1)
      filteredOffsets(ids, boundaries)
    }
  }

  // Stable filtering preserves the order of the source row numbers. Lower bounds give the
  // output offsets even when a task has no surviving rows or there are null mask values.
  private def filteredOffsets(ids: ColumnVector, boundaries: Array[Int]): Array[Int] = {
    if (ids.getRowCount == 0) {
      Array.fill(boundaries.length)(0)
    } else {
      val positions = withResource(new Table(ids)) { sorted =>
        withResource(ColumnVector.fromInts(boundaries: _*)) { offsets =>
          withResource(new Table(offsets)) { keys =>
            sorted.lowerBound(Array(false), keys, Array(false))
          }
        }
      }
      withResource(positions) { _ =>
        withResource(positions.copyToHost()) { host =>
          Array.tabulate(boundaries.length)(i => host.getInt(i))
        }
      }
    }
  }

  def withFiltered(input: Table, mask: ColumnVector, boundaries: Array[Int])(
      consume: (Table, Array[Int]) => Array[Table]): Array[Table] = {
    val width = input.getNumberOfColumns
    val kept = withResource(Scalar.fromInt(0)) { start =>
      withResource(ColumnVector.sequence(start, input.getRowCount.toInt)) { ids =>
        withResource(new Table((Array.tabulate(width)(input.getColumn) :+ ids): _*)) { tagged =>
          tagged.filter(mask)
        }
      }
    }
    withResource(kept) { _ =>
      val offsets = filteredOffsets(kept.getColumn(width), boundaries)
      withResource(new Table(Array.tabulate(width)(kept.getColumn): _*)) { data =>
        consume(data, offsets)
      }
    }
  }
}

private[rapids] case class CrossTaskProjection(
    operatorId: Int,
    inputTypes: Array[DataType],
    outputTypes: Array[DataType],
    filter: Boolean,
    target: Long) {
  import CrossTaskProjection._

  // Estimate fixed-width payloads per row. If the projection exceeds even the combined
  // width of the decoded and filtered inputs, let it gather its own group after filtering.
  // This also keeps the wider output from limiting the size of the decode group.
  private def inputWidth: Long = inputTypes.iterator.map(_.defaultSize.toLong).sum
  private def outputWidth: Long = outputTypes.iterator.map(_.defaultSize.toLong).sum

  def fitsFilterPipeline: Boolean = outputWidth <= 2 * inputWidth

  // A widening projection below the coalesce would run once per reader chunk and
  // concatenate the wider results. Keep it above if two full chunks can fit together.
  def preferCoalescedInput(rows: Int, bytes: Long, goal: Long): Boolean = {
    val width = inputWidth
    width > 0 && outputWidth > width &&
      (bytes <= goal / 2 || rows <= goal / 2 / width)
  }

  // Consume input only on success. A singleton, timeout or split request retains the original
  // input and uses the operator's regular spillable, split-and-retry iterator.
  def tryBatch(input: ColumnarBatch, project: GpuTieredProject,
      stats: Option[CrossTaskExpressions.Stats] = None): Option[ColumnarBatch] = {
    closeOnExcept(input) { _ =>
      tryBorrowed(input, project, stats).map { out =>
        closeOnExcept(out)(_ => withResource(input)(_ => out))
      }
    }
  }

  def tryBorrowed(input: ColumnarBatch, project: GpuTieredProject,
      stats: Option[CrossTaskExpressions.Stats],
      local: Option[() => Unit] = None): Option[ColumnarBatch] = {
    val result = {
      val rows = input.numRows()
      val size = math.max(GpuColumnVector.getTotalDeviceMemoryUsed(input),
        rows.toLong * math.max(8L, outputWidth))
      val batcher = if (filter) filters else projects
      if (size >= target) stats.foreach(_.large += 1)
      GpuSemaphore.acquireIfNecessary(TaskContext.get())
      val sample = stats.map(_ => new CrossTaskBatcher.Sample)
      val answer = batcher.submitWithWork((CrossTaskBatcher.stage, operatorId), size, rows,
          target, Int.MaxValue, local, sample, sealPair = true) {
        GpuColumnVector.from(input)
      } { tables =>
        val offsets = tables.map(_.getRowCount.toInt).scanLeft(0)(_ + _).tail.init.toArray
        val outputs = withRetryNoSplit[Array[Table]] {
          val combined = GpuMetric.nsOption(stats.map(_.concatTime)) {
            Table.concatenate(tables: _*)
          }
          withResource(combined) { merged =>
            withResource(GpuColumnVector.from(merged, inputTypes)) { batch =>
              withResource(project.project(batch)) { projected =>
                withResource(GpuColumnVector.from(projected)) { out =>
                  def split(table: Table, indices: Array[Int]): Array[Table] =
                    GpuMetric.nsOption(stats.map(_.splitTime)) {
                      CrossTaskBatcher.split(table, indices)
                    }
                  if (filter) {
                    withFiltered(merged, out.getColumn(0), offsets)(split)
                  } else {
                    split(out, offsets)
                  }
                }
              }
            }
          }
        }
        stats.foreach(_.group += 1)
        outputs
      }
      stats.foreach(s => sample.foreach(s.record))
      answer
    }
    if (result.isEmpty) stats.foreach(_.miss += 1)
    result.map { table =>
      withResource(table) { _ =>
        stats.foreach { counters =>
          counters.input += 1
          counters.row += input.numRows()
        }
        GpuColumnVector.from(table, outputTypes)
      }
    }
  }
}
