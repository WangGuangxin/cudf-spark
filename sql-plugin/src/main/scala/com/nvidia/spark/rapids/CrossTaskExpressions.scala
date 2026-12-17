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

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.sql.catalyst.expressions.Expression
import org.apache.spark.sql.rapids.{GpuAnd, GpuEqualTo, GpuGreaterThan, GpuGreaterThanOrEqual, GpuLength, GpuLessThan, GpuLessThanOrEqual, GpuLower, GpuNot, GpuOr, GpuUpper}
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch

/** Batch only the columns used by row-local expressions. The original task keeps all other
 * columns, including cached columns, and evaluates any CPU bridge on its own input.
 */
private[rapids] object CrossTaskExpressions {
  private val groups = "crossTaskExpressionGroups"
  private val inputs = "crossTaskExpressionInputs"
  private val rows = "crossTaskExpressionRows"
  private val misses = "crossTaskExpressionMisses"
  private val oversized = "crossTaskExpressionOversized"

  private val singleton = "crossTaskExpressionSingletons"
  private val rejected = "crossTaskExpressionRejected"
  private val timeout = "crossTaskExpressionTimeouts"
  private val waitTime = "crossTaskExpressionWait"
  private val joinTime = "crossTaskExpressionJoin"
  private val concatTime = "crossTaskExpressionConcat"
  private val splitTime = "crossTaskExpressionSplit"
  private val localTime = "crossTaskExpressionLocal"

  def metrics(op: GpuExec): Map[String, GpuMetric] = {
    if (!CrossTaskBatcher.enabled(op.conf)) {
      Map.empty
    } else {
      Map(groups -> "groups", inputs -> "inputs", rows -> "rows",
        misses -> "fallbacks", oversized -> "oversized inputs", singleton -> "singletons",
        rejected -> "rejected inputs", timeout -> "timeouts").map { case (key, name) =>
        key -> op.createMetric(GpuMetric.MODERATE_LEVEL, "cross-task expression " + name)
      } ++ Map(waitTime -> "wait", joinTime -> "join delay", concatTime -> "concat",
        splitTime -> "split", localTime -> "local work").map { case (key, name) =>
        key -> op.createNanoTimingMetric(GpuMetric.MODERATE_LEVEL,
          "cross-task expression " + name + " time")
      }
    }
  }

  final case class Stats(group: GpuMetric, input: GpuMetric, row: GpuMetric,
      miss: GpuMetric, large: GpuMetric, single: GpuMetric, reject: GpuMetric,
      timedOut: GpuMetric, waitTime: GpuMetric, joinTime: GpuMetric, concatTime: GpuMetric,
      splitTime: GpuMetric, localTime: GpuMetric) {
    def record(sample: CrossTaskBatcher.Sample): Unit = {
      if (sample.singleton) single += 1
      if (sample.rejected) reject += 1
      if (sample.timeout) timedOut += 1
      waitTime += sample.waitNs
      joinTime += sample.joinNs
    }
  }

  def stats(op: GpuExec): Option[Stats] = op.allMetrics.get(groups).map { g =>
    Stats(g, op.gpuLongMetric(inputs), op.gpuLongMetric(rows),
      op.gpuLongMetric(misses), op.gpuLongMetric(oversized), op.gpuLongMetric(singleton),
      op.gpuLongMetric(rejected), op.gpuLongMetric(timeout), op.gpuLongMetric(waitTime),
      op.gpuLongMetric(joinTime), op.gpuLongMetric(concatTime), op.gpuLongMetric(splitTime),
      op.gpuLongMetric(localTime))
  }

  // Determinism alone does not exclude partition state, UDFs, CPU bridges or ANSI failures.
  // Only share known row-local operations. Keep all other work on the original task.
  private[rapids] def eligible(e: Expression): Boolean = e match {
    case b: GpuBoundReference => CrossTaskProjection.supportedType(b.dataType)
    case l: GpuLiteral => CrossTaskProjection.supportedType(l.dataType)
    case _: GpuAlias | _: GpuIsNotNull | _: GpuIsNull | _: GpuAnd | _: GpuOr | _: GpuNot |
         _: GpuEqualTo | _: GpuGreaterThan | _: GpuGreaterThanOrEqual | _: GpuLessThan |
         _: GpuLessThanOrEqual | _: GpuUpper | _: GpuLower | _: GpuLength =>
      e.deterministic && e.children.forall(eligible)
    case _ => false
  }

  final case class Compact(extract: GpuTieredProject, compute: GpuTieredProject)

  // Collect direct inputs once. Send validity predicates instead of moving variable-width
  // payloads when only their nullability matters.
  private[rapids] def compact(exprs: Seq[GpuExpression]): Compact = {
    val cols = ArrayBuffer.empty[GpuExpression]
    def slot(expr: GpuExpression, ref: GpuBoundReference): GpuBoundReference = {
      val existing = cols.indexOf(expr)
      val index = if (existing >= 0) existing else {
        cols += expr
        cols.size - 1
      }
      GpuBoundReference(index, expr.dataType, expr.nullable)(ref.exprId, ref.name)
    }
    val remapped = exprs.map { expr =>
      expr.transformDown {
        case e @ GpuIsNotNull(b: GpuBoundReference) if b.dataType == StringType =>
          slot(e, b)
        case e @ GpuIsNull(b: GpuBoundReference) if b.dataType == StringType =>
          slot(e, b)
        case b: GpuBoundReference => slot(b, b)
      }.asInstanceOf[GpuExpression]
    }
    Compact(GpuTieredProject(List(cols.toList)), GpuTieredProject(List(remapped.toList)))
  }

  final case class Plan(compact: Compact, projection: CrossTaskProjection, counters: Stats) {
    // Keep the task input and its compact view alive until the group has responded.
    def evaluate(input: ColumnarBatch): Option[ColumnarBatch] = {
      if (input.numRows() == 0) {
        None
      } else {
        withResource(compact.extract.project(input)) { narrow =>
          // Reuse extracted validity columns even when no peer arrives.
          projection.tryBorrowed(narrow, compact.compute, Some(counters))
            .orElse(Some(compact.compute.project(narrow)))
        }
      }
    }
  }

  private def plan(op: GpuExec, bound: Seq[GpuExpression]): Option[Plan] = {
    stats(op).flatMap { counters =>
      val expressions = compact(bound)
      val in = expressions.extract.exprTiers.head.map(_.dataType)
      CrossTaskProjection.plan(op.conf, op.id, expressions.compute, in,
        bound.map(_.dataType), filter = false).map(Plan(expressions, _, counters))
    }
  }

  def predicate(f: GpuFilterExec, condition: GpuTieredProject): Option[Plan] = {
    if (CrossTaskBatcher.enabled(f.conf) && condition.exprTiers.size == 1 &&
        condition.exprTiers.head.size == 1 && eligible(condition.exprTiers.head.head) &&
        !CrossTaskFusion.dumping(f)) {
      plan(f, condition.exprTiers.head)
    } else {
      None
    }
  }

  // Non-negative slots index shared columns. Negative slots encode local index i as -1-i.
  private[rapids] def outputSlots(width: Int, selected: Seq[Int]): Array[Int] = {
    val indices = selected.zipWithIndex.toMap
    var local = 0
    Array.tabulate(width) { i =>
      indices.getOrElse(i, {
        local += 1
        -local
      })
    }
  }

  final case class Partial(group: Plan, remaining: GpuTieredProject, slots: Array[Int]) {
    // Run within the ordinary projection retry boundary. Only the compact view is shared.
    // An early peer may finish the GPU work while this task is still in a CPU bridge.
    def project(input: ColumnarBatch): ColumnarBatch = {
      withResource(group.compact.extract.project(input)) { narrow =>
        withResource(ArrayBuffer.empty[ColumnarBatch]) { local =>
          def computeLocal(): Unit = {
            local += group.counters.localTime.ns(remaining.project(input))
          }
          val grouped = group.projection.tryBorrowed(narrow, group.compact.compute,
            Some(group.counters), Some(() => computeLocal()))
          withResource(grouped.getOrElse(group.compact.compute.project(narrow))) { shared =>
            // Admission can reject the input before the local callback is invoked.
            if (local.isEmpty) computeLocal()
            require(shared.numRows() == input.numRows() && local.head.numRows() == input.numRows())
            val cols = slots.toSeq.safeMap { slot =>
              val c = if (slot >= 0) shared.column(slot) else local.head.column(-1 - slot)
              val gpu = c.asInstanceOf[GpuColumnVector]
              GpuColumnVector.from(gpu.getBase.incRefCount(), gpu.dataType())
            }
            new ColumnarBatch(cols.toArray, input.numRows())
          }
        }
      }
    }
  }

  def partial(p: GpuProjectExec): Option[Partial] = {
    if (!CrossTaskBatcher.enabled(p.conf) || CrossTaskFusion.dumping(p) ||
        !p.projectList.forall(_.deterministic)) {
      None
    } else {
      val original = p.child.output
      val selected = p.projectList.zipWithIndex.flatMap {
        case (a: GpuAlias, idx) if a.child.isInstanceOf[GpuUpper] ||
            a.child.isInstanceOf[GpuLower] || a.child.isInstanceOf[GpuLength] =>
          val bound = GpuBindReferences.bindGpuReferences(Seq(a), original, p.allMetrics).head
          if (eligible(bound)) Some((idx, bound)) else None
        case _ => None
      }
      if (selected.isEmpty || selected.size == p.projectList.size) {
        None
      } else {
        plan(p, selected.map(_._2)).map { group =>
          val slots = outputSlots(p.projectList.size, selected.map(_._1))
          val exprs = p.projectList.zipWithIndex.collect { case (expr, i) if slots(i) < 0 => expr }
          val remaining = GpuBindReferences.bindGpuReferencesTiered(
            exprs, original, p.conf, p.allMetrics)
          Partial(group, remaining, slots)
        }
      }
    }
  }
}
