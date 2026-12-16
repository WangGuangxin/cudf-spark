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

package org.apache.spark.sql.rapids.tools

import org.apache.spark.network.util.JavaUtils
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.execution.{FileSourceScanExec, FilterExec, ProjectExec, SortExec, SparkPlan,
  TakeOrderedAndProjectExec}
import org.apache.spark.sql.execution.aggregate.HashAggregateExec
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, SortMergeJoinExec}

/** Driver-only experiment. Inspect the current plan before Spark inserts required exchanges. */
object PlannedPartitions {
  private def projectedBytes(plan: SparkPlan): Option[BigInt] = {
    var grouped = false
    var filtered = false
    var broadcast = false
    var total = BigInt(0)
    val unsupported = plan.exists {
      case scan: FileSourceScanExec =>
        val full = scan.relation.dataSchema.defaultSize
        val projected = scan.requiredSchema.defaultSize
        val raw = scan.relation.sizeInBytes
        if (projected <= 0 || projected > full || raw <= 0) {
          true
        } else {
          total += (BigInt(raw) * projected + full - 1) / full
          false
        }
      case agg: HashAggregateExec =>
        grouped ||= agg.groupingExpressions.nonEmpty
        false
      case _: FilterExec =>
        filtered = true
        false
      case _: BroadcastHashJoinExec =>
        broadcast = true
        false
      case _: ProjectExec | _: SortMergeJoinExec | _: SortExec | _: TakeOrderedAndProjectExec =>
        false
      case _ => true // Includes explicit exchanges, coalesces and unsupported data sources.
    }
    if (unsupported || !grouped || !filtered || !broadcast) None else Some(total)
  }

  // Projected scan bytes are a sizing proxy, not an upper bound on shuffle or device memory.
  private[tools] def choose(
      size: BigInt,
      ceiling: Int,
      cpuSlots: Long,
      gpuSlots: Long,
      batch: Long): Int = {
    if (size <= 0 || batch <= 0 || cpuSlots <= 0 || gpuSlots <= 0) {
      ceiling
    } else {
      val waves = BigInt(cpuSlots).max(BigInt(gpuSlots) * 2)
      waves.max((size + batch - 1) / batch).min(ceiling).toInt
    }
  }

  def initial(frame: DataFrame, ceiling: Int): Int = {
    val session = frame.sparkSession
    val conf = session.conf
    val resources = session.sparkContext.getConf
    if (!conf.get("spark.sql.adaptive.enabled").toBoolean ||
        !conf.get("spark.sql.adaptive.coalescePartitions.enabled").toBoolean ||
        !conf.get("spark.cudf.sql.enabled", "true").toBoolean ||
        resources.getBoolean("spark.dynamicAllocation.enabled", false) ||
        resources.getBoolean("spark.cudf.sql.concurrentGpuTasks.dynamic", false) ||
        resources.getInt("spark.executor.resource.gpu.amount", 0) != 1) {
      ceiling
    } else {
      val n = resources.getInt("spark.executor.instances", 0).toLong
      val cores = resources.getInt("spark.executor.cores", 0)
      val cpus = resources.getInt("spark.task.cpus", 1)
      val cpuSlots = n * (cores / cpus)
      val gpuSlots = n * resources.getInt("spark.cudf.sql.concurrentGpuTasks", 0)
      val batch = JavaUtils.byteStringAsBytes(conf.get("spark.cudf.sql.batchSizeBytes", "0"))
      if (batch <= 0 || cpuSlots <= 0 || gpuSlots <= 0 || cpuSlots >= ceiling) {
        ceiling
      } else {
        projectedBytes(frame.queryExecution.sparkPlan)
          .map(choose(_, ceiling, cpuSlots, gpuSlots, batch)).getOrElse(ceiling)
      }
    }
  }
}
