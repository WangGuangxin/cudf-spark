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

import ai.rapids.cudf.ColumnVector
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.shims.GpuHashPartitioning
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.ExprId
import org.apache.spark.sql.types.{DataType, LongType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class CrossTaskShuffleSlicingSuite extends AnyFunSuite {
  test("TerminalShuffleOp matches per-task GpuHashPartitioning across empty and non-empty tasks") {
    val ref = GpuBoundReference(0, LongType, nullable = false)(ExprId(2), "k")
    val part = GpuHashPartitioning(Seq(ref), numPartitions = 4)
    val shuffleOp = CrossTaskFusion.TerminalShuffleOp(part, NoopMetric)
    val pipeline = CrossTaskFusion.Pipeline(
      2L, 101, Array[DataType](LongType), Array[DataType](LongType),
      Seq.empty, None, NoopMetric, Some(shuffleOp))

    val task0Vals = Seq(10L, 11L, 12L)
    val task2Vals = Seq(20L, 21L, 22L, 23L)
    val allVals = task0Vals ++ task2Vals

    val inputBatch = withResource(ColumnVector.fromLongs(allVals: _*)) { cv =>
      new ColumnarBatch(Array(GpuColumnVector.from(cv.incRefCount(), LongType)), allVals.length)
    }
    val res = pipeline.evaluateWithCounts(inputBatch, Array(3L, 0L, 4L))
    assert(res.tables.isEmpty)
    assert(res.hostPartitions.isDefined)
    val grouped = res.hostPartitions.get
    try {
      def readHostParts(slices: Array[(ColumnarBatch, Int)]): Seq[(Int, Long)] = {
        slices.toSeq.flatMap { case (cb, pid) =>
          val col = cb.column(0)
          (0 until cb.numRows()).map(r => (pid, col.getLong(r)))
        }.sorted
      }

      def singleTaskExpected(vals: Seq[Long]): Seq[(Int, Long)] = {
        val singleBatch = withResource(ColumnVector.fromLongs(vals: _*)) { cv =>
          new ColumnarBatch(Array(GpuColumnVector.from(cv.incRefCount(), LongType)), vals.length)
        }
        val singleSlices = part.columnarEvalAny(singleBatch)
          .asInstanceOf[Array[(ColumnarBatch, Int)]]
        try {
          readHostParts(singleSlices)
        } finally {
          singleSlices.map(_._1).safeClose()
        }
      }

      assert(readHostParts(grouped(0)) == singleTaskExpected(task0Vals))
      assert(grouped(1).isEmpty)
      assert(readHostParts(grouped(2)) == singleTaskExpected(task2Vals))
    } finally {
      grouped.foreach(_.map(_._1).safeClose())
    }
  }
}
