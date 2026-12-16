/*
 * Copyright (c) 2020-2026, NVIDIA CORPORATION.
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

import ai.rapids.cudf.{ColumnVector, Cuda, DType, PartitionedTable, Scalar, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.RmmRapidsRetryIterator.withRetryNoSplit
import com.nvidia.spark.rapids.shims.ShimExpression

import org.apache.spark.internal.Logging
import org.apache.spark.sql.catalyst.expressions.{Expression, HiveHash, Murmur3Hash}
import org.apache.spark.sql.catalyst.plans.physical.HashPartitioning
import org.apache.spark.sql.rapids.{GpuHashExpression, GpuHiveHash, GpuMurmur3Hash, GpuPmod}
import org.apache.spark.sql.types.{DataType, IntegerType}
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Trait requiring a hash function to provide the partitioning functionality for its children.
 */
trait GpuHashPartitioner extends Serializable {
  protected def hashFunc: GpuHashExpression

  protected final def hashPartitionAndClose(batch: ColumnarBatch, numPartitions: Int,
      nvtxId: NvtxId): PartitionedTable = {
    withResource(batch) { cb =>
      withResource(partitionIds(cb, numPartitions, nvtxId)) { parts =>
        withResource(GpuColumnVector.from(cb)) { table =>
          table.partition(parts, numPartitions)
        }
      }
    }
  }

  /** Returns the partition ID of each row in `cb`. The caller closes the result. */
  protected final def partitionIds(cb: ColumnarBatch, numPartitions: Int,
      nvtxId: NvtxId): ColumnVector = nvtxId {
    if (hashFunc.children.isEmpty) {
      // Spark permits HashPartitioning with no expressions. The hash is the initial seed for
      // every row, so preserve the CPU partition ID and partition count without asking cuDF
      // to hash zero input columns.
      val emptyHash = hashFunc match {
        case GpuMurmur3Hash(_, seed) => seed
        case GpuHiveHash(_) => 0
        case other => throw new IllegalStateException(
          s"Unsupported empty hash expression: ${other.getClass.getSimpleName}")
      }
      val partitionId = Math.floorMod(emptyHash, numPartitions)
      withResource(GpuScalar.from(partitionId, IntegerType)) { partLit =>
        ColumnVector.fromScalar(partLit, cb.numRows)
      }
    } else {
      hashFunc match {
        case GpuMurmur3Hash(keys, seed) =>
          GpuMurmur3Hash.computePartitionIds(cb, keys, seed, numPartitions)
        case other =>
          withResource(other.columnarEval(cb)) { hash =>
            withResource(GpuScalar.from(numPartitions, IntegerType)) { partsLit =>
              hash.getBase.pmod(partsLit, DType.INT32)
            }
          }
      }
    }
  }
}

abstract class GpuHashPartitioningBase(expressions: Seq[Expression], numPartitions: Int,
    hashMode: HashMode)
  extends GpuExpression with ShimExpression with GpuPartitioning with GpuHashPartitioner {

  override def children: Seq[Expression] = expressions
  override def nullable: Boolean = false
  override def dataType: DataType = IntegerType

  override lazy val hashFunc: GpuHashExpression =
    GpuHashPartitioningBase.toHashExpr(hashMode, expressions)

  /** Hash partitions and closes `batch`. Returns each partition's start row and the columns. */
  def partitionInternalAndClose(batch: ColumnarBatch): (Array[Int], Array[GpuColumnVector]) = {
    if (batch.numCols() == 0) {
      partitionRowsOnlyAndClose(batch)
    } else {
      partitionColumnsAndClose(batch)
    }
  }

  private def partitionColumnsAndClose(
      batch: ColumnarBatch): (Array[Int], Array[GpuColumnVector]) = {
    val types = GpuColumnVector.extractTypes(batch)
    val partedTable = hashPartitionAndClose(batch, numPartitions, NvtxRegistry.CALCULATE_PART)
    withResource(partedTable) { partedTable =>
      // Table.partition() returns numPartitions + 1 elements (last is total row count),
      // but downstream code expects numPartitions elements, so drop the last one
      val parts = partedTable.getPartitions.dropRight(1)
      val tp = partedTable.getTable
      val columns = (0 until partedTable.getNumberOfColumns.toInt).zip(types).map {
        case (index, sparkType) =>
          GpuColumnVector.from(tp.getColumn(index).incRefCount(), sparkType)
      }
      (parts, columns.toArray)
    }
  }

  private def partitionRowsOnlyAndClose(
      batch: ColumnarBatch): (Array[Int], Array[GpuColumnVector]) = {
    val offsets = withResource(batch) { cb =>
      withResource(partitionIds(cb, numPartitions, NvtxRegistry.CALCULATE_PART)) { ids =>
        // cuDF needs a column to make a Table, so partition the partition IDs themselves.
        withResource(new Table(ids)) { idTable =>
          withResource(idTable.partition(ids, numPartitions))(_.getPartitions)
        }
      }
    }
    // Drop the last offset, which is the total row count.
    (offsets.dropRight(1), Array.empty)
  }

  override def columnarEvalAny(batch: ColumnarBatch): Any = {
    //  We are doing this here because the cudf partition command is at this level
    NvtxRegistry.HASH_PARTITION {
      val numRows = batch.numRows
      val (partitionIndexes, partitionColumns) = {
        NvtxRegistry.HASH_PARTITION_SLICE {
          partitionInternalAndClose(batch)
        }
      }
      sliceInternalGpuOrCpuAndClose(numRows, partitionIndexes, partitionColumns)
    }
  }

  def partitionIdExpression: GpuExpression = GpuPmod(hashFunc, GpuLiteral(numPartitions))

  /**
   * Hash-partitions a cross-task merged GPU batch (`batch`, `taskIds` in `0 .. numTasks - 1`)
   * into `numTasks * numPartitions` buckets in one GPU `Table.partition` call, copies the
   * partitioned columns to host memory in a single D2H transfer, and returns each task's
   * `Array[(ColumnarBatch, Int)]` shuffle slices. Closes `batch` and `taskIds` on all paths.
   */
  private[rapids] def partitionGroupToHostAndClose(
      batch: ColumnarBatch,
      taskIds: GpuColumnVector,
      numTasks: Int,
      partitionTime: GpuMetric): Array[Array[(ColumnarBatch, Int)]] = {
    if (batch.numRows() == 0) {
      withResource(batch) { _ =>
        withResource(taskIds) { _ =>
          Array.fill(numTasks)(Array.empty[(ColumnarBatch, Int)])
        }
      }
    } else {
      partitionTime.ns {
        NvtxRegistry.HASH_PARTITION {
          val types = GpuColumnVector.extractTypes(batch)
          val numParts = numPartitions
          val bucketIds = closeOnExcept(Seq[AutoCloseable](batch, taskIds)) { _ =>
            withResource(partitionIds(batch, numParts, NvtxRegistry.CALCULATE_PART)) { pIds =>
              if (numTasks == 1) {
                pIds.incRefCount()
              } else {
                withResource(Scalar.fromInt(numParts)) { scale =>
                  withResource(taskIds.getBase.mul(scale, DType.INT32)) { scaledTasks =>
                    scaledTasks.add(pIds, DType.INT32)
                  }
                }
              }
            }
          }
          val partedTable = withResource(taskIds) { _ =>
            withResource(batch) { cb =>
              withResource(bucketIds) { bIds =>
                withResource(GpuColumnVector.from(cb)) { tbl =>
                  tbl.partition(bIds, numTasks * numParts)
                }
              }
            }
          }
          val (offsets, totalDeviceBytes, hostBases) = withResource(partedTable) { pt =>
            val offs = pt.getPartitions
            val tp = pt.getTable
            val devCols = (0 until tp.getNumberOfColumns.toInt).safeMap { c =>
              val cv = tp.getColumn(c)
              cv.getNullCount
              cv.incRefCount()
            }
            withResource(devCols) { dCols =>
              val devArr = dCols.toArray
              val devBytes = devArr.map(_.getDeviceMemorySize).sum
              val hCols = NvtxIdWithMetrics(NvtxRegistry.PARTITION_D2H, shuffleD2hCopyTime) {
                val asyncHost = withRetryNoSplit {
                  devArr.safeMap(_.copyToHostAsync(Cuda.DEFAULT_STREAM))
                }
                closeOnExcept(asyncHost) { _ =>
                  Cuda.DEFAULT_STREAM.sync()
                }
                asyncHost
              }
              (offs, devBytes, hCols)
            }
          }
          val cpuBatchLimit = maxCpuShuffleBatchSize
          val mightSplit = totalDeviceBytes > cpuBatchLimit
          withResource(hostBases) { hBases =>
            val perTask = new Array[Array[(ColumnarBatch, Int)]](numTasks)
            val guard = new ArrayBuffer[ColumnarBatch]()
            closeOnExcept(guard) { _ =>
              var t = 0
              while (t < numTasks) {
                val baseBucket = t * numParts
                val taskStart = offsets(baseBucket)
                val taskEnd = offsets(baseBucket + numParts)
                if (taskEnd <= taskStart) {
                  perTask(t) = Array.empty
                } else {
                  val taskHostCols = types.indices.safeMap { c =>
                    new RapidsHostColumnVector(types(c), hBases(c).incRefCount())
                  }.toArray
                  val taskSlices = withResource(taskHostCols) { thCols =>
                    val outBuf = new ArrayBuffer[(ColumnarBatch, Int)]()
                    val sliceGuard = new ArrayBuffer[ColumnarBatch]()
                    closeOnExcept(sliceGuard) { _ =>
                      var p = 0
                      while (p < numParts) {
                        val sOff = offsets(baseBucket + p)
                        val eOff = offsets(baseBucket + p + 1)
                        if (eOff > sOff) {
                          val sb = sliceBatch(thCols, sOff, eOff)
                          if (mightSplit) {
                            val sz = closeOnExcept(sb) { _ =>
                              SlicedGpuColumnVector.getTotalHostMemoryUsed(sb)
                            }
                            val nOut = math.ceil(sz.toDouble / cpuBatchLimit).toInt
                            if (nOut > 1) {
                              resliceHostBatch(sb, nOut).foreach { sub =>
                                sliceGuard += sub
                                outBuf += ((sub, p))
                              }
                            } else {
                              sliceGuard += sb
                              outBuf += ((sb, p))
                            }
                          } else {
                            sliceGuard += sb
                            outBuf += ((sb, p))
                          }
                        }
                        p += 1
                      }
                      sliceGuard.clear()
                      outBuf.toArray
                    }
                  }
                  taskSlices.foreach(kv => guard += kv._1)
                  perTask(t) = taskSlices
                }
                t += 1
              }
              guard.clear()
              perTask
            }
          }
        }
      }
    }
  }
}

object GpuHashPartitioningBase extends Logging {

  val DEFAULT_HASH_SEED: Int = 42

  private[rapids] def toHashExpr(hashMode: HashMode, keys: Seq[Expression],
      seed: Int = DEFAULT_HASH_SEED): GpuHashExpression = hashMode match {
    case Murmur3Mode => GpuMurmur3Hash(keys, seed)
    case HiveMode => GpuHiveHash(keys)
    case _ => throw new UnsupportedOperationException(s"Unsupported hash mode: $hashMode")
  }

  private[rapids] def hashModeFromCpu(cpuHp: HashPartitioning, conf: RapidsConf): HashMode = {
    var hashMode: HashMode = Murmur3Mode // default to murmur3
    if (conf.isHashFuncPartitioningEnabled && conf.isIncompatEnabled) {
      // One Spark distribution introduces a new field to define the hash function
      // used by HashPartitioning. Since there is no shim for it, so here leverages
      // Java reflection to access it.
      try {
        val hashModeMethod = cpuHp.getClass.getMethod("hashingFunctionClass")
        hashMode = hashModeMethod.invoke(cpuHp) match {
          case m if m == classOf[Murmur3Hash] => Murmur3Mode
          case h if h == classOf[HiveHash] => HiveMode
          case o => UnsupportedMode(o.asInstanceOf[Class[_]].getSimpleName)
        }
        logDebug(s"Found hash function '$hashMode' from CPU hash partitioning.")
      } catch {
        case _: NoSuchMethodException => // not the customized spark distributions, noop
          logDebug("Use murmur3 for GPU hash partitioning.")
      }
    }
    hashMode
  }

}
