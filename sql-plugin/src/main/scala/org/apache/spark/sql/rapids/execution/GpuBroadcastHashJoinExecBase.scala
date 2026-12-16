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

package org.apache.spark.sql.rapids.execution

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids._
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.GpuSplitAndRetryOOM
import com.nvidia.spark.rapids.shims.{GpuBroadcastJoinMeta, ShimBinaryExecNode}

import org.apache.spark.TaskContext
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, Expression, NamedExpression}
import org.apache.spark.sql.catalyst.plans.{Inner, JoinType, LeftAnti, LeftOuter, LeftSemi}
import org.apache.spark.sql.catalyst.plans.physical.{BroadcastDistribution, Distribution, Partitioning, UnspecifiedDistribution}
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.execution.adaptive.BroadcastQueryStageExec
import org.apache.spark.sql.execution.exchange.ReusedExchangeExec
import org.apache.spark.sql.execution.joins.{BroadcastHashJoinExec, HashedRelationBroadcastMode}
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.types.IntegerType
import org.apache.spark.sql.vectorized.ColumnarBatch

abstract class GpuBroadcastHashJoinMetaBase(
    join: BroadcastHashJoinExec,
    conf: RapidsConf,
    parent: Option[RapidsMeta[_, _, _]],
    rule: DataFromReplacementRule)
  extends GpuBroadcastJoinMeta[BroadcastHashJoinExec](join, conf, parent, rule) {

  val leftKeys: Seq[BaseExprMeta[_]] =
    join.leftKeys.map(GpuOverrides.wrapExpr(_, conf, Some(this)))
  val rightKeys: Seq[BaseExprMeta[_]] =
    join.rightKeys.map(GpuOverrides.wrapExpr(_, conf, Some(this)))
  val conditionMeta: Option[BaseExprMeta[_]] =
    join.condition.map(GpuOverrides.wrapExpr(_, conf, Some(this)))
  val buildSide: GpuBuildSide = GpuJoinUtils.getGpuBuildSide(join.buildSide)

  override val namedChildExprs: Map[String, Seq[BaseExprMeta[_]]] =
    JoinTypeChecks.equiJoinMeta(leftKeys, rightKeys, conditionMeta)

  override val childExprs: Seq[BaseExprMeta[_]] = leftKeys ++ rightKeys ++ conditionMeta

  override protected def runChildExprBridgeOptimization(): Unit = {
    GpuCpuBridgeOptimizer.checkAndOptimizeExpressionMetas(leftKeys ++ rightKeys)
    conditionMeta.foreach { cond =>
      val leftExprIds = join.left.output.map(_.exprId)
      val rightExprIds = join.right.output.map(_.exprId)
      if (AstUtil.canExtractNonAstConditionIfNeed(cond, leftExprIds, rightExprIds)) {
        GpuCpuBridgeOptimizer.checkAndOptimizeNonAstSubtrees(cond)
      } else {
        // Inner joins can consume a bridged post-filter. Joins that require an AST condition
        // will call requireAstForGpuOn later and reject GPU execution if the bridge remains.
        GpuCpuBridgeOptimizer.checkAndOptimizeExpressionMetas(Seq(cond))
      }
    }
  }

  override def tagPlanForGpu(): Unit = {
    GpuHashJoin.tagJoin(this, join.joinType, buildSide, join.leftKeys, join.rightKeys,
      conditionMeta)
    GpuHashJoin.tagBuildSide(this, join.joinType, buildSide)
    val Seq(leftChild, rightChild) = childPlans
    val buildSideMeta = buildSide match {
      case GpuBuildLeft => leftChild
      case GpuBuildRight => rightChild
    }

    if (!canBuildSideBeReplaced(buildSideMeta)) {
      if (conf.isSqlExplainOnlyEnabled && wrapped.conf.adaptiveExecutionEnabled) {
        willNotWorkOnGpu("explain only mode with AQE, we cannot determine " +
          "if the broadcast for this join is on the GPU too")
      } else {
        willNotWorkOnGpu("the broadcast for this join must be on the GPU too")
      }
    }

    if (!canThisBeReplaced) {
      buildSideMeta.willNotWorkOnGpu("the BroadcastHashJoin this feeds is not on the GPU")
    }
  }

  // Called in runAfterTagRules for a special post tagging for this broadcast join.
  def checkTagForBuildSide(): Unit = {
    val Seq(leftChild, rightChild) = childPlans
    val buildSideMeta = buildSide match {
      case GpuBuildLeft => leftChild
      case GpuBuildRight => rightChild
    }
    // Check both of the conditions to avoid duplicate reason string.
    if (!canThisBeReplaced && canBuildSideBeReplaced(buildSideMeta)) {
      buildSideMeta.willNotWorkOnGpu("the BroadcastHashJoin this feeds is not on the GPU")
    }
    if (canThisBeReplaced && !canBuildSideBeReplaced(buildSideMeta)) {
      willNotWorkOnGpu("the broadcast for this join must be on the GPU too")
    }
  }

  def convertToGpu(): GpuExec
}

object GpuBroadcastHashJoinExecBase {
  /**
   * Binds a build-side projection that the executor's hash-build cache keeps for rebuilds, which
   * can run in a later task. It has no metrics, since it can outlive the task that creates it.
   * It also leaves both Project AST backends disabled, which drops the wrappers in the Project
   * list, because Project AST evaluators release their native state when the task that compiled
   * them completes, even if another task is still evaluating.
   */
  private[execution] def bindCachedBuildSideProjection(
      projectList: Seq[NamedExpression],
      input: Seq[Attribute],
      conf: SQLConf): GpuTieredProject =
    GpuBindReferences.bindGpuReferencesTieredNoMetrics(projectList, input, conf)
}

abstract class GpuBroadcastHashJoinExecBase(
    leftKeys: Seq[Expression],
    rightKeys: Seq[Expression],
    joinType: JoinType,
    buildSide: GpuBuildSide,
    override val condition: Option[Expression],
    left: SparkPlan,
    right: SparkPlan,
    isNullAwareAntiJoin: Boolean) extends ShimBinaryExecNode with GpuHashJoin {
  import GpuMetric._

  // Mirror Spark BroadcastHashJoinExec: show skew status in plan strings after AQE
  // OptimizeSkewedJoin (Spark 4.2+). Subclasses override isSkewJoin when propagating
  // the CPU flag; older Spark versions keep the GpuHashJoin default of false.
  override def nodeName: String = {
    if (isSkewJoin) super.nodeName + "(skew=true)" else super.nodeName
  }

  // Same checks as Spark
  if (isNullAwareAntiJoin) {
    require(leftKeys.length == 1, "leftKeys length should be 1")
    require(rightKeys.length == 1, "rightKeys length should be 1")
    require(joinType == LeftAnti, "joinType must be LeftAnti.")
    require(buildSide == GpuBuildRight, "buildSide must be BuildRight.")
    require(condition.isEmpty, "null aware anti join optimize condition should be empty.")
  }

  override val outputRowsLevel: MetricsLevel = ESSENTIAL_LEVEL
  override val outputBatchesLevel: MetricsLevel = MODERATE_LEVEL
  override lazy val additionalMetrics: Map[String, GpuMetric] = broadcastJoinMetrics

  protected def broadcastJoinMetrics: Map[String, GpuMetric] = Map(
    OP_TIME_LEGACY -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_OP_TIME_LEGACY),
    STREAM_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_STREAM_TIME),
    JOIN_TIME -> createNanoTimingMetric(DEBUG_LEVEL, DESCRIPTION_JOIN_TIME),
    HASH_TABLE_BUILDS -> createMetric(DEBUG_LEVEL, DESCRIPTION_HASH_TABLE_BUILDS),
    HASH_TABLE_REBUILDS -> createMetric(DEBUG_LEVEL, DESCRIPTION_HASH_TABLE_REBUILDS),
    HASH_TABLE_REUSES -> createMetric(DEBUG_LEVEL, DESCRIPTION_HASH_TABLE_REUSES),
    CPU_BRIDGE_PROCESSING_TIME -> createNanoTimingMetric(DEBUG_LEVEL, 
      DESCRIPTION_CPU_BRIDGE_PROCESSING_TIME),
    CPU_BRIDGE_WAIT_TIME -> createNanoTimingMetric(DEBUG_LEVEL, 
      DESCRIPTION_CPU_BRIDGE_WAIT_TIME))

  override def requiredChildDistribution: Seq[Distribution] = {
    val mode = HashedRelationBroadcastMode(buildKeys)
    buildSide match {
      case GpuBuildLeft =>
        BroadcastDistribution(mode) :: UnspecifiedDistribution :: Nil
      case GpuBuildRight =>
        UnspecifiedDistribution :: BroadcastDistribution(mode) :: Nil
    }
  }

  override def outputPartitioning: Partitioning = streamedPlan.outputPartitioning

  private def splitBroadcastPlan(plan: SparkPlan): (SparkPlan, List[GpuProjectExec]) = plan match {
    case project: GpuProjectExec =>
      val (broadcastPlan, projects) = splitBroadcastPlan(project.child)
      (broadcastPlan, project :: projects)
    case _ =>
      (plan, List.empty)
  }

  protected def getBroadcastPlan(plan: SparkPlan): SparkPlan = splitBroadcastPlan(plan)._1

  def broadcastExchange: GpuBroadcastExchangeExec = getBroadcastPlan(buildPlan) match {
    case bqse: BroadcastQueryStageExec if bqse.plan.isInstanceOf[GpuBroadcastExchangeExec] =>
      bqse.plan.asInstanceOf[GpuBroadcastExchangeExec]
    case bqse: BroadcastQueryStageExec if bqse.plan.isInstanceOf[ReusedExchangeExec] =>
      bqse.plan.asInstanceOf[ReusedExchangeExec].child.asInstanceOf[GpuBroadcastExchangeExec]
    case gpu: GpuBroadcastExchangeExec => gpu
    case reused: ReusedExchangeExec => reused.child.asInstanceOf[GpuBroadcastExchangeExec]
  }

  @transient private lazy val buildSidePostProjects = splitBroadcastPlan(buildPlan)._2.reverse

  private def makeBuildSidePostProjection(
      bindProject: GpuProjectExec => GpuTieredProject):
      Option[ColumnarBatch => ColumnarBatch] = {
    if (buildSidePostProjects.nonEmpty) {
      val boundProjects = buildSidePostProjects.map(bindProject)
      Some((batch: ColumnarBatch) => boundProjects.foldLeft(batch) {
        case (currentBatch, boundProject) =>
          boundProject.projectAndCloseWithRetrySingleBatch(
            SpillableColumnarBatch(currentBatch, SpillPriorities.ACTIVE_ON_DECK_PRIORITY))
      })
    } else {
      None
    }
  }

  protected def buildSidePostProjection: Option[ColumnarBatch => ColumnarBatch] = {
    // Spark prepares the build subtree before the join executes. The extracted projects are
    // evaluated manually, so wait here before binding them and any subsequent cached projection.
    buildSidePostProjects.foreach(SparkPlanSubqueries.waitForSubqueries)
    makeBuildSidePostProjection { project =>
      // Match GpuProjectExec's tiered binding so build-side extraction has the same
      // splitting, retry, and metric behavior as a normal project.
      GpuBindReferences.bindGpuReferencesTiered(
        project.projectList, project.child.output, conf, allMetrics,
        enableAst = RapidsConf.ENABLE_PROJECT_AST.get(conf),
        enableAstJit = RapidsConf.ENABLE_PROJECT_AST_JIT.get(conf))
    }
  }

  private def cachedBuildSidePostProjection: Option[ColumnarBatch => ColumnarBatch] = {
    makeBuildSidePostProjection { project =>
      GpuBroadcastHashJoinExecBase.bindCachedBuildSideProjection(
        project.projectList, project.child.output, conf)
    }
  }

  protected def buildSidePostProjectionKey: Seq[Seq[Expression]] = {
    buildSidePostProjects.map { project =>
      project.projectList.map(_.canonicalized)
    }
  }

  override def doExecute(): RDD[InternalRow] =
    throw new IllegalStateException(
      "GpuBroadcastHashJoin does not support row-based processing")

  def crossTaskJoinStep(): Option[(CrossTaskFusion.BroadcastJoinOp, SparkPlan)] = {
    val joinTypeSupported = (buildSide == GpuBuildRight &&
        (joinType == Inner || joinType == LeftOuter ||
          joinType == LeftSemi || joinType == LeftAnti)) ||
      (buildSide == GpuBuildLeft && joinType == Inner)
    if (!CrossTaskFusion.anyScanBatchingEnabled(conf) ||
        isNullAwareAntiJoin || condition.isDefined ||
        !joinTypeSupported || CrossTaskFusion.dumping(this) ||
        !streamedPlan.output.forall(a => CrossTaskProjection.supportedType(a.dataType)) ||
        !output.forall(a => CrossTaskProjection.supportedType(a.dataType)) ||
        !boundStreamKeys.forall(CrossTaskProjection.supportedExpr) ||
        !boundBuildKeys.forall(CrossTaskProjection.supportedExpr)) {
      None
    } else {
      val numOutputRows = gpuLongMetric(GpuMetric.NUM_OUTPUT_ROWS)
      val numOutputBatches = gpuLongMetric(GpuMetric.NUM_OUTPUT_BATCHES)
      val opTime = gpuLongMetric(GpuMetric.OP_TIME_LEGACY)
      val streamTime = gpuLongMetric(GpuMetric.STREAM_TIME)
      val joinTime = gpuLongMetric(GpuMetric.JOIN_TIME)
      val hashTableBuilds = gpuLongMetric(GpuMetric.HASH_TABLE_BUILDS)
      val hashTableRebuilds = gpuLongMetric(GpuMetric.HASH_TABLE_REBUILDS)
      val hashTableReuses = gpuLongMetric(GpuMetric.HASH_TABLE_REUSES)

      val targetSize = RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)
      val joinOptions = RapidsConf.getJoinOptions(conf, targetSize)
      val enableHashTableReuse = RapidsConf.HASH_TABLE_REUSE.get(conf)
      val broadcastRelation = broadcastExchange.executeColumnarBroadcast[Any]()
      val buildSchema = getBroadcastPlan(buildPlan).schema
      val postProjectionAndClose = buildSidePostProjection
      val (cachedPostProjectionAndClose, cachedPostProjectionKey, cachedBoundBuildKeys) =
        if (enableHashTableReuse) {
          (
            cachedBuildSidePostProjection,
            buildSidePostProjectionKey,
            GpuBindReferences.bindGpuReferencesNoMetrics(buildKeys, buildPlan.output))
        } else {
          (None, Seq.empty[Seq[Expression]], Seq.empty[GpuExpression])
        }
      val localJoinId = id
      val localJoinType = joinType
      val localBuildSide = buildSide
      val localCompareNullsEqual = compareNullsEqual
      val localBuildKeys = buildKeys
      val localBoundBuildKeys = boundBuildKeys
      val localBoundStreamKeys = boundStreamKeys
      val localStreamAttrs = streamedPlan.output
      val localOutputTypes = output.map(_.dataType).toArray
      val localLeftLen = left.output.length
      val filterOutNull = GpuHashJoin.buildSideNeedsNullFilter(
        localJoinType, localCompareNullsEqual, localBuildSide, localBuildKeys)

      def materializeBuild(): (ColumnarBatch, HashBackendProvider) = {
        val (broadcastBuiltBatch, _) =
          GpuBroadcastHelper.getBroadcastBuiltBatchAndStreamIter(
            broadcastRelation, buildSchema, Iterator.empty)
        val provider = closeOnExcept(broadcastBuiltBatch) { _ =>
          val broadcastBatch = broadcastRelation.value match {
            case batch: SerializeConcatHostBuffersDeserializeBatch => Some(batch)
            case _ => None
          }
          if (enableHashTableReuse) {
            broadcastBatch.map { batch =>
              val tc = TaskContext.get()
              val demandId = HashBuildDemandId(localJoinId, tc.stageId(), tc.stageAttemptNumber())
              batch.createCachedHashBackendProvider(localBuildSide, demandId,
                cachedPostProjectionKey, cachedBoundBuildKeys, localCompareNullsEqual,
                filterOutNull, cachedPostProjectionAndClose,
                HashBuildMetrics(hashTableBuilds, hashTableRebuilds, hashTableReuses))
            }.getOrElse(OnDemandHashBackendProvider)
          } else {
            OnDemandHashBackendProvider
          }
        }
        val builtBatch = postProjectionAndClose.map(_(broadcastBuiltBatch))
          .getOrElse(broadcastBuiltBatch)
        (builtBatch, provider)
      }

      def extractTaggedJoinOutput(
          cb: ColumnarBatch,
          taskPos: Int): (ColumnarBatch, GpuColumnVector) = {
        val ids = cb.column(taskPos).asInstanceOf[GpuColumnVector].incRefCount()
        closeOnExcept(ids) { _ =>
          val cols = (0 until cb.numCols()).filter(_ != taskPos).map { i =>
            cb.column(i).asInstanceOf[GpuColumnVector].incRefCount()
          }
          (new ColumnarBatch(cols.toArray, cb.numRows()), ids)
        }
      }

      val runGroup = (batch: ColumnarBatch, taskIds: GpuColumnVector, numTasks: Int) => {
        if (batch.numRows() == 0) {
          withResource(batch) { _ =>
            withResource(taskIds) { _ =>
              val emptyCols = localOutputTypes.safeMap(dt => GpuColumnVector.fromNull(0, dt))
              val out = closeOnExcept(emptyCols) { _ =>
                (new ColumnarBatch(emptyCols.toArray, 0), GpuColumnVector.fromNull(0, IntegerType))
              }
              numOutputBatches += numTasks
              out
            }
          }
        } else {
          val taggedStream = closeOnExcept(taskIds) { _ =>
            withResource(batch) { _ =>
              val cols = (0 until batch.numCols()).map(i =>
                batch.column(i).asInstanceOf[GpuColumnVector].incRefCount()) :+ taskIds
              new ColumnarBatch(cols.toArray, batch.numRows())
            }
          }
          val taskIdAttr = AttributeReference("__cross_task_id", IntegerType, nullable = false)()
          val taggedAttrs = localStreamAttrs :+ taskIdAttr
          val (rawBuilt, provider) = closeOnExcept(taggedStream)(_ => materializeBuild())
          val nullFiltered = closeOnExcept(taggedStream) { _ =>
            if (filterOutNull) {
              val sb = closeOnExcept(rawBuilt)(
                SpillableColumnarBatch(_, SpillPriorities.ACTIVE_ON_DECK_PRIORITY))
              GpuHashJoin.filterNullsWithRetryAndClose(sb, localBoundBuildKeys)
            } else {
              rawBuilt
            }
          }
          val spillableBuilt = closeOnExcept(taggedStream) { _ =>
            withResource(nullFiltered)(LazySpillableColumnarBatch(_, "built"))
          }
          val lazyStream = Iterator.single(taggedStream).map { cb =>
            withResource(cb)(LazySpillableColumnarBatch(_, "stream_batch"))
          }
          val joinIter = new HashJoinIterator(
            spillableBuilt,
            localBoundBuildKeys,
            None,
            lazyStream,
            localBoundStreamKeys,
            taggedAttrs,
            joinOptions,
            localJoinType,
            localBuildSide,
            localCompareNullsEqual,
            None,
            opTime,
            joinTime,
            provider)
          val batches = new ArrayBuffer[ColumnarBatch]()
          closeOnExcept(batches) { _ =>
            withResource(joinIter) { _ =>
              while (joinIter.hasNext) {
                batches += joinIter.next()
              }
            }
            val taskPos = if (localBuildSide == GpuBuildRight) {
              localStreamAttrs.length
            } else {
              localLeftLen + localStreamAttrs.length
            }
            val (outBatch, outIds) = if (batches.isEmpty) {
              val emptyCols = localOutputTypes.safeMap(dt => GpuColumnVector.fromNull(0, dt))
              closeOnExcept(emptyCols) { _ =>
                (new ColumnarBatch(emptyCols.toArray, 0), GpuColumnVector.fromNull(0, IntegerType))
              }
            } else if (batches.length == 1) {
              withResource(batches.head) { single =>
                batches.clear()
                extractTaggedJoinOutput(single, taskPos)
              }
            } else {
              val totalRows = batches.map(_.numRows().toLong).sum
              if (totalRows > Int.MaxValue) {
                throw new GpuSplitAndRetryOOM("Fused broadcast join exceeded batch row limit")
              }
              val taggedTypes = GpuColumnVector.extractTypes(batches.head)
              val merged = RmmRapidsRetryIterator.withRetryNoSplit[ColumnarBatch] {
                withResource(batches.toSeq.safeMap(GpuColumnVector.from)) { tables =>
                  withResource(ai.rapids.cudf.Table.concatenate(tables: _*)) { cat =>
                    GpuColumnVector.from(cat, taggedTypes)
                  }
                }
              }
              batches.safeClose()
              batches.clear()
              withResource(merged)(extractTaggedJoinOutput(_, taskPos))
            }
            numOutputRows += outBatch.numRows()
            numOutputBatches += numTasks
            (outBatch, outIds)
          }
        }
      }

      val runFallback = (it: Iterator[ColumnarBatch]) => {
        val (rawBuilt, provider) =
          GpuBroadcastHelper.getBroadcastBuiltBatchAndStreamIter(
            broadcastRelation,
            buildSchema,
            new CollectTimeIterator(NvtxRegistry.BROADCAST_JOIN_STREAM, it, streamTime)) match {
            case (bBatch, sIter) =>
              val p = closeOnExcept(bBatch) { _ =>
                val broadcastBatch = broadcastRelation.value match {
                  case batch: SerializeConcatHostBuffersDeserializeBatch => Some(batch)
                  case _ => None
                }
                if (enableHashTableReuse) {
                  broadcastBatch.map { batch =>
                    val tc = TaskContext.get()
                    val demandId = HashBuildDemandId(
                      localJoinId, tc.stageId(), tc.stageAttemptNumber())
                    batch.createCachedHashBackendProvider(localBuildSide, demandId,
                      cachedPostProjectionKey, cachedBoundBuildKeys, localCompareNullsEqual,
                      filterOutNull, cachedPostProjectionAndClose,
                      HashBuildMetrics(hashTableBuilds, hashTableRebuilds, hashTableReuses))
                  }.getOrElse(OnDemandHashBackendProvider)
                } else {
                  OnDemandHashBackendProvider
                }
              }
              val built = postProjectionAndClose.map(_(bBatch)).getOrElse(bBatch)
              ((built, sIter), p)
          }
        doJoin(rawBuilt._1, rawBuilt._2, joinOptions, numOutputRows, numOutputBatches,
          opTime, joinTime, provider)
      }

      Some((CrossTaskFusion.BroadcastJoinOp(runGroup, runFallback), streamedPlan))
    }
  }

  protected def doColumnarBroadcastJoin(): RDD[ColumnarBatch] = {
    CrossTaskFusion.executeChain(this).getOrElse {
      doUnfusedColumnarBroadcastJoin()
    }
  }

  private def doUnfusedColumnarBroadcastJoin(): RDD[ColumnarBatch] = {
    val numOutputRows = gpuLongMetric(NUM_OUTPUT_ROWS)
    val numOutputBatches = gpuLongMetric(NUM_OUTPUT_BATCHES)
    val opTime = gpuLongMetric(OP_TIME_LEGACY)
    val streamTime = gpuLongMetric(STREAM_TIME)
    val joinTime = gpuLongMetric(JOIN_TIME)
    val hashTableBuilds = gpuLongMetric(HASH_TABLE_BUILDS)
    val hashTableRebuilds = gpuLongMetric(HASH_TABLE_REBUILDS)
    val hashTableReuses = gpuLongMetric(HASH_TABLE_REUSES)

    val targetSize = RapidsConf.GPU_BATCH_SIZE_BYTES.get(conf)
    val joinOptions = RapidsConf.getJoinOptions(conf, targetSize)
    val enableHashTableReuse = RapidsConf.HASH_TABLE_REUSE.get(conf)

    val broadcastRelation = broadcastExchange.executeColumnarBroadcast[Any]()

    val rdd = streamedPlan.executeColumnar()
    val buildSchema = getBroadcastPlan(buildPlan).schema
    val postProjectionAndClose = buildSidePostProjection
    // The cache needs the build and post projection keys to identify a cached build side, and uses
    // the post projection function during construction and rebuilds. We bind these without metrics,
    // since they can outlive the task that creates the cached artifact.
    val (cachedPostProjectionAndClose, cachedPostProjectionKey, cachedBoundBuildKeys) =
      if (enableHashTableReuse) {
        (
          cachedBuildSidePostProjection,
          buildSidePostProjectionKey,
          GpuBindReferences.bindGpuReferencesNoMetrics(buildKeys, buildPlan.output))
      } else {
        (None, Seq.empty[Seq[Expression]], Seq.empty[GpuExpression])
      }
    val localIsNullAwareAntiJoin = isNullAwareAntiJoin
    val localJoinId = id
    rdd.mapPartitions { it =>
      val (broadcastBuiltBatch, streamIter) =
        GpuBroadcastHelper.getBroadcastBuiltBatchAndStreamIter(
          broadcastRelation,
          buildSchema,
          new CollectTimeIterator(NvtxRegistry.BROADCAST_JOIN_STREAM, it, streamTime))
      val hashBackendProvider = closeOnExcept(broadcastBuiltBatch) { _ =>
        // Check that the broadcast batch is not an empty relation before we pass it to the join.
        val broadcastBatch = broadcastRelation.value match {
          case batch: SerializeConcatHostBuffersDeserializeBatch => Some(batch)
          case _ => None
        }
        if (enableHashTableReuse) {
          broadcastBatch.map { batch =>
            val taskContext = TaskContext.get()
            val demandId = HashBuildDemandId(localJoinId, taskContext.stageId(),
              taskContext.stageAttemptNumber())
            val filterOutNulls = GpuHashJoin.buildSideNeedsNullFilter(
              joinType, compareNullsEqual, buildSide, buildKeys)
            batch.createCachedHashBackendProvider(buildSide, demandId, cachedPostProjectionKey,
              cachedBoundBuildKeys, compareNullsEqual, filterOutNulls,
              cachedPostProjectionAndClose,
              HashBuildMetrics(hashTableBuilds, hashTableRebuilds, hashTableReuses))
          }.getOrElse(OnDemandHashBackendProvider)
        } else {
          OnDemandHashBackendProvider
        }
      }
      val builtBatch = postProjectionAndClose.map(_(broadcastBuiltBatch))
          .getOrElse(broadcastBuiltBatch)
      if (localIsNullAwareAntiJoin) {
        // This is to support the null-aware anti join for the LeftAnti join with
        // BuildRight. See the config "spark.sql.optimizeNullAwareAntiJoin".
        // Spark already executes all the check for the requirements, e.g. join type,
        // build side, keys length == 1. So no need to do it here again.
        // This will cover mainly 3 cases as below, similar as what Spark does.
        if (builtBatch.numRows() == 0) {
          // Build side is empty, return the stream iterator directly.
          withResource(builtBatch)(_ => streamIter)
        } else if (closeOnExcept(builtBatch)(GpuHashJoin.anyNullInKey(_, boundBuildKeys))) {
          // Spark will return an empty iterator if any nulls in the right table
          withResource(builtBatch)(_ => Iterator.empty)
        } else {
          // Nulls will be filtered out
          val nullFilteredStreamIter = streamIter.map { cb =>
            GpuHashJoin.filterNullsWithRetryAndClose(
              SpillableColumnarBatch(cb, SpillPriorities.ACTIVE_ON_DECK_PRIORITY),
              boundStreamKeys)
          }
          doJoin(builtBatch, nullFilteredStreamIter, joinOptions, numOutputRows,
            numOutputBatches, opTime, joinTime, hashBackendProvider)
        }
      } else {
        // builtBatch will be closed in doJoin
        doJoin(builtBatch, streamIter, joinOptions, numOutputRows, numOutputBatches, opTime,
          joinTime, hashBackendProvider)
      }
    }
  }

  override def internalDoExecuteColumnar(): RDD[ColumnarBatch] = {
    doColumnarBroadcastJoin()
  }
}
