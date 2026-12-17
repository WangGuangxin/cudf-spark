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

import java.util.concurrent.{CompletableFuture, CountDownLatch, TimeoutException, TimeUnit}
import java.util.concurrent.atomic.AtomicLong

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

import ai.rapids.cudf.{ColumnVector, CudaException, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._

import org.apache.spark.TaskContext
import org.apache.spark.internal.Logging
import org.apache.spark.sql.internal.SQLConf

/**
 * Rendezvous on an executor, one group per stage attempt and operator. Device inputs are
 * submitted after GPU admission. A separate host-only queue stays open while its members
 * wait for admission. The first admitted worker can pull the group, even if it arrived last.
 *
 * Each caller retains its original input for the normal single-task path. The group owns
 * independent references and a late result is released by the leader if its caller left.
 */
private[rapids] final class CrossTaskBatcher[K, I <: AutoCloseable, O <: AutoCloseable](
    name: String,
    maxMembers: Int = 8,
    collectMicros: Long = 1000,
    responseMillis: Long = 100,
    pullOnAdmission: Boolean = false,
    beforeSeal: () => Unit = () => ()) extends Logging {
  private class Request(val input: I) {
    val result = new CompletableFuture[Option[O]]()

    def abandon(): Unit = {
      if (!result.complete(None)) {
        result.join().foreach(value => withResource(value)(_ => ()))
      }
    }

    def await(sample: Option[CrossTaskBatcher.Sample]): Option[O] = {
      try {
        result.get(responseMillis, TimeUnit.MILLISECONDS)
      } catch {
        case _: TimeoutException =>
          if (result.complete(None)) sample.foreach(_.timeout = true)
          result.join()
        case e: InterruptedException =>
          abandon()
          throw e
      }
    }
  }

  private class Group(val created: Long) {
    val requests = ArrayBuffer.empty[Request]
    val full = new CountDownLatch(1)
    var bytes = 0L
    var rows = 0L
    var claimed = false

    def fits(addBytes: Long, addRows: Long, limit: Long, rowLimit: Long): Boolean =
      bytes <= limit - addBytes && rows <= rowLimit - addRows
  }

  private val pending = mutable.HashMap.empty[K, Group]
  private val combined = new AtomicLong()
  private val fallbacks = new AtomicLong()

  // Avoid taking a GPU permit or retaining a buffer just to wait for an incompatible peer.
  // Large inputs can still join a compatible smaller input that is already waiting.
  def canBatch(key: K, bytes: Long, rows: Long, limit: Long, rowLimit: Long): Boolean = {
    (bytes <= limit / 2 && rows <= rowLimit / 2) || pending.synchronized {
      pending.get(key).exists(_.fits(bytes, rows, limit, rowLimit))
    }
  }

  def submit(key: K, bytes: Long, rows: Long, limit: Long, rowLimit: Long = Int.MaxValue)(
      retain: => I)(
      run: Seq[I] => Array[O]): Option[O] = {
    submitWithWork(key, bytes, rows, limit, rowLimit, None, None, sealPair = false)(retain)(run)
  }

  // With independent work, publish first. Every caller executes its own work and the
  // first to finish seals the group. No caller waits just to collect more members.
  def submitWithWork(key: K, bytes: Long, rows: Long, limit: Long, rowLimit: Long,
      local: Option[() => Unit], sample: Option[CrossTaskBatcher.Sample], sealPair: Boolean)(
      retain: => I)(run: Seq[I] => Array[O]): Option[O] = {
    if (bytes <= 0 || bytes >= limit || rows <= 0 || rows >= rowLimit ||
        (collectMicros > 0 && !canBatch(key, bytes, rows, limit, rowLimit))) {
      sample.foreach(_.rejected = true)
      None
    } else {
      val request = new Request(retain)
      val (group, leader) = pending.synchronized {
        val now = if (sample.isDefined) System.nanoTime() else 0L
        val g = pending.get(key) match {
          case Some(current) if current.fits(bytes, rows, limit, rowLimit) => current
          case previous =>
            previous.foreach(_.full.countDown())
            val created = new Group(now)
            pending.update(key, created)
            created
        }
        if (g.requests.nonEmpty) sample.foreach(_.joinNs = now - g.created)
        g.bytes += bytes
        g.rows += rows
        g.requests += request
        // The group checked above may have been claimed while the input was retained.
        val joinOnly = collectMicros > 0 && (bytes > limit / 2 || rows > rowLimit / 2)
        if (joinOnly || g.requests.size >= maxMembers || g.bytes == limit || g.rows == rowLimit) {
          pending.remove(key)
          g.full.countDown()
        }
        // A pair can run immediately. Racing arrivals can still join before the claim.
        if (sealPair && g.requests.size == 2) g.full.countDown()
        (g, g.requests.size == 1)
      }
      if (leader || pullOnAdmission || local.isDefined) {
        claim(key, group, request, run, local, sample)
      } else {
        awaitResult(request, sample)
      }
    }
  }

  private def awaitResult(request: Request,
      sample: Option[CrossTaskBatcher.Sample]): Option[O] = sample match {
    case Some(s) => s.waitFor(request.await(sample))
    case None => request.await(sample)
  }

  private def claim(key: K, group: Group, request: Request, run: Seq[I] => Array[O],
      local: Option[() => Unit], sample: Option[CrossTaskBatcher.Sample]): Option[O] = {
    var admissionFailure: Throwable = null
    try {
      // No queue monitor is held here. New arrivals can join during GPU contention.
      beforeSeal()
      local match {
        case Some(work) => work()
        case None if collectMicros > 0 =>
          def collect(): Unit = {
            group.full.await(collectMicros, TimeUnit.MICROSECONDS)
          }
          sample match {
            case Some(s) => s.waitFor(collect())
            case None => collect()
          }
        case _ =>
      }
    } catch {
      case t: Throwable => admissionFailure = t
    }
    val worker = pending.synchronized {
      if (group.claimed) {
        false
      } else {
        group.claimed = true
        if (pending.get(key).contains(group)) pending.remove(key)
        true
      }
    }
    if (worker) {
      if (group.requests.size == 1) sample.foreach(_.singleton = true)
      execute(group, request, admissionFailure, run)
    } else if (admissionFailure != null) {
      request.abandon()
      throw admissionFailure
    } else {
      awaitResult(request, sample)
    }
  }

  private def execute(group: Group, worker: Request, admissionFailure: Throwable,
      run: Seq[I] => Array[O]): Option[O] = {
    val requests = group.requests
    try {
      withResource(requests.map(_.input).toSeq) { _ =>
        if (admissionFailure != null) throw admissionFailure
        val live = requests.filterNot(_.result.isDone)
        if (live.size > 1) {
          val outputs = try {
            Some(run(live.map(_.input).toSeq))
          } catch {
            // A bad file, ANSI failure or a split request must be isolated to its owner.
            // A CUDA error cannot safely be retried in the same context.
            case e: CudaException => throw e
            case e: Exception if scala.util.control.NonFatal(e) =>
              if (fallbacks.incrementAndGet() == 1) {
                logWarning(s"Retrying grouped $name inputs individually", e)
              }
              None
          }
          outputs.foreach { results =>
            withResource(results) { _ =>
              require(results.length == live.size)
              live.indices.foreach { i =>
                if (live(i).result.complete(Some(results(i)))) {
                  results(i) = null.asInstanceOf[O]
                }
              }
            }
            val count = combined.incrementAndGet()
            if ((count & (count - 1)) == 0) {
              logInfo(s"Cross-task $name completed $count groups, last size ${live.size}")
            }
          }
        }
      }
    } catch {
      case t: Throwable =>
        worker.abandon()
        throw t
    } finally {
      requests.foreach(_.result.complete(None))
    }
    worker.result.join()
  }
}

object CrossTaskBatcher {
  // Owned by one submitting task. Never update another task's SQL accumulators.
  private[rapids] final class Sample {
    var rejected = false
    var timeout = false
    var singleton = false
    var joinNs = 0L
    var waitNs = 0L

    def waitFor[T](work: => T): T = {
      val start = System.nanoTime()
      try work finally waitNs += System.nanoTime() - start
    }
  }

  def enabled(conf: SQLConf): Boolean = {
    RapidsConf.CROSS_TASK_BATCHING.get(conf) &&
      RapidsConf.MAX_CONCURRENT_GPU_TASKS.get(conf) != 1 &&
      (RapidsConf.DYNAMIC_CONCURRENT_GPU_TASKS.get(conf) ||
        !RapidsConf.CONCURRENT_GPU_TASKS.get(conf).contains(1))
  }

  def stage: (Int, Int) = {
    val task = TaskContext.get()
    (task.stageId(), task.stageAttemptNumber())
  }

  /** Return independently owned tables so no task retains the entire group's allocation. */
  def split(table: Table, boundaries: Array[Int]): Array[Table] = {
    if (boundaries.isEmpty) {
      Array(new Table(Array.tabulate(table.getNumberOfColumns)(table.getColumn): _*))
    } else {
      withResource(table.contiguousSplit(boundaries: _*)) { parts =>
        parts.safeMap { part =>
          val t = part.getTable
          new Table(Array.tabulate(t.getNumberOfColumns)(t.getColumn): _*)
        }
      }
    }
  }

  /** Scatter unordered rows back to each task in [0, numTasks) and split into owned tables. */
  def partitionByTaskId(table: Table, taskIds: ColumnVector, numTasks: Int): Array[Table] = {
    if (numTasks <= 1) {
      Array(new Table(Array.tabulate(table.getNumberOfColumns)(table.getColumn): _*))
    } else if (table.getRowCount == 0) {
      val cols = Array.tabulate(table.getNumberOfColumns)(table.getColumn)
      (0 until numTasks).toArray.safeMap(_ => new Table(cols: _*))
    } else {
      withResource(table.partition(taskIds, numTasks)) { parted =>
        val boundaries = parted.getPartitions.slice(1, numTasks)
        split(parted.getTable, boundaries)
      }
    }
  }
}
