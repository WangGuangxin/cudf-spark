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

import java.util.concurrent.{ArrayBlockingQueue, CompletableFuture, CompletionException, CountDownLatch, RejectedExecutionException, ThreadPoolExecutor, TimeUnit}
import java.util.concurrent.atomic.AtomicBoolean

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

import ai.rapids.cudf.CudaException
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.jni.{CpuRetryOOM, CpuSplitAndRetryOOM, GpuRetryOOM, GpuSplitAndRetryOOM, RmmSpark}

import org.apache.spark.TaskContext
import org.apache.spark.sql.internal.SQLConf
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/**
 * One consumer (the owning reader) and one possible worker. The reader may reclaim an
 * unstarted request immediately. Once started, the worker borrows the reader's host buffer
 * until it has handed off its result and removed its task association.
 */
private[rapids] final class ScanGpuTicket[T <: AutoCloseable](work: () => Option[T])
    extends Runnable with AutoCloseable {
  private val claimed = new AtomicBoolean()
  private val result = new CompletableFuture[Option[T]]()
  private var consumed = false

  override def run(): Unit = {
    if (claimed.compareAndSet(false, true)) {
      try {
        result.complete(work())
      } catch {
        case t: Throwable => result.completeExceptionally(t)
      }
    }
  }

  def ready: Boolean = result.isDone

  // Only the reader calls take and close. Do not interrupt CUDA work or free its input
  // on task cancellation. A pending ticket loses the claim and becomes a no-op.
  def take(): Option[T] = {
    if (consumed) {
      None
    } else {
      consumed = true
      if (claimed.compareAndSet(false, true)) {
        None
      } else {
        try {
          if (ready) result.join() else TaskRegistryTracker.withRmmPoolWait(result.join())
        } catch {
          case e: CompletionException => throw e.getCause
        }
      }
    }
  }

  override def close(): Unit = withResource(take())(_ => ())
}

/** One open group per scan key. Only the worker seals and executes a group. Each producer
 * owns its input until the worker is done borrowing it, and takes exactly its own output.
 */
private[rapids] final class ScanGroupQueue[K, I, O <: AutoCloseable](
    dispatch: Runnable => Unit,
    maxMembers: Int = 8,
    collectMicros: Long = 1000,
    windowMicros: Long => Long = identity) {
  private val pending = mutable.HashMap.empty[K, Group]
  private type Admission = (() => Option[Array[O]]) => Option[Array[O]]

  private class Group(val key: K, val limit: Long, val rowLimit: Long) {
    val inputs = ArrayBuffer.empty[I]
    val result = new CompletableFuture[Option[Array[O]]]()
    val full = new CountDownLatch(1)
    val start = System.nanoTime()
    var bytes = 0L
    var rows = 0L

    def fits(size: Long, count: Long): Boolean =
      bytes <= limit - size && rows <= rowLimit - count

    def seal(): Unit = pending.synchronized {
      if (pending.get(key).contains(this)) pending.remove(key)
      full.countDown()
    }

    def run(admit: Admission, decode: Seq[I] => Option[Array[O]]): Unit = {
      try {
        // Time already spent in the bounded pool counts against the collection window.
        val targetMicros = windowMicros(collectMicros)
        val remaining = TimeUnit.MICROSECONDS.toNanos(targetMicros) - (System.nanoTime() - start)
        if (remaining > 0) full.await(remaining, TimeUnit.NANOSECONDS)
        // Keep collecting during GPU contention. Never hold the queue lock while
        // acquiring a permit or spend GPU time waiting for more inputs.
        val outputs = admit { () =>
          seal()
          if (inputs.size > 1) decode(inputs.toSeq) else None
        }
        // Admission can also decline the group (e.g. a cancelled task).
        if (outputs.isEmpty) seal()
        outputs.foreach { tables =>
          closeOnExcept(tables) { _ => require(tables.length == inputs.size) }
        }
        result.complete(outputs)
      } catch {
        case t: Throwable =>
          seal()
          result.completeExceptionally(t)
      }
    }
  }

  // A producer can prepare its next input between enqueue and take. Even on an error
  // during preparation, drain the worker before releasing its borrowed host input.
  final class Result private[ScanGroupQueue] (
      future: CompletableFuture[Option[Array[O]]], index: Int) extends AutoCloseable {
    private var consumed = false

    def ready: Boolean = future.isDone

    private def receive(): Option[O] = future.join().map(_(index))

    def take(): Option[O] = {
      if (consumed) {
        None
      } else {
        consumed = true
        try {
          // Cancellation can interrupt the producer while the worker is still in CUDA.
          if (ready) receive() else TaskRegistryTracker.withRmmPoolWait(receive())
        } catch {
          case e: CompletionException => throw e.getCause
          case t: Throwable =>
            // Even if entering or leaving the RMM wait fails, drain the borrowed
            // input and release just this producer's output before unwinding.
            closeOnExcept(receive())(_ => throw t)
        }
      }
    }

    override def close(): Unit = withResource(take())(_ => ())
  }

  def enqueue(key: K, size: Long, rows: Long, limit: Long, rowLimit: Long, input: I,
      admit: Admission = work => work())(
      decode: Seq[I] => Option[Array[O]]): Result = {
    require(size > 0 && rows > 0 && size <= limit && rows <= rowLimit)
    val (group, index) = pending.synchronized {
      val g = pending.get(key) match {
        case Some(current) if current.limit == limit && current.rowLimit == rowLimit &&
            current.fits(size, rows) => current
        case prior =>
          prior.foreach(_.seal())
          val next = new Group(key, limit, rowLimit)
          pending.update(key, next)
          next
      }
      val position = g.inputs.size
      g.inputs += input
      g.bytes += size
      g.rows += rows
      if (g.inputs.size >= maxMembers || g.bytes == limit || g.rows == rowLimit) g.seal()
      (g, position)
    }
    if (index == 0) {
      try {
        dispatch(() => group.run(admit, decode))
      } catch {
        case _: RejectedExecutionException =>
          group.seal()
          group.result.complete(None)
        case t: Throwable =>
          group.seal()
          group.result.completeExceptionally(t)
      }
    }
    new Result(group.result, index)
  }
}

/** Bounded executor-local workers for demand groups and speculative single-input reads. */
private[rapids] object ScanGpuQueue {
  // Bound outstanding results as well as running decodes. Results remain spillable.
  private val budget = new ScanReadAhead(512L * 1024 * 1024)
  // Avoid the worker handoff and stream synchronization for sub-MiB decodes.
  private val MinDecodeBytes = 1024L * 1024

  def reserve(bytes: Long, target: Long): Option[AutoCloseable] = {
    if (bytes < MinDecodeBytes) None else budget.reserve(bytes, target)
  }

  private val Workers = 4
  private val QueueCapacity = 32
  private var workers: Option[ThreadPoolExecutor] = None

  // The foreground reader still owns the original bytes. Let it handle split retries
  // and report data errors only if Spark actually asks for this chunk (e.g. LIMIT).
  // Do not hide CUDA failures or errors installing or releasing the worker context.
  private[rapids] def tryDecode[T](decode: => Option[T]): Option[T] = {
    try {
      decode
    } catch {
      case e: CudaException => throw e
      case _: CpuRetryOOM | _: CpuSplitAndRetryOOM | _: GpuRetryOOM | _: GpuSplitAndRetryOOM =>
        None
      case NonFatal(_) => None
    }
  }

  private def pool: ThreadPoolExecutor = synchronized {
    workers.getOrElse {
      val factory = GpuDeviceManager.wrapThreadFactory(new ThreadFactoryBuilder()
        .setNameFormat("rapids-scan-gpu-%d").setDaemon(true).build())
      val created = new ThreadPoolExecutor(Workers, Workers, 30, TimeUnit.SECONDS,
        new ArrayBlockingQueue[Runnable](QueueCapacity), factory)
      created.allowCoreThreadTimeOut(true)
      workers = Some(created)
      created
    }
  }

  def dispatch(group: Runnable): Unit = pool.execute(group)

  def decodeGroup[T <: AutoCloseable](tc: TaskContext)(
      decode: () => Option[Array[T]]): Option[Array[T]] = {
    val sqlConf = SQLConf.get
    decodeGroupWithConf(tc, sqlConf)(decode)
  }

  private def decodeGroupWithConf[T <: AutoCloseable](tc: TaskContext, sqlConf: SQLConf)(
      decode: () => Option[Array[T]]): Option[Array[T]] = {
    var output = Option.empty[Array[T]]
    try {
      withTask(tc) {
        SQLConf.withExistingConf(sqlConf) {
          GpuSemaphore.withScanGroupPermit(tc) {
            if (!tc.isInterrupted() && !tc.isCompleted()) {
              output = tryDecode(decode())
            }
          }
        }
      }
      output
    } catch {
      case t: Throwable =>
        output.foreach(tables => closeOnExcept(tables)(_ => throw t))
        throw t
    }
  }

  private def withTask(tc: TaskContext)(body: => Unit): Unit = {
    TrampolineUtil.setTaskContext(tc)
    try {
      RmmSpark.poolThreadWorkingOnTask(tc.taskAttemptId())
      try body finally RmmSpark.poolThreadFinishedForTask(tc.taskAttemptId())
    } finally {
      TrampolineUtil.unsetTaskContext()
    }
  }

  def submit[T <: AutoCloseable](ready: CompletableFuture[Unit])(
      decode: => Option[T]): ScanGpuTicket[T] = {
    val tc = TaskContext.get()
    val executor = pool
    val ticket = new ScanGpuTicket[T](() => {
      if (tc.isInterrupted() || tc.isCompleted()) {
        None
      } else {
        var output = Option.empty[T]
        try {
          withTask(tc) {
            GpuSemaphore.tryWithScanPermit {
              output = tryDecode(decode)
            }
          }
        } catch {
          case t: Throwable =>
            closeOnExcept(output)(_ => throw t)
        }
        output
      }
    })
    ready.thenRun(new Runnable {
      override def run(): Unit = {
        try {
          executor.execute(ticket)
        } catch {
          // An unclaimed ticket is handled synchronously on demand.
          case _: RejectedExecutionException =>
        }
      }
    })
    ticket
  }

  def shutdown(): Unit = synchronized {
    workers.foreach { executor =>
      executor.shutdown()
      while (!executor.awaitTermination(1, TimeUnit.SECONDS)) {}
    }
    workers = None
  }
}
