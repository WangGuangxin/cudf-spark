/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

import scala.collection.mutable

import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource, withResourceIfAllowed}
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.ScalableTaskCompletion.onTaskCompletion
import com.nvidia.spark.rapids.io.async.{TrafficController, UnifiedHostPrefetchController}
import com.nvidia.spark.rapids.jni.RmmSpark

import org.apache.spark.TaskContext
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

/**
 * Only the producer touches the serialized shuffle stream. The task owns GPU
 * conversion, including acquiring the semaphore for row-count-only batches.
 */
class GpuShuffleAsyncCoalesceIterator(iter: Iterator[CoalescedHostResult],
    dataTypes: Array[DataType],
    targetBatchSize: Long,
    outputBatchesMetric: GpuMetric = NoopMetric,
    outputRowsMetric: GpuMetric = NoopMetric,
    asyncReadTimeMetric: GpuMetric = NoopMetric,
    opTimeMetric: GpuMetric = NoopMetric,
    readThrottlingMetric: GpuMetric = NoopMetric,
    controller: UnifiedHostPrefetchController = TrafficController.getReadInstance
) extends Iterator[ColumnarBatch] with AutoCloseable {
  private val context = TaskContext.get()
  private val taskId = Option(context).map(_.taskAttemptId()).getOrElse(-1L)
  private val throttleTime = new AtomicLong()
  // Only touched by the producer, including during shutdown.
  private var lookaheadCharge: Option[AutoCloseable] = None
  private val capacity = 2
  private val queue = mutable.Queue.empty[Entry]
  // Kept on the task thread until the final split consumes the serialized inputs.
  private var pending: Option[Entry] = None
  private var started = false
  private var finished = false
  private var failure: Throwable = _
  @volatile private var closed = false
  @volatile private var demanded = false

  private class Entry(val result: CoalescedHostResult, lease: AutoCloseable)
      extends AutoCloseable {
    override def close(): Unit = withResource(lease)(_ => result.safeClose())
  }

  private val producer = new Thread(s"async shuffle read for task $taskId") {
    override def run(): Unit = produce()
  }
  producer.setDaemon(true)
  Option(context).foreach(tc => onTaskCompletion(tc)(close()))

  private def readNext(): Boolean = {
    val start = System.nanoTime()
    // GPU Kudo queues only serialized inputs. CPU merges also allocate a destination.
    val estimate = iter match {
      case _: KudoGpuPrefetchIterator => targetBatchSize
      case _ => math.min(targetBatchSize, Long.MaxValue / 2) * 2
    }
    val lease = controller.reserve(taskId, estimate, () => demanded).get
    throttleTime.addAndGet(System.nanoTime() - start)
    closeOnExcept(lease) { _ =>
      lookaheadCharge.foreach(_.safeClose())
      lookaheadCharge = None
      if (context != null) RmmSpark.poolThreadWorkingOnTask(taskId)
      try {
        if (closed || !iter.hasNext) {
          lease.safeClose()
          false
        } else {
          val result = NvtxRegistry.ASYNC_SHUFFLE_READ(iter.next())
          val entry = new Entry(result, lease)
          val host: Option[HostCoalesceIteratorBase[_]] = iter match {
            case h: HostCoalesceIteratorBase[_] => Some(h)
            case _ => None
          }
          val published = closeOnExcept(entry) { _ =>
            val lookahead = host.flatMap(_.lookahead)
            val buffers = lookahead.toList ++ result.prefetchBuffers
            if (buffers.nonEmpty) {
              lease.readyBuffers(buffers)
              lookaheadCharge = lookahead.map(b => lease.detachLookahead(b.residentBytes))
            } else {
              lease.ready(result.getDataSize)
            }
            synchronized {
              if (!closed) {
                queue.enqueue(entry)
                demanded = false
                notifyAll()
              }
              !closed
            }
          }
          if (!published) entry.safeClose()
          // Don't compete for a second batch's quota just to discover EOF.
          published && !host.exists(_.exhausted)
        }
      } finally {
        if (context != null) RmmSpark.poolThreadFinishedForTask(taskId)
      }
    }
  }

  private def produce(): Unit = {
    try {
      withResourceIfAllowed(iter) { _ =>
        var more = true
        while (more && !closed) {
          synchronized {
            while (!closed && queue.size == capacity) wait()
          }
          more = !closed && readNext()
        }
      }
    } catch {
      case t: Throwable => synchronized {
        if (!closed) failure = t
      }
    } finally {
      lookaheadCharge.foreach(_.safeClose())
      synchronized {
        finished = true
        notifyAll()
      }
    }
  }

  private def awaitResult(): Unit = {
    def waiting: Boolean = queue.isEmpty && !finished && !closed
    val slow = synchronized {
      if (!started && !closed) {
        started = true
        producer.start()
      }
      if (waiting) {
        demanded = true
        controller.wakeReaders()
        wait(GpuSemaphore.IO_GRACE_MS)
      }
      waiting
    }
    if (slow) {
      // Never wait for a GPU slot while holding the producer's queue monitor.
      GpuSemaphore.yieldKeepingMemory(context) {
        def await(): Unit = synchronized {
          while (waiting) {
            if (context != null && context.isInterrupted()) {
              throw new InterruptedException(s"Shuffle read cancelled for task $taskId")
            }
            wait(100L)
          }
        }
        if (context == null) await() else TaskRegistryTracker.withRmmPoolWait(await())
      }
    }
    readThrottlingMetric += throttleTime.getAndSet(0L)
  }

  override def hasNext: Boolean = pending.nonEmpty ||
    GpuMetric.ns(asyncReadTimeMetric, opTimeMetric) {
      awaitResult()
      synchronized {
        if (queue.isEmpty && failure != null) throw failure
        queue.nonEmpty
      }
    }

  override def next(): ColumnarBatch = {
    if (!hasNext) throw new NoSuchElementException("No more batches")
    val entry = pending.getOrElse {
      synchronized {
        val head = queue.dequeue()
        notifyAll()
        head
      }
    }
    pending = None
    try {
      GpuSemaphore.acquireIfNecessary(context)
      closeOnExcept(opTimeMetric.ns(entry.result.toGpuBatch(dataTypes))) { gpuCB =>
        outputBatchesMetric += 1
        outputRowsMetric += gpuCB.numRows()
        if (entry.result.hasPendingSplit) pending = Some(entry)
        gpuCB
      }
    } finally {
      if (pending.isEmpty) entry.safeClose()
    }
  }

  override def close(): Unit = {
    val cleanup = synchronized {
      if (closed) {
        None
      } else {
        closed = true
        producer.interrupt()
        notifyAll()
        val remaining = pending.toList ++ queue.dequeueAll(_ => true)
        pending = None
        Some(remaining)
      }
    }
    cleanup.foreach { remaining =>
      try {
        remaining.safeClose()
      } finally {
        if (started) {
          producer.join(TimeUnit.SECONDS.toMillis(10))
        } else {
          withResourceIfAllowed(iter)(_ => ())
        }
      }
    }
  }
}
