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

package com.nvidia.spark.rapids.io.async

import java.util.concurrent.TimeUnit

import scala.collection.mutable

import com.nvidia.spark.rapids.{GpuSemaphore, SpillableHostBuffer}

/**
 * Executor-wide admission for serialized shuffle batches and file splits. A reservation
 * covers the producer AND its queued result. Only an actual consumer wait may bypass
 * speculative limits, otherwise an empty queue could never reach GPU admission.
 */
private[rapids] class UnifiedHostPrefetchController(
    initialCapacity: Long,
    depth: Long => Int = GpuSemaphore.prefetchDepth) {
  require(initialCapacity > 0)
  @volatile private var limit = initialCapacity
  def capacity: Long = limit

  // The executor computes its scan limit after pinned memory initialization.
  // All stage pools and shuffle producers must observe the tighter limit.
  def limitTo(bytes: Long): Unit = synchronized {
    require(bytes > 0)
    limit = math.min(limit, bytes)
  }

  private def onDeckLimit = capacity / 10 * 7 + capacity % 10 * 7 / 10
  private val held = mutable.HashMap.empty[Long, Int]
  private var used = 0L
  private var running = 0
  private val pending = mutable.LinkedHashSet.empty[Request]
  private val recheckNs = TimeUnit.MILLISECONDS.toNanos(10)

  private class Request(val id: Long, val bytes: Long, val demand: () => Boolean) {
    // Re-evaluate after each wakeup. Neither GPU queue position nor the presence
    // of a blocked consumer is fixed when a producer is submitted.
    def priority: Int = {
      val fits = bytes <= capacity - used
      val activeDepth = depth(id)
      if (demand()) {
        // Only one producer may make progress beyond the budget at a time. In
        // particular, completed results on the other side of a join can hold it all.
        if (!fits && running != 0) 0 else if (activeDepth == 2) 4 else 2
      } else {
        val count = held.getOrElse(id, 0)
        activeDepth match {
          case 2 if count < 2 && fits => 3
          case 1 if count == 0 && bytes <= onDeckLimit - used => 1
          case _ => 0
        }
      }
    }
  }

  final class Reservation private[UnifiedHostPrefetchController](
      id: Long, estimate: Long, val waitNs: Long)
      extends AutoCloseable {
    private var bytes = estimate
    private var producing = true
    private var released = false

    // A producer only knows the exact allocation sizes after coalescing or
    // column pruning. Spill its own excess before publishing, outside the
    // admission lock. Never evict another task's active working set here.
    def readyBuffers(buffers: Seq[SpillableHostBuffer]): Unit = {
      buffers.foreach(_.markPrefetched())
      val actual = buffers.map(_.residentBytes).sum
      val excess = UnifiedHostPrefetchController.this.synchronized {
        // Book the observed size atomically so concurrent producers cannot
        // both claim the same unused headroom.
        used += actual - bytes
        bytes = actual
        used - capacity
      }
      if (excess > 0) {
        var remaining = excess
        val iter = buffers.iterator
        while (remaining > 0 && iter.hasNext) {
          remaining -= iter.next().spillForPrefetch()
        }
        ready(buffers.map(_.residentBytes).sum)
      } else {
        ready(actual)
      }
    }

    // A serialized table that did not fit is still owned by the producer
    // after the consumer releases this batch. Transfer its charge until the
    // next read takes over, without charging an additional queue slot.
    def detachLookahead(size: Long): AutoCloseable =
      UnifiedHostPrefetchController.this.synchronized {
        require(!producing && !released && size >= 0 && size <= bytes)
        bytes -= size
        new AutoCloseable {
          override def close(): Unit = UnifiedHostPrefetchController.this.synchronized {
            used -= size
            UnifiedHostPrefetchController.this.notifyAll()
          }
        }
      }

    def ready(actual: Long = estimate): Unit = UnifiedHostPrefetchController.this.synchronized {
      require(actual >= 0)
      if (producing) {
        producing = false
        running -= 1
        used += actual - bytes
        bytes = actual
        UnifiedHostPrefetchController.this.notifyAll()
      }
    }

    override def close(): Unit = UnifiedHostPrefetchController.this.synchronized {
      if (!released) {
        released = true
        if (producing) running -= 1
        producing = false
        used -= bytes
        val count = held(id) - 1
        if (count == 0) held.remove(id) else held.update(id, count)
        UnifiedHostPrefetchController.this.notifyAll()
      }
    }
  }

  private[rapids] def reservedBytes: Long = synchronized { used }

  def wakeReaders(): Unit = synchronized { notifyAll() }

  def reserve(id: Long, bytes: Long, demand: () => Boolean,
      timeoutNs: Long = Long.MaxValue): Option[Reservation] = synchronized {
    require(bytes >= 0)
    val request = new Request(id, bytes, demand)
    val start = System.nanoTime()
    pending.add(request)
    try {
      def eligible: Boolean = {
        val rank = request.priority
        var earlier = true
        rank > 0 && !pending.iterator.exists { other =>
          if (other eq request) {
            earlier = false
            false
          } else {
            val otherRank = other.priority
            otherRank > rank || (earlier && otherRank == rank)
          }
        }
      }
      var left = timeoutNs
      var admitted = eligible
      while (!admitted && left > 0) {
        // GPU queue changes are independent of host memory releases.
        TimeUnit.NANOSECONDS.timedWait(this, math.min(left, recheckNs))
        left = timeoutNs - (System.nanoTime() - start)
        admitted = eligible
      }
      if (admitted) {
        used += bytes
        running += 1
        held.update(id, held.getOrElse(id, 0) + 1)
        Some(new Reservation(id, bytes, timeoutNs - left))
      } else {
        None
      }
    } finally {
      pending.remove(request)
      notifyAll()
    }
  }
}
