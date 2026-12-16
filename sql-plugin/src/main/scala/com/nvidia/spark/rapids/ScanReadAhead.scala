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

/** Bound speculative host buffers across readers, including those still being filled.
 * Demand reads never wait for this credit. A reader can always make progress when full.
 */
private[rapids] final class ScanReadAhead(capacity: Long) {
  private var reserved = 0L

  def reserve(bytes: Long, target: Long): Option[AutoCloseable] = synchronized {
    if (bytes <= 0 || bytes > target || bytes > capacity - reserved) {
      None
    } else {
      reserved += bytes
      Some(new AutoCloseable {
        private var released = false

        override def close(): Unit = ScanReadAhead.this.synchronized {
          if (!released) {
            reserved -= bytes
            released = true
          }
        }
      })
    }
  }
}

private[rapids] object ScanReadAhead {
  // One chunk can be consumed while two subsequent chunks are being copied.
  val Depth = 2
  // Cap extra host allocations independently of the number of executor cores.
  val budget = new ScanReadAhead(256L * 1024 * 1024)
}

/** Reader-local feedback, updated by the task thread only. A lower target stops refills,
 * never cancels in-flight copies or changes the order in which chunks are consumed.
 */
private[rapids] final class ScanReadWindow(
    capacity: Long,
    spareSlots: () => Long,
    gpuTasks: () => Int,
    initialTasks: Int) {
  import ScanReadAhead.Depth

  // Periodically try a decode again, even in a long-running partition.
  private val ProbeInterval = 4
  private var first = true
  private var misses = 0
  private var skipDecodes = 0
  private var decodeDepth = 0

  def canSubmit[T](pending: Iterable[T])(hasRequest: T => Boolean): Boolean =
    decodeDepth > 0 && pending.count(hasRequest) < decodeDepth

  def recordDecode(used: Boolean): Unit = {
    if (used) {
      misses = 0
      skipDecodes = 0
    } else {
      misses += 1
      if (misses >= Depth) skipDecodes = ProbeInterval
    }
  }

  def nextDepth(): Int = {
    val free = spareSlots()
    // At startup the GPU task map can still be empty while all the readers submit IO.
    // Use executor concurrency only for that first decision, then follow GPU demand.
    val active = gpuTasks()
    val coldBurst = first && initialTasks >= 2 * capacity
    first = false
    val busy = coldBurst || active >= capacity || free <= 1
    decodeDepth = if (coldBurst || free == 0 || skipDecodes > 0) {
      if (skipDecodes > 0) skipDecodes -= 1
      0
    } else if (busy || misses > 0) {
      1
    } else {
      Depth
    }
    // A busy GPU still needs a steady supply of host inputs. Keep one copy in
    // flight even when no speculative decode can be admitted.
    if (busy) 1 else Depth
  }
}
