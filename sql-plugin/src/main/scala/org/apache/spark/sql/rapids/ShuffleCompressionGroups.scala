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

package org.apache.spark.sql.rapids

import java.util.concurrent.FutureTask
import java.util.concurrent.atomic.AtomicBoolean

import scala.collection.mutable.ArrayBuffer

import com.nvidia.spark.rapids.Arm.withResource

import org.apache.spark.internal.Logging

private object ShuffleCompressionGroups extends Logging {
  private val reported = new AtomicBoolean()
  def report(size: Int): Unit = {
    if (size > 1 && !reported.get() && reported.compareAndSet(false, true)) {
      logInfo(s"Grouped shuffle compression dispatched $size records on one worker")
    }
  }
}

/**
 * One producer per map. Dispatch the first record immediately, even when it is the only
 * record or the producer is about to block on the byte limiter. Additional small records
 * share that dispatch only while it is queued. Once the worker takes its snapshot, the
 * producer can dispatch another group in parallel. Each record keeps its own future, codec,
 * partition boundary, cancellation handler and byte quota.
 */
private[rapids] final class ShuffleCompressionGroups(
    dispatch: FutureTask[Unit] => Unit) {
  private val maxRecords = 64
  private val maxBytes = 1024 * 1024L

  private class Group {
    private val container = new ShuffleWriteContainer
    private var bytes = 0L
    private val records = ArrayBuffer.empty[FutureTask[_]]
    private var sealedGroup = false

    def offer[T](size: Long, create: ShuffleWriteContainer => FutureTask[T]): FutureTask[T] =
        synchronized {
      if (sealedGroup || records.size >= maxRecords ||
          (records.nonEmpty && size > maxBytes - bytes)) {
        null
      } else {
        val task = create(container)
        records += task
        bytes += size
        task
      }
    }

    private def seal(): Unit = synchronized {
      sealedGroup = true
    }

    val work = new FutureTask[Unit](() => {
      seal()
      ShuffleCompressionGroups.report(records.length)
      withResource(container) { output =>
        if (records.size > 1) output.enable(bytes)
        records.foreach(_.run())
      }
    }) {
      override def done(): Unit = {
        seal()
        // Pool shutdown, rejection or a failed completion callback must not strand a merger.
        records.foreach { record =>
          if (!record.isDone) record.cancel(false)
        }
      }
    }
  }

  private var current: Group = _

  def submit[T](task: FutureTask[T], size: Long): FutureTask[T] = submit(size)(_ => task)

  def submit[T](size: Long)(create: ShuffleWriteContainer => FutureTask[T]): FutureTask[T] = {
    var task = if (current == null) null else current.offer(size, create)
    if (task == null) {
      current = new Group
      task = current.offer(size, create)
      try {
        dispatch(current.work)
      } catch {
        case t: Throwable =>
          current.work.cancel(false)
          throw t
      }
    }
    task
  }
}
