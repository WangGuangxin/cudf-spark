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

import java.util.concurrent.{ConcurrentHashMap, TimeUnit}

import com.nvidia.spark.rapids.FileReadRunner

import org.apache.spark.sql.rapids.execution.TrampolineUtil.bytesToString

/** Adapter for scan runners. The controller is shared even across stage-local thread pools. */
class HostMemoryPool private[rapids] (controller: UnifiedHostPrefetchController)
    extends ResourcePool {
  def this(maxHostMemoryBytes: Long) = this(new UnifiedHostPrefetchController(maxHostMemoryBytes))

  def maxHostMemoryBytes: Long = controller.capacity
  private val reservations = new ConcurrentHashMap[AsyncRunner[_], controller.Reservation]()

  private[async] def wakeReaders(): Unit = controller.wakeReaders()

  override def acquireResource[T](runner: AsyncRunner[T], timeoutMs: Long): AcquireStatus =
    acquireRunner(runner, timeoutMs, () => true)

  private[async] def acquireRunner[T](runner: AsyncRunner[T], timeoutMs: Long,
      demand: () => Boolean): AcquireStatus = {
    val bytes = runner.resource match {
      case r: HostResource => r.hostMemoryBytes
      case r => throw new InvalidResourceRequest(
        s"Task ${runner.getClass.getName} does not require HostResource, but got $r")
    }
    if (bytes == 0L) {
      AcquireSuccessful(0L)
    } else {
      val id = runner.sparkTaskContext.map(_.taskAttemptId()).getOrElse(-1L)
      try {
        controller.reserve(id, bytes, demand, TimeUnit.MILLISECONDS.toNanos(timeoutMs)) match {
          case Some(reservation) =>
            try {
              runner.onAcquire()
              reservations.put(runner, reservation)
              runner match {
                case file: FileReadRunner =>
                  file.onReady = data => reservation.readyBuffers(data.prefetchBuffers)
                case _ => runner.addPostHook(() => reservation.ready())
              }
              AcquireSuccessful(reservation.waitNs)
            } catch {
              case t: Throwable =>
                reservations.remove(runner)
                reservation.close()
                throw t
            }
          case None => AcquireFailed
        }
      } catch {
        case t: Throwable => AcquireExcepted(t)
      }
    }
  }

  override def releaseResource[T](runner: AsyncRunner[T]): Unit = {
    Option(reservations.remove(runner)).foreach(_.close())
    runner.onRelease()
  }

  override def toString: String =
    s"HostMemoryPool(maxHostMemoryBytes=${bytesToString(maxHostMemoryBytes)})"
}
