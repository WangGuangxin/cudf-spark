/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

import java.util.PriorityQueue
import java.util.concurrent.locks.{Condition, ReentrantLock}

import scala.collection.JavaConverters.asScalaIteratorConverter
import scala.collection.mutable

import org.apache.spark.sql.rapids.GpuTaskMetrics

class PrioritySemaphore[T](val maxPermits: Long, val maxConcurrentGpuTasksLimit: Int)
  (implicit ordering: Ordering[T]) {
  // This lock is used to generate condition variables, which affords us the flexibility to notify
  // specific threads at a time. If we use the regular synchronized pattern, we have to either
  // notify randomly, or if we try creating condition variables not tied to a shared lock, they
  // won't work together properly, and we see things like deadlocks.
  private val lock = new ReentrantLock()
  // Running tasks own compute slots and permits. Parked tasks only reserve their
  // live device footprint, evaluated under the same lock as admission.
  private val parked = mutable.HashMap.empty[Long, () => Long]
  private var occupiedSlots: Long = 0
  private var currentConcurrentGpuTasksNum: Long = 0

  private case class ThreadInfo(priority: T,
                                condition: Condition,
                                computeNumPermits: () => Long,
                                wasOnGpuBefore: () => Boolean,
                                taskId: Long) {
    val resuming: Boolean = parked.contains(taskId)
    var signaled: Boolean = false
    var permitsUsed: Long = 0
  }

  // use task id as tie breaker when priorities are equal (both are 0 because never hold lock)
  private val priorityComp = Ordering.by[ThreadInfo, Boolean](_.resuming).reverse.
    thenComparing(Ordering.by[ThreadInfo, T](_.priority).reverse).
    thenComparing((a, b) => a.taskId.compareTo(b.taskId))

  // We expect a relatively small number of threads to be contending for this lock at any given
  // time, therefore we are not concerned with the insertion/removal time complexity.
  private val waitingQueue: PriorityQueue[ThreadInfo] =
    new PriorityQueue[ThreadInfo](priorityComp)

  def tryAcquire(numPermits: Long,
                 priority: T,
                 wasOnGpuBefore: () => Boolean,
                 taskAttemptId: Long): Boolean = {
    tryAcquirePermits(numPermits, priority, wasOnGpuBefore, taskAttemptId).isDefined
  }

  private[rapids] def tryAcquirePermits(numPermits: Long, priority: T,
      wasOnGpuBefore: () => Boolean, taskAttemptId: Long): Option[Long] = {
    lock.lock()
    try {
      if (!waitingQueue.isEmpty && priorityComp.compare(waitingQueue.peek(),
          ThreadInfo(priority, null, () => numPermits, wasOnGpuBefore, taskAttemptId)) < 0) {
        None
      } else {
        admit(taskAttemptId, numPermits)
      }
    } finally {
      lock.unlock()
    }
  }

  private[rapids] def onDeck(taskId: Long, limit: Int): Boolean = {
    lock.lock()
    try {
      // PriorityQueue.iterator is not sorted.
      waitingQueue.iterator().asScala.find(_.taskId == taskId).exists { task =>
        waitingQueue.iterator().asScala.count(priorityComp.compare(_, task) < 0) < limit
      }
    } finally {
      lock.unlock()
    }
  }

  def acquire(computePermits: () => Long, wasOnGpuBefore: () => Boolean,
              priority: T, taskAttemptId: Long): Long = {
    lock.lock()
    try {
      val numPermitsNow = computePermits()
      tryAcquirePermits(numPermitsNow, priority, wasOnGpuBefore, taskAttemptId).getOrElse {
        val condition = lock.newCondition()
        val info = ThreadInfo(priority, condition, computePermits, wasOnGpuBefore, taskAttemptId)
        try {
          waitingQueue.add(info)
          // only count tasks that had held semaphore before,
          // so they're very likely to have remaining data on GPU
          GpuTaskMetrics.get.recordOnGpuTasksWaitingNumber(
            waitingQueue.iterator().asScala.count(_.wasOnGpuBefore()))

          while (!info.signaled) {
            info.condition.await()
            if (!info.signaled) {
              // A spill only signals us. Recompute estimates here, outside the spiller.
              wakeWaiters()
            }
          }
          info.permitsUsed
        } catch {
          case e: Exception =>
            waitingQueue.remove(info)
            if (info.signaled) {
              release(info.permitsUsed)
            } else {
              wakeWaiters()
            }
            throw e
        }
      }
    } finally {
      lock.unlock()
    }
  }

  private def admit(taskId: Long, estimate: Long): Option[Long] = {
    val resuming = parked.contains(taskId)
    var permits = estimate
    var available = maxPermits - occupiedSlots
    parked.foreach { case (id, retained) =>
      if (id == taskId) {
        permits = math.max(permits, retained())
      } else {
        available -= retained()
      }
    }
    val withinTaskLimit = maxConcurrentGpuTasksLimit <= 0 ||
      currentConcurrentGpuTasksNum < maxConcurrentGpuTasksLimit
    // Several parked tasks can collectively leave too little headroom for any
    // estimate. Allow one of them to resume alone and make progress via normal retry.
    val soleResumer = resuming && currentConcurrentGpuTasksNum == 0
    if (withinTaskLimit && (permits <= available || soleResumer)) {
      parked.remove(taskId)
      occupiedSlots += permits
      currentConcurrentGpuTasksNum += 1
      GpuTaskMetrics.get.recordConcurrentGpuTasks(currentConcurrentGpuTasksNum)
      Some(permits)
    } else {
      None
    }
  }

  def release(numPermits: Long): Unit = {
    lock.lock()
    try {
      occupiedSlots -= numPermits
      currentConcurrentGpuTasksNum -= 1
      wakeWaiters()
    } finally {
      lock.unlock()
    }
  }

  private[rapids] def park(taskId: Long, used: Long, retained: () => Long): Unit = {
    lock.lock()
    try {
      require(!parked.contains(taskId))
      parked.put(taskId, retained)
      release(used)
    } finally {
      lock.unlock()
    }
  }

  private[rapids] def releaseParked(taskId: Long): Unit = {
    lock.lock()
    try {
      if (parked.remove(taskId).isDefined) {
        wakeWaiters()
      }
    } finally {
      lock.unlock()
    }
  }

  private[rapids] def deviceSpilled(): Unit = {
    lock.lock()
    try {
      if (parked.nonEmpty && !waitingQueue.isEmpty) {
        waitingQueue.peek().condition.signal()
      }
    } finally {
      lock.unlock()
    }
  }

  private def wakeWaiters(): Unit = {
    var done = false
    while (!done && !waitingQueue.isEmpty) {
      val next = waitingQueue.peek()
      admit(next.taskId, next.computeNumPermits()) match {
        case Some(used) =>
          waitingQueue.poll()
          next.signaled = true
          next.permitsUsed = used
          next.condition.signal()
        case None => done = true
      }
    }
  }
}
