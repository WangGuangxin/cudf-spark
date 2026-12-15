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

import java.util.concurrent.{CountDownLatch, FutureTask, TimeUnit}
import java.util.concurrent.atomic.AtomicLong

import scala.collection.JavaConverters._

import org.scalatest.concurrent.Eventually._
import org.scalatest.funsuite.AnyFunSuite

class PrioritySemaphoreSuite extends AnyFunSuite {
  type TestPrioritySemaphore = PrioritySemaphore[Long]

  test("tryAcquire should return true if permits are available") {
    val semaphore = new TestPrioritySemaphore(10, 0)

    assert(semaphore.tryAcquire(5, 0, () => false, 0))
    assert(semaphore.tryAcquire(3, 0, () => false, 0))
    assert(semaphore.tryAcquire(2, 0, () => false, 0))
    assert(!semaphore.tryAcquire(1, 0, () => false, 0))
  }

  test("acquire and release should work correctly") {
    val semaphore = new TestPrioritySemaphore(1, 0)

    assert(semaphore.tryAcquire(1, 0, () => false, 0))

    val interrupted = new CountDownLatch(1)
    val waiter = new FutureTask[Long](() => {
      intercept[InterruptedException] {
        semaphore.acquire(() => 1, () => false, 1, 1)
      }
      interrupted.countDown()
      semaphore.acquire(() => 1, () => false, 1, 1)
    })
    val t = new Thread(waiter)
    t.start()
    try {
      eventually { assert(semaphore.onDeck(1, 1)) }
      t.interrupt()
      // Condition.await may legally accept a concurrent signal instead of
      // throwing. Keep the permit until the first wait has been interrupted.
      assert(interrupted.await(5, TimeUnit.SECONDS))
      semaphore.release(1)
      assert(waiter.get(5, TimeUnit.SECONDS) == 1L)
    } finally {
      waiter.cancel(true)
      t.join(1000)
    }
  }

  test("multiple threads should handle permits and priority correctly") {
    val semaphore = new TestPrioritySemaphore(0, 0)
    val results = new java.util.ArrayList[Int]()

    def taskWithPriority(priority: Int) = new Runnable {
      override def run(): Unit = {
        semaphore.acquire(() => 1,  () => false, priority, 0)
        results.add(priority)
        semaphore.release(1)
      }
    }

    val threads = List(
      new Thread(taskWithPriority(2)),
      new Thread(taskWithPriority(1)),
      new Thread(taskWithPriority(3))
    )
    threads.foreach(_.start)

    Thread.sleep(100)
    semaphore.release(1)

    threads.foreach(_.join(1000))
    assert(results.asScala.toList == List(3, 2, 1))
  }

  test("low priority thread cannot surpass high priority thread") {
    val semaphore = new TestPrioritySemaphore(10, 0)
    semaphore.acquire(() => 5,  () => false, 0, 0)
    val t = new Thread(() => {
      semaphore.acquire(() => 10,  () => false, 2, 0)
      semaphore.release(10)
    })
    t.start()
    Thread.sleep(100)

    // Here, there should be 5 available permits, but a thread with higher priority (2)
    // is waiting to acquire, therefore we should get rejected here
    assert(!semaphore.tryAcquire(5, 0, () => false, 0))
    semaphore.release(5)
    t.join(1000)
    // After the high priority thread finishes, we can acquire with lower priority
    assert(semaphore.tryAcquire(5, 0, () => false, 0))
  }

  // this case is described at https://github.com/NVIDIA/spark-rapids/pull/11574/files#r1795652488
  test("thread with larger task id should not surpass smaller task id in the waiting queue") {
    val semaphore = new TestPrioritySemaphore(10, 0)
    semaphore.acquire(() => 8,  () => false, 0, 0)
    val t = new Thread(() => {
      semaphore.acquire(() => 5,  () => false, 0, 0)
      semaphore.release(5)
    })
    t.start()
    Thread.sleep(100)

    // Here, there should be 2 available permits, and a thread with same task id (0)
    // is waiting to acquire 5 permits, in this case we should succeed here
    assert(semaphore.tryAcquire(2, 0,  () => false, 0))
    semaphore.release(2)

    // Here, there should be 2 available permits, but a thread with smaller task id (0)
    // is waiting to acquire, therefore we should get rejected here
    assert(!semaphore.tryAcquire(2, 0,  () => false, 1))

    semaphore.release(8)
    t.join(1000)
    // After the high priority thread finishes, we can acquire with lower priority
    assert(semaphore.tryAcquire(2, 0,  () => false, 1))
  }

  test("maxConcurrentGpuTasks limit should be enforced") {
    // Test with a limit of 2 concurrent GPU tasks
    val semaphore = new TestPrioritySemaphore(100, 2)
    
    // First two tasks should succeed
    assert(semaphore.tryAcquire(10, 0, () => false, 0))
    assert(semaphore.tryAcquire(10, 0, () => false, 1))
    
    // Third task should fail due to concurrent GPU task limit, even though permits available
    assert(!semaphore.tryAcquire(10, 0, () => false, 2))
    
    // Release one task, now third task should succeed
    semaphore.release(10)
    assert(semaphore.tryAcquire(10, 0, () => false, 2))
    
    // Clean up
    semaphore.release(10)
    semaphore.release(10)
  }

  test("maxConcurrentGpuTasks limit disabled with 0") {
    // Test with no limit (0)
    val semaphore = new TestPrioritySemaphore(100, 0)
    
    // Should be able to acquire many tasks as long as permits are available
    assert(semaphore.tryAcquire(10, 0, () => false, 0))
    assert(semaphore.tryAcquire(10, 0, () => false, 1))
    assert(semaphore.tryAcquire(10, 0, () => false, 2))
    assert(semaphore.tryAcquire(10, 0, () => false, 3))
    assert(semaphore.tryAcquire(10, 0, () => false, 4))
    
    // Should fail when permits run out, not due to GPU task limit
    assert(!semaphore.tryAcquire(60, 0, () => false, 5))
    
    // Clean up
    semaphore.release(10)
    semaphore.release(10)
    semaphore.release(10)
    semaphore.release(10)
    semaphore.release(10)
  }

  test("park returns compute and charges retained permits once on resume") {
    val semaphore = new TestPrioritySemaphore(10, 2)
    assert(semaphore.tryAcquire(8, 0, () => false, 1))
    semaphore.park(1, 8, () => 3)
    assert(!semaphore.tryAcquire(8, 0, () => false, 2))
    assert(semaphore.tryAcquire(7, 0, () => false, 2))
    assert(!semaphore.tryAcquire(4, 0, () => true, 1))
    assert(semaphore.tryAcquirePermits(2, 0, () => true, 1).contains(3))
    semaphore.release(3)
    semaphore.release(7)
    assert(semaphore.tryAcquire(10, 0, () => false, 3))
    semaphore.release(10)
  }

  test("device spill unblocks a waiter without returning a second compute slot") {
    val semaphore = new TestPrioritySemaphore(10, 1)
    val retained = new AtomicLong(4)
    assert(semaphore.tryAcquire(10, 0, () => false, 1))
    semaphore.park(1, 10, () => retained.get())
    val waiter = new FutureTask[Long](() => semaphore.acquire(() => 8, () => false, 1, 2))
    val thread = new Thread(waiter)
    thread.start()
    try {
      eventually { assert(semaphore.onDeck(2, 1)) }
      retained.set(2)
      semaphore.deviceSpilled()
      assert(waiter.get(5, TimeUnit.SECONDS) == 8)
      semaphore.releaseParked(1)
      semaphore.releaseParked(1)
      assert(!semaphore.tryAcquire(1, 0, () => false, 3))
      semaphore.release(8)
      assert(semaphore.tryAcquire(10, 0, () => false, 3))
      semaphore.release(10)
    } finally {
      thread.interrupt()
      thread.join(5000L)
    }
  }

  test("one parked task can resume ahead of a blocked new task when estimates grow") {
    val semaphore = new TestPrioritySemaphore(10, 2)
    assert(semaphore.tryAcquire(5, 0, () => false, 1))
    assert(semaphore.tryAcquire(5, 0, () => false, 2))
    semaphore.park(1, 5, () => 4)
    semaphore.park(2, 5, () => 4)
    val waiter = new FutureTask[Long](() => semaphore.acquire(() => 10, () => false, 100, 3))
    val thread = new Thread(waiter)
    thread.start()
    try {
      eventually { assert(semaphore.onDeck(3, 1)) }
      assert(semaphore.tryAcquire(9, 0, () => true, 1))
      assert(!semaphore.tryAcquire(9, 0, () => true, 2))
      semaphore.release(9)
      semaphore.releaseParked(2)
      assert(waiter.get(5, TimeUnit.SECONDS) == 10)
      semaphore.release(10)
    } finally {
      thread.interrupt()
      thread.join(5000L)
    }
  }

  test("on-deck selection follows priority then task ID, including after interruption") {
    val semaphore = new TestPrioritySemaphore(1, 1)
    assert(semaphore.tryAcquire(1, 0, () => false, 4))
    val threads = Seq(3L, 2L, 1L).map { id =>
      val priority = if (id == 3L) 1L else 0L
      val waiter = new FutureTask[Long](() =>
        semaphore.acquire(() => 1, () => false, priority, id))
      new Thread(waiter)
    }
    threads.foreach(_.start())
    try {
      eventually { assert((1L to 3L).forall(semaphore.onDeck(_, 3))) }
      assert(semaphore.onDeck(3, 1))
      assert(semaphore.onDeck(1, 2))
      assert(!semaphore.onDeck(2, 2))
      threads.head.interrupt()
      eventually { assert(semaphore.onDeck(2, 2)) }
    } finally {
      threads.foreach(_.interrupt())
      threads.foreach(_.join(5000L))
      semaphore.release(1)
    }
  }
}
