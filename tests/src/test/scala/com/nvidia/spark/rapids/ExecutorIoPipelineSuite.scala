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

import java.util.concurrent.{CountDownLatch, Executors, FutureTask, ThreadPoolExecutor, TimeUnit}

import com.nvidia.spark.rapids.io.async.{ExecutorIoPipeline, IoDemand, IoDemandHistory,
  IoPressureWindow}
import org.scalatest.concurrent.Eventually.eventually
import org.scalatest.concurrent.PatienceConfiguration.Timeout
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

class ExecutorIoPipelineSuite extends AnyFunSuite {
  test("shuffle demand reduces scan concurrency without resizing shuffle pools") {
    val controller = new ExecutorIoPipeline
    def pool(size: Int): ThreadPoolExecutor =
      Executors.newFixedThreadPool(size).asInstanceOf[ThreadPoolExecutor]
    val writer = pool(8)
    val merger = pool(3)
    val reader = pool(6)
    val scan = pool(8)
    val pools = Seq(writer, merger, reader, scan)
    val shuffle = Seq(writer, merger, reader)
    val limits = shuffle.map(_.getMaximumPoolSize)
    def checkShuffleLimits(): Unit = {
      assert(shuffle.map(_.getCorePoolSize) == limits)
      assert(shuffle.map(_.getMaximumPoolSize) == limits)
    }
    val running = new CountDownLatch(limits.sum)
    val release = new CountDownLatch(1)
    try {
      controller.register("writer", writer)
      controller.register("merger", merger)
      controller.register("reader", reader)
      controller.register("scan", scan)
      assert(!controller.isRunning)
      controller.start(8)
      assert(controller.isRunning)
      eventually(Timeout(Span(5, Seconds))) {
        assert(scan.getMaximumPoolSize == 2)
      }
      checkShuffleLimits()
      assert(pools.forall(_.getPoolSize == 0))
      val burst = shuffle.flatMap(p => Seq.fill(p.getMaximumPoolSize)(p))
      val work = burst.map { executor =>
        executor.submit(new Runnable {
          override def run(): Unit = {
            running.countDown()
            release.await()
          }
        })
      }
      assert(running.await(5, TimeUnit.SECONDS))
      eventually(Timeout(Span(5, Seconds))) {
        assert(scan.getMaximumPoolSize == 1)
      }
      checkShuffleLimits()
      release.countDown()
      work.foreach(_.get(5, TimeUnit.SECONDS))
      controller.stop()
      assert(!controller.isRunning)
      assert(scan.getMaximumPoolSize == 8)
      checkShuffleLimits()
    } finally {
      release.countDown()
      pools.foreach(_.shutdownNow())
      controller.stop()
    }
  }

  test("replacing a scan pool restores its limit while shuffle configuration is untouched") {
    val controller = new ExecutorIoPipeline
    val scan = Executors.newFixedThreadPool(8).asInstanceOf[ThreadPoolExecutor]
    val next = Executors.newFixedThreadPool(6).asInstanceOf[ThreadPoolExecutor]
    val writer = Executors.newFixedThreadPool(12).asInstanceOf[ThreadPoolExecutor]
    try {
      controller.register("writer", writer)
      controller.register("scan", scan)
      controller.start(4)
      eventually(Timeout(Span(5, Seconds))) {
        assert(scan.getMaximumPoolSize == 2)
      }
      controller.register("scan", next)
      assert(scan.getCorePoolSize == 8)
      assert(scan.getMaximumPoolSize == 8)
      eventually(Timeout(Span(5, Seconds))) {
        assert(next.getMaximumPoolSize == 2)
      }
      assert(writer.getMaximumPoolSize == 12)
      controller.stop()
      assert(next.getMaximumPoolSize == 6)
      assert(writer.getCorePoolSize == 12)
    } finally {
      controller.stop()
      Seq(scan, next, writer).foreach(_.shutdownNow())
    }
  }

  test("busy pools borrow idle capacity while each queue retains a worker") {
    def allocation(cores: Int, demand: Int*): Seq[Int] = {
      val pools = demand.map(d => IoDemand(d, 8, 8, input = true)).toArray
      ExecutorIoPipeline.allocate(cores, pools).toSeq
    }

    assert(allocation(8, 9, 0, 0) == Seq(6, 1, 1))
    assert(allocation(8, 0, 0, 9) == Seq(1, 1, 6))
    assert(allocation(9, 15, 15, 15) == Seq(3, 3, 3))
    assert(allocation(1, 0, 1, 9) == Seq(1, 1, 1))
    assert(allocation(32, 20, 20, 20) == Seq(8, 8, 8))
    val pools = Array(IoDemand(9, 1, 1, input = true), IoDemand(9, 8, 8, input = false))
    assert(ExecutorIoPipeline.allocate(8, pools).toSeq == Seq(1, 7))
  }

  test("brief gaps between scan and shuffle preserve demand, old peaks expire") {
    val history = new IoDemandHistory
    assert(history.record(12) == 12)
    (1 to 4).foreach(_ => assert(history.record(1) == 12))
    assert(history.record(3) == 3)
    val idle = Array(IoDemand(0, 6, 16, input = true), IoDemand(0, 2, 16, input = false))
    assert(ExecutorIoPipeline.allocate(8, idle).toSeq == Seq(6, 2))
  }

  test("GPU backlog shifts capacity to outputs only while they can use it") {
    val window = new IoPressureWindow
    val loaded = Some(SemaphoreLoad(2, 4))
    def allocation(output: Int): Seq[Int] = {
      val pools = Array(IoDemand(16, 6, 16, input = true), IoDemand(output, 2, 16, input = false))
      val slots = ExecutorIoPipeline.allocate(8, pools)
      ExecutorIoPipeline.prioritizeOutputs(slots, pools, window.finish())
      slots.toSeq
    }

    window.sample(loaded)
    window.sample(None)
    window.sample(Some(SemaphoreLoad(4, 3)))
    assert(allocation(16) == Seq(4, 4))
    window.sample(loaded)
    window.sample(loaded)
    assert(allocation(16) == Seq(3, 5))
    assert(allocation(0) == Seq(7, 1))
    (1 to 3).foreach(_ => assert(allocation(16) == Seq(3, 5)))
    assert(allocation(16) == Seq(4, 4))
  }

  test("GPU pressure respects limits and never takes the final worker from a pool") {
    val pools = Array(IoDemand(20, 8, 20, input = true), IoDemand(9, 8, 9, input = false),
      IoDemand(10, 1, 10, input = true), IoDemand(9, 1, 9, input = false))
    val slots = Array(8, 8, 1, 1)
    assert(ExecutorIoPipeline.prioritizeOutputs(slots, pools, 1))
    assert(slots.toSeq == Seq(4, 9, 1, 4))
    assert(!ExecutorIoPipeline.prioritizeOutputs(slots, pools, 4))
    assert(!ExecutorIoPipeline.prioritizeOutputs(slots, pools, 0))
  }

  test("sampling a real GPU admission queue preserves the waiting request") {
    val semaphore = new PrioritySemaphore[Long](4, 1)
    assert(semaphore.tryAcquire(1, 0, () => false, 0))
    val waiter = new FutureTask[Long](() =>
      semaphore.acquire(() => 2L, () => false, 0, 1))
    val thread = new Thread(waiter)
    thread.start()
    try {
      eventually(Timeout(Span(5, Seconds))) {
        assert(semaphore.sampleLoad().contains(SemaphoreLoad(1, 1)))
      }
      semaphore.release(1)
      assert(waiter.get(5, TimeUnit.SECONDS) == 2L)
      assert(semaphore.sampleLoad().contains(SemaphoreLoad(1, 0)))
      semaphore.release(2)
      assert(semaphore.sampleLoad().contains(SemaphoreLoad(0, 0)))
    } finally {
      thread.interrupt()
      thread.join(5000)
    }
  }

  test("cached workers retire promptly without interrupting in-flight I/O") {
    val controller = new ExecutorIoPipeline
    val pool = Executors.newFixedThreadPool(8).asInstanceOf[ThreadPoolExecutor]
    pool.setKeepAliveTime(100, TimeUnit.SECONDS)
    pool.allowCoreThreadTimeOut(true)
    val started = new CountDownLatch(8)
    val release = new CountDownLatch(1)
    try {
      val work = (1 to 8).map { _ =>
        pool.submit(new Runnable {
          override def run(): Unit = {
            started.countDown()
            release.await()
          }
        })
      }
      assert(started.await(5, TimeUnit.SECONDS))
      controller.register("scan", pool)
      controller.start(2)
      eventually(Timeout(Span(5, Seconds))) {
        assert(pool.getMaximumPoolSize == 2)
      }
      controller.register("scan", pool)
      release.countDown()
      work.foreach(_.get(5, TimeUnit.SECONDS))
      eventually(Timeout(Span(5, Seconds))) {
        assert(pool.getPoolSize <= 2)
      }
      controller.stop()
      assert(pool.getMaximumPoolSize == 8)
      assert(pool.getCorePoolSize == 8)
    } finally {
      release.countDown()
      pool.shutdownNow()
      controller.stop()
    }
  }

  test("late registration is included and stopping restores configured parallelism") {
    val controller = new ExecutorIoPipeline
    val pool = Executors.newFixedThreadPool(8).asInstanceOf[ThreadPoolExecutor]
    try {
      controller.start(2)
      controller.register("scan", pool)
      eventually(Timeout(Span(5, Seconds))) {
        assert(pool.getCorePoolSize <= 2)
      }
      controller.stop()
      assert(pool.getCorePoolSize == 8)
    } finally {
      pool.shutdownNow()
      controller.stop()
    }
  }
}
