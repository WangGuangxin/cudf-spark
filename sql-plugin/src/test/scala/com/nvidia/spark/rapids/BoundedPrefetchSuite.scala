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

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, DataInputStream}
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.io.async.{AcquireSuccessful, AsyncRunner, HostMemoryPool, ResourceBoundedThreadExecutor, UnifiedHostPrefetchController}
import com.nvidia.spark.rapids.jni.kudo.KudoSerializer
import org.scalatest.concurrent.{Eventually, TimeLimitedTests}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.time.{Seconds, Span}

import org.apache.spark.sql.execution.datasources.PartitionedFile
import org.apache.spark.sql.types.DataType
import org.apache.spark.sql.vectorized.ColumnarBatch

class BoundedPrefetchSuite extends AnyFunSuite with Eventually with TimeLimitedTests {
  override val timeLimit: Span = Span(10, Seconds)

  test("shuffle prefetch, bounded file reads and memory-aware yield are independent") {
    val flags = Seq(false, true)
    for (shuffle <- flags; scan <- flags; yieldGpu <- flags) {
      val conf = new RapidsConf(Map(
        RapidsConf.SHUFFLE_KUDO_READ_MODE.key -> "CPU",
        RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key -> shuffle.toString,
        RapidsConf.MULTITHREAD_READ_MEMORY_LIMIT_ENABLED.key -> scan.toString,
        RapidsConf.MULTITHREAD_READ_MEMORY_LIMIT_SIZE.key -> "1m",
        RapidsConf.MEMORY_AWARE_YIELD_ENABLED.key -> yieldGpu.toString))
      val pool = ThreadPoolConfBuilder(conf).build()
      assert(pool.isInstanceOf[MemoryBoundedPoolConf] == scan)
      assert(pool.isInstanceOf[DefaultThreadPoolConf] == !scan)
      assert(CoalesceReadOption(conf).useAsync == shuffle)
      assert(conf.memoryAwareYieldEnabled == yieldGpu)
    }
  }

  test("GPU Kudo supports async shuffle without enabling bounded scan or yield") {
    val conf = new RapidsConf(Map(
      RapidsConf.SHUFFLE_KUDO_SERIALIZER_ENABLED.key -> "true",
      RapidsConf.SHUFFLE_KUDO_READ_MODE.key -> "GPU",
      RapidsConf.SHUFFLE_ASYNC_READ_ENABLED.key -> "true"))
    assert(CoalesceReadOption(conf).useAsync)
    assert(!CoalesceReadOption(new RapidsConf(Map(
      RapidsConf.SHUFFLE_KUDO_READ_MODE.key -> "GPU"))).useAsync)
    assert(ThreadPoolConfBuilder(conf).build().isInstanceOf[DefaultThreadPoolConf])
    assert(!conf.memoryAwareYieldEnabled)
  }

  test("local shuffle coalescing budgets input and output for each executor core") {
    val mib = 1024L * 1024
    val target = 512 * mib
    val budget = 4096 * mib
    val size = GpuShuffleCoalesceUtils.localReadBatchSize(target, budget, 16)
    assert(size == 128 * mib)
    val controller = new UnifiedHostPrefetchController(budget, _ => 0)
    val leases = (1 to 16).map(id => controller.reserve(id, 2 * size, () => true, 0L).get)
    try {
      assert(controller.reservedBytes == budget)
      assert(controller.reserve(17, 2 * size, () => true, 0L).isEmpty)
    } finally {
      leases.foreach(_.close())
    }
    assert(controller.reservedBytes == 0)
    assert(GpuShuffleCoalesceUtils.localReadBatchSize(target, Long.MaxValue, 16) == target)
    assert(GpuShuffleCoalesceUtils.localReadBatchSize(target, budget, 0) == target)
    assert(GpuShuffleCoalesceUtils.localReadBatchSize(mib, 1, 16) == mib)
  }

  test("tier limits include queued batches and respect changes of GPU ownership") {
    val depth = new AtomicInteger()
    val controller = new UnifiedHostPrefetchController(100, _ => depth.get())
    def reserve(bytes: Long) = controller.reserve(1, bytes, () => false, 0L)
    assert(reserve(1).isEmpty)
    depth.set(1)
    assert(reserve(71).isEmpty)
    withResource(reserve(70).get) { first =>
      first.ready(40)
      assert(reserve(1).isEmpty)
      depth.set(2)
      withResource(reserve(60).get) { second =>
        second.ready(50)
        assert(controller.reservedBytes == 90)
        assert(reserve(1).isEmpty)
      }
      assert(reserve(61).isEmpty)
    }
    assert(controller.reservedBytes == 0)
  }

  test("a serialized lookahead remains charged after the consumer releases its batch") {
    val controller = new UnifiedHostPrefetchController(100, _ => 2)
    controller.limitTo(80)
    controller.limitTo(90)
    val first = controller.reserve(1, 80, () => false, 0L).get
    first.ready(70L)
    withResource(first.detachLookahead(30L)) { _ =>
      first.close()
      assert(controller.reservedBytes == 30L)
      assert(controller.reserve(2, 51, () => false, 0L).isEmpty)
    }
    assert(controller.reservedBytes == 0L)
  }

  test("scan and shuffle share a budget, with one demanded read for join progress") {
    val controller = new UnifiedHostPrefetchController(10, _ => 2)
    val scan = new HostMemoryPool(controller)
    val runner = AsyncRunner.newCpuTask(() => 1L, 10L)
    assert(scan.acquireResource(runner, 0L) == AcquireSuccessful(0L))
    try {
      assert(controller.reserve(2, 1, () => true, 0L).isEmpty)
      runner.call()
      assert(controller.reserve(2, 1, () => false, 0L).isEmpty)
      withResource(controller.reserve(2, 20, () => true, 0L).get) { _ =>
        assert(controller.reserve(3, 1, () => true, 0L).isEmpty)
      }
    } finally {
      scan.releaseResource(runner)
    }
    assert(controller.reservedBytes == 0L)
  }

  test("retained memory rounds up partial permits and does not charge empty tasks") {
    val permit = 32L * 1024 * 1024
    assert(GpuSemaphore.retainedPermits(0L) == 0L)
    assert(GpuSemaphore.retainedPermits(1L) == 1L)
    assert(GpuSemaphore.retainedPermits(permit) == 1L)
    assert(GpuSemaphore.retainedPermits(permit + 1) == 2L)
  }

  private class Batch(rows: Int, closed: AtomicInteger) extends CoalescedHostResult {
    override def toGpuBatch(types: Array[DataType]): ColumnarBatch =
      new ColumnarBatch(Array.empty, rows)
    override def getDataSize: Long = 10L
    override def close(): Unit = closed.incrementAndGet()
  }

  test("GPU split results retain one reservation and precede the next prefetched batch") {
    val caller = Thread.currentThread()
    for (stopEarly <- Seq(true, false)) {
      val controller = new UnifiedHostPrefetchController(100, _ => 2)
      val closed = new AtomicInteger()
      val split = new Batch(0, closed) {
        private var count = 0
        override def toGpuBatch(types: Array[DataType]): ColumnarBatch = {
          assert(Thread.currentThread() == caller)
          count += 1
          new ColumnarBatch(Array.empty, count)
        }
        override private[rapids] def hasPendingSplit: Boolean = count < 2
      }
      val input = Iterator(split, new Batch(3, closed))
      withResource(new GpuShuffleAsyncCoalesceIterator(input, Array.empty, 10,
          controller = controller)) { it =>
        withResource(it.next())(b => assert(b.numRows() == 1))
        assert(it.hasNext && it.hasNext)
        eventually { assert(controller.reservedBytes == 20) }
        assert(closed.get() == 0)
        if (!stopEarly) {
          withResource(it.next())(b => assert(b.numRows() == 2))
          withResource(it.next())(b => assert(b.numRows() == 3))
          assert(!it.hasNext)
        }
      }
      assert(closed.get() == 2)
      assert(controller.reservedBytes == 0)
    }
  }

  test("GPU Kudo prefetch keeps row-only lookahead across the Int row limit") {
    val bytes = new ByteArrayOutputStream()
    Seq(Int.MaxValue - 3, 3, 4, 5).foreach(n => KudoSerializer.writeRowCountToStream(bytes, n))
    val in = new DataInputStream(new ByteArrayInputStream(bytes.toByteArray))
    val input = new KudoSerializedBatchIterator(in, NoopMetric).map(_._2)
    val controller = new UnifiedHostPrefetchController(10, _ => 2)
    val producer = new KudoGpuPrefetchIterator(input, 10, Array.empty,
      NoopMetric, NoopMetric, NoopMetric, NoopMetric, 1)
    withResource(new GpuShuffleAsyncCoalesceIterator(producer, Array.empty, 10,
        controller = controller)) { it =>
      withResource(it.next())(b => assert(b.numCols() == 0 && b.numRows() == Int.MaxValue))
      withResource(it.next())(b => assert(b.numCols() == 0 && b.numRows() == 9))
      assert(!it.hasNext)
    }
    assert(controller.reservedBytes == 0)
  }

  test("GPU Kudo producer skips empty inputs on the reader thread") {
    val controller = new UnifiedHostPrefetchController(10, _ => 2)
    val caller = Thread.currentThread()
    val seen = new AtomicInteger()
    val input = Iterator.fill(3) {
      assert(Thread.currentThread() != caller)
      assert(controller.reservedBytes == 10)
      seen.incrementAndGet()
      new ColumnarBatch(Array.empty, 0)
    }
    val producer = new KudoGpuPrefetchIterator(input, 10, Array.empty,
      NoopMetric, NoopMetric, NoopMetric, NoopMetric, 1)
    withResource(new GpuShuffleAsyncCoalesceIterator(producer, Array.empty, 10,
        controller = controller)) { it =>
      assert(!it.hasNext && !it.hasNext)
    }
    assert(seen.get() == 3)
    assert(controller.reservedBytes == 0)
  }

  test("double buffering preserves order, applies backpressure and drains on early close") {
    val controller = new UnifiedHostPrefetchController(1000, _ => 2)
    val read = new AtomicInteger()
    val closed = new AtomicInteger()
    val caller = Thread.currentThread()
    val batches = Iterator.fill(10) {
      assert(Thread.currentThread() != caller)
      new Batch(read.incrementAndGet(), closed)
    }
    withResource(new GpuShuffleAsyncCoalesceIterator(batches, Array.empty, 10,
        controller = controller)) { it =>
      assert(it.hasNext && it.hasNext)
      eventually { assert(controller.reservedBytes == 20 && read.get() == 2) }
      withResource(it.next())(b => assert(b.numRows() == 1))
      withResource(it.next())(b => assert(b.numRows() == 2))
      eventually { assert(read.get() == 4) }
    }
    assert(closed.get() == read.get())
    assert(controller.reservedBytes == 0)
  }

  test("demand before GPU admission can read an oversized batch and reach EOF") {
    val controller = new UnifiedHostPrefetchController(1, _ => 0)
    val input = Iterator(RowCountOnlyMergeResult(7), RowCountOnlyMergeResult(8))
    withResource(new GpuShuffleAsyncCoalesceIterator(input, Array.empty, 10,
        controller = controller)) { it =>
      withResource(it.next())(b => assert(b.numRows() == 7))
      withResource(it.next())(b => assert(b.numRows() == 8))
      assert(!it.hasNext)
      intercept[NoSuchElementException](it.next())
    }
    assert(controller.reservedBytes == 0)
  }

  test("a producer failure follows earlier results and returns its reservation") {
    val controller = new UnifiedHostPrefetchController(100, _ => 2)
    val closed = new AtomicInteger()
    val expected = new IllegalStateException("simulated read failure")
    val input = Iterator(new Batch(1, closed)) ++ Iterator.fill(1)(throw expected)
    withResource(new GpuShuffleAsyncCoalesceIterator(input, Array.empty, 10,
        controller = controller)) { it =>
      withResource(it.next())(b => assert(b.numRows() == 1))
      assert(intercept[IllegalStateException](it.hasNext) eq expected)
    }
    assert(closed.get() == 1)
    assert(controller.reservedBytes == 0)
  }

  test("early close interrupts an outstanding read and closes a late result") {
    val controller = new UnifiedHostPrefetchController(100, _ => 2)
    val reading = new CountDownLatch(1)
    val closed = new AtomicInteger()
    val input = Iterator(new Batch(1, closed)) ++ Iterator.fill(1) {
      reading.countDown()
      try {
        new CountDownLatch(1).await()
      } catch {
        case _: InterruptedException =>
      }
      new Batch(2, closed)
    }
    withResource(new GpuShuffleAsyncCoalesceIterator(input, Array.empty, 10,
        controller = controller)) { it =>
      assert(it.hasNext)
      assert(reading.await(5, TimeUnit.SECONDS))
    }
    assert(closed.get() == 2)
    assert(controller.reservedBytes == 0)
  }

  private class TestBuffer(size: Long) extends SpillableHostBuffer(null, size) {
    @volatile var resident = size
    val closes = new AtomicInteger()
    override private[rapids] def markPrefetched(): Unit = ()
    override private[rapids] def residentBytes: Long = resident
    override private[rapids] def spillForPrefetch(): Long = {
      val freed = resident
      resident = 0L
      freed
    }
    override def close(): Unit = closes.incrementAndGet()
  }

  private def fileRunner(buffer: TestBuffer, read: () => Unit): FileReadRunner = {
    new FileReadRunner(null, 5L) {
      override def sparkTaskContext: Option[org.apache.spark.TaskContext] = None
      override def callImpl(): HostMemoryBuffersWithMetaDataBase = {
        read()
        new HostMemoryBuffersWithMetaDataBase {
          override def partitionedFile: PartitionedFile = null
          override def memBuffersAndSizes: Array[SingleHMBAndMeta] =
            Array(SingleHMBAndMeta(Array(buffer), buffer.length, 1L, Seq.empty))
          override def bytesRead: Long = buffer.length
        }
      }
    }
  }

  test("a requested file bypasses idle readers and spills excess before publication") {
    val controller = new UnifiedHostPrefetchController(10, _ => 0)
    val pool = ResourceBoundedThreadExecutor[HostMemoryBuffersWithMetaDataBase](
      "test-file-reader", new HostMemoryPool(controller), 1, 30000L)
    val cold = new TestBuffer(10L)
    val requested = new TestBuffer(20L)
    try {
      val first = pool.submit(fileRunner(cold, () => ()))
      val second = pool.submit(fileRunner(requested, () => ()))
      pool.requestRead(second)
      withResource(second.get(5, TimeUnit.SECONDS)) { result =>
        withResource(result.data) { _ =>
          assert(!first.isDone)
          assert(requested.resident == 0L)
          assert(controller.reservedBytes == 0L)
        }
      }
      pool.requestRead(first)
      withResource(first.get(5, TimeUnit.SECONDS)) { result =>
        withResource(result.data) { _ =>
          assert(controller.reservedBytes == 10L)
        }
      }
      assert(controller.reservedBytes == 0L)
    } finally {
      pool.shutdownNow()
      pool.awaitTermination(5, TimeUnit.SECONDS)
    }
  }

  test("a cancelled scan closes a result produced after cancellation") {
    val controller = new UnifiedHostPrefetchController(10, _ => 2)
    val pool = ResourceBoundedThreadExecutor[HostMemoryBuffersWithMetaDataBase](
      "test-file-reader", new HostMemoryPool(controller), 1, 30000L)
    val reading = new CountDownLatch(1)
    val resume = new CountDownLatch(1)
    val buffer = new TestBuffer(5L)
    try {
      val result = pool.submit(fileRunner(buffer, () => {
        reading.countDown()
        resume.await()
      }))
      assert(reading.await(5, TimeUnit.SECONDS))
      assert(result.cancel(false))
      resume.countDown()
      eventually {
        assert(buffer.closes.get() == 1)
        assert(controller.reservedBytes == 0L)
      }
    } finally {
      resume.countDown()
      pool.shutdownNow()
      pool.awaitTermination(5, TimeUnit.SECONDS)
    }
  }
}
