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

import java.util.concurrent.{Callable, CountDownLatch, ExecutionException, Executors, LinkedBlockingQueue, RejectedExecutionException, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger

import ai.rapids.cudf.{ColumnVector, Table}
import com.nvidia.spark.rapids.Arm.withResource
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.sql.catalyst.expressions.ExprId
import org.apache.spark.sql.rapids.{GpuAdd, GpuAnd, GpuGreaterThan, GpuLength, GpuLower, GpuUpper}
import org.apache.spark.sql.types.{BooleanType, DataType, DateType, DecimalType, IntegerType, LongType, StringType, StructType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class CrossTaskBatcherSuite extends AnyFunSuite {
  private class Item(val value: Int) extends AutoCloseable {
    val closed = new AtomicInteger()
    override def close(): Unit = assert(closed.incrementAndGet() == 1)
  }

  private def runGroup(decode: Seq[Int] => Option[Array[Item]]): Seq[Option[Int]] = {
    val work = new LinkedBlockingQueue[Runnable]()
    val queue = new ScanGroupQueue[String, Int, Item](work.add(_), maxMembers = 2,
      collectMicros = 5000000)
    val producers = Executors.newFixedThreadPool(2)
    try {
      val jobs = Seq(4, 7).map { n =>
        producers.submit(new Callable[Option[Int]] {
          override def call(): Option[Int] = {
            withResource(queue.enqueue("scan", 2, 5, 10, 10, n)(decode)) { ticket =>
              withResource(ticket.take())(_.map(_.value))
            }
          }
        })
      }
      work.poll(5, TimeUnit.SECONDS).run()
      val results = jobs.map(_.get(5, TimeUnit.SECONDS))
      assert(work.isEmpty)
      results
    } finally {
      producers.shutdownNow()
    }
  }

  test("a producer can submit its next input before the worker returns the first") {
    val work = new LinkedBlockingQueue[Runnable]()
    val queue = new ScanGroupQueue[String, Int, Item](work.add(_), maxMembers = 2)
    val results = Array(new Item(7), new Item(9))
    withResource(queue.enqueue("scan", 2, 1, 10, 10, 7) { inputs =>
      assert(inputs == Seq(7, 9))
      Some(results)
    }) { first =>
      assert(!first.ready)
      withResource(queue.enqueue("scan", 2, 1, 10, 10, 9)(_ => fail("second decode"))) { next =>
        assert(!next.ready)
        work.poll(5, TimeUnit.SECONDS).run()
        assert(work.isEmpty && first.ready && next.ready)
        withResource(first.take())(out => assert(out.contains(results(0))))
        assert(first.take().isEmpty)
        // The producer may stop at LIMIT before consuming the second output.
      }
    }
    assert(results.forall(_.closed.get() == 1))
  }

  test("one worker executes the group and returns the right output to each producer") {
    val worker = Thread.currentThread()
    val outputs = Array(new Item(40), new Item(70))
    val results = runGroup { group =>
      assert(Thread.currentThread() eq worker)
      Some(group.map(n => if (n == 4) outputs(0) else outputs(1)).toArray)
    }
    assert(results == Seq(Some(40), Some(70)))
    assert(outputs.forall(_.closed.get() == 1))
  }

  test("failed read-ahead drains its live group without discarding a peer's result") {
    val work = new LinkedBlockingQueue[Runnable]()
    val queue = new ScanGroupQueue[String, Int, Item](work.add(_), maxMembers = 2)
    val outputs = Array(new Item(4), new Item(7))
    val preparing = new CountDownLatch(1)
    val error = new IllegalStateException("next copy failed")
    val producer = Executors.newSingleThreadExecutor()
    try {
      val failed = producer.submit(new Callable[Unit] {
        override def call(): Unit = {
          withResource(queue.enqueue("scan", 1, 1, 10, 10, 4)(_ => Some(outputs))) { _ =>
            preparing.countDown()
            throw error
          }
        }
      })
      assert(preparing.await(5, TimeUnit.SECONDS))
      withResource(queue.enqueue("scan", 1, 1, 10, 10, 7)(_ => fail("second decode"))) { peer =>
        assert(!failed.isDone)
        work.poll(5, TimeUnit.SECONDS).run()
        val thrown = intercept[ExecutionException] { failed.get(5, TimeUnit.SECONDS) }
        assert(thrown.getCause eq error)
        assert(outputs(0).closed.get() == 1 && outputs(1).closed.get() == 0)
        withResource(peer.take())(out => assert(out.contains(outputs(1))))
      }
      assert(outputs(1).closed.get() == 1)
    } finally {
      producer.shutdownNow()
    }
  }

  test("a failed worker decode can fall back for all inputs or propagate the original error") {
    assert(runGroup(_ => None) == Seq(None, None))
    val error = new IllegalStateException("group failure")
    val thrown = intercept[ExecutionException] { runGroup(_ => throw error) }
    assert(thrown.getCause eq error)
    val extra = new Item(0)
    intercept[ExecutionException] { runGroup(_ => Some(Array(extra))) }
    assert(extra.closed.get() == 1)
  }

  test("rejected work releases the group key for the next dispatch") {
    val attempts = new AtomicInteger()
    val queue = new ScanGroupQueue[String, Int, Item]({ task =>
      if (attempts.incrementAndGet() == 1) throw new RejectedExecutionException()
      task.run()
    }, collectMicros = 0)
    for (_ <- 1 to 2) {
      withResource(queue.enqueue("same", 1, 1, 10, 10, 1)(_ => fail("decoded a singleton"))) {
        ticket => assert(ticket.take().isEmpty)
      }
    }
    assert(attempts.get() == 2)
  }

  test("an interrupted producer retains its input until worker admission finishes") {
    val work = new LinkedBlockingQueue[Runnable]()
    val queue = new ScanGroupQueue[String, Item, Item](work.add(_), collectMicros = 0)
    val producer = Executors.newSingleThreadExecutor()
    try {
      for (_ <- 1 to 2) {
        val input = new Item(7)
        val result = producer.submit(new Callable[Boolean] {
          override def call(): Boolean = withResource(input) { in =>
            Thread.currentThread().interrupt()
            val ticket = queue.enqueue("same", 1, 1, 10, 10, in, _ => {
              assert(in.closed.get() == 0)
              None
            })(_ => fail("decoded after cancellation"))
            withResource(ticket)(_.take().isEmpty && Thread.currentThread().isInterrupted)
          }
        })
        work.poll(5, TimeUnit.SECONDS).run()
        assert(result.get(5, TimeUnit.SECONDS))
        assert(input.closed.get() == 1)
      }
    } finally {
      producer.shutdownNow()
    }
  }

  test("a worker never combines incompatible keys or chunks beyond the reader limits") {
    val work = new LinkedBlockingQueue[Runnable]()
    val queue = new ScanGroupQueue[String, Int, Item](work.add(_), collectMicros = 0)
    val producers = Executors.newFixedThreadPool(4)
    try {
      val inputs = Seq(("a", 6, 1), ("a", 5, 6), ("a", 1, 5), ("b", 1, 1))
      val jobs = inputs.map { case (key, bytes, rows) =>
        val f = producers.submit(new Callable[Option[Item]] {
          override def call(): Option[Item] =
            withResource(queue.enqueue(key, bytes, rows, 10, 10, rows)(
              _ => fail("mixed groups")))(_.take())
        })
        // Ensure the preceding input is registered before adding the next one.
        (f, work.poll(5, TimeUnit.SECONDS))
      }
      jobs.reverse.foreach(_._2.run())
      assert(jobs.forall(_._1.get(5, TimeUnit.SECONDS).isEmpty))
    } finally {
      producers.shutdownNow()
    }
  }

  test("scan windows follow pressure without permanently disabling speculation") {
    var free = 4L
    var active = 0
    val window = new ScanReadWindow(4, () => free, () => active, initialTasks = 12)
    def check(cpu: Int, gpu: Int): Unit = {
      assert(window.nextDepth() == cpu)
      assert(window.canSubmit(Seq(false))(identity) == (gpu >= 1))
      assert(window.canSubmit(Seq(true, false))(identity) == (gpu == 2))
    }
    check(1, 0)
    active = 2
    check(2, 2)
    free = 1
    check(1, 1)
    free = 0
    check(1, 0)
    active = 8
    for (_ <- 1 to 8) check(1, 0)
    free = 3
    active = 1
    check(2, 2)
  }

  test("unused GPU results back off independently of CPU copies and probe again") {
    val window = new ScanReadWindow(4, () => 3L, () => 1, initialTasks = 1)
    def check(probe: Boolean, second: Boolean = false): Unit = {
      assert(window.nextDepth() == 2)
      // The first slot may still contain a CPU-only copy from the cooldown.
      assert(window.canSubmit(Seq(false, false))(identity) == probe)
      assert(window.canSubmit(Seq(true, false))(identity) == second)
    }
    check(probe = true, second = true)
    window.recordDecode(used = false)
    check(probe = true)
    window.recordDecode(used = false)
    for (_ <- 1 to 4) check(probe = false)
    check(probe = true)
    window.recordDecode(used = true)
    check(probe = true, second = true)
  }

  test("small chunks stay on the CPU read-ahead path") {
    val mib = 1024L * 1024
    assert(ScanGpuQueue.reserve(mib - 1, 2 * mib).isEmpty)
    assert(ScanGpuQueue.reserve(2 * mib, mib).isEmpty)
    withResource(ScanGpuQueue.reserve(mib, mib)) { credit => assert(credit.isDefined) }
  }

  test("a demand read can withdraw an unstarted GPU request") {
    withResource(new ScanGpuTicket[Item](() => fail("ran after withdrawal"))) { ticket =>
      assert(ticket.take().isEmpty)
      ticket.run()
      assert(!ticket.ready)
    }
  }

  test("a GPU result belongs to the reader exactly once") {
    val item = new Item(1)
    withResource(new ScanGpuTicket(() => Some(item))) { ticket =>
      ticket.run()
      assert(ticket.ready)
      withResource(ticket.take().get)(out => assert(out eq item))
      assert(ticket.take().isEmpty)
    }
    assert(item.closed.get() == 1)
  }

  test("the GPU queue can finish a later chunk before the reader takes the first") {
    val pool = Executors.newFixedThreadPool(2)
    val started = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val first = new Item(1)
    val last = new Item(2)
    try {
      withResource(new ScanGpuTicket(() => {
        started.countDown()
        assert(release.await(5, TimeUnit.SECONDS))
        Some(first)
      })) { head =>
        pool.execute(head)
        assert(started.await(5, TimeUnit.SECONDS))
        withResource(new ScanGpuTicket(() => Some(last))) { tail =>
          pool.submit(tail).get(5, TimeUnit.SECONDS)
          assert(tail.ready && !head.ready)
          release.countDown()
          withResource(head.take().get)(out => assert(out eq first))
          // Early LIMIT discards the completed tail.
        }
      }
    } finally {
      release.countDown()
      pool.shutdownNow()
    }
    assert(first.closed.get() == 1 && last.closed.get() == 1)
  }

  test("a worker failure is delivered once with the original cause") {
    val error = new IllegalStateException("test failure")
    withResource(new ScanGpuTicket[Item](() => throw error)) { ticket =>
      ticket.run()
      assert(intercept[IllegalStateException](ticket.take()) eq error)
      assert(ticket.take().isEmpty)
    }
  }

  test("an unread chunk can defer a data error or split request to the regular reader") {
    assert(ScanGpuQueue.tryDecode[Item](throw new java.io.IOException("bad file")).isEmpty)
    assert(ScanGpuQueue.tryDecode[Item](
      throw new jni.GpuSplitAndRetryOOM("split in the foreground")).isEmpty)
    assertThrows[InterruptedException] {
      ScanGpuQueue.tryDecode[Item](throw new InterruptedException())
    }
  }

  private def pair(fail: Boolean, late: Boolean): Unit = {
    val batcher = new CrossTaskBatcher[String, Item, Item]("test",
      maxMembers = 2, collectMicros = 2000000, responseMillis = if (late) 200 else 5000)
    val inputs = Array(new Item(0), new Item(1))
    val outputs = Array(new Item(10), new Item(11))
    val release = new CountDownLatch(1)
    val runs = new AtomicInteger()
    val pool = Executors.newFixedThreadPool(2)
    try {
      val jobs = inputs.map { item =>
        pool.submit(new Callable[Option[Int]] {
          override def call(): Option[Int] = {
            val result = batcher.submit("key", 1, 2, 100)(item) { group =>
              runs.incrementAndGet()
              if (fail) throw new IllegalArgumentException("individual retry")
              if (late) assert(release.await(5, TimeUnit.SECONDS))
              group.map(in => outputs(in.value)).toArray
            }
            release.countDown()
            result.map(out => withResource(out)(_.value))
          }
        })
      }
      val results = jobs.map(_.get(10, TimeUnit.SECONDS))
      assert(runs.get() == 1)
      assert(inputs.forall(_.closed.get() == 1))
      if (fail) {
        assert(results.forall(_.isEmpty))
      } else {
        assert(results.count(_.isDefined) == (if (late) 1 else 2))
        results.indices.foreach(i => results(i).foreach(v => assert(v == 10 + i)))
        assert(outputs.forall(_.closed.get() == 1))
      }
    } finally {
      release.countDown()
      pool.shutdownNow()
    }
  }

  test("deliver each result to its original caller") {
    pair(fail = false, late = false)
  }

  test("a waiting group is open during admission and only the leader asks for a permit") {
    val entered = new CountDownLatch(1)
    val joined = new CountDownLatch(1)
    val admissions = new AtomicInteger()
    val batcher = new CrossTaskBatcher[String, Item, Item]("queued", maxMembers = 2,
      collectMicros = 2000000, responseMillis = 5000, beforeSeal = () => {
        admissions.incrementAndGet()
        entered.countDown()
        assert(joined.await(5, TimeUnit.SECONDS))
      })
    val pool = Executors.newSingleThreadExecutor()
    val first = new Item(1)
    val second = new Item(2)
    def execute(item: Item): Option[Int] = {
      // A large input can still join an existing compatible smaller group.
      batcher.submit("scan", if (item eq second) 8 else 1, 1, 10) {
        if (item eq second) joined.countDown()
        item
      } { group =>
        group.map(i => new Item(i.value)).toArray
      }.map(out => withResource(out)(_.value))
    }
    try {
      val leader = pool.submit(new Callable[Option[Int]] {
        override def call(): Option[Int] = execute(first)
      })
      assert(entered.await(5, TimeUnit.SECONDS))
      assert(batcher.canBatch("scan", 9, 1, 10, 10))
      assert(!batcher.canBatch("scan", 10, 1, 10, 10))
      assert(execute(second).contains(2))
      assert(leader.get(5, TimeUnit.SECONDS).contains(1))
      assert(admissions.get() == 1)
      assert(first.closed.get() == 1 && second.closed.get() == 1)
    } finally {
      joined.countDown()
      pool.shutdownNow()
    }
  }

  test("failed admission releases the retained input and removes the group") {
    val attempts = new AtomicInteger()
    val batcher = new CrossTaskBatcher[String, Item, Item]("queued", collectMicros = 0,
      beforeSeal = () => {
        if (attempts.incrementAndGet() == 1) throw new IllegalStateException("admission failed")
      })
    val first = new Item(1)
    val next = new Item(2)
    assertThrows[IllegalStateException] {
      batcher.submit("scan", 1, 1, 10)(first)(_ => fail("ran"))
    }
    assert(batcher.submit("scan", 1, 1, 10)(next)(_ => fail("ran")).isEmpty)
    assert(first.closed.get() == 1 && next.closed.get() == 1)
    assert(attempts.get() == 2)
  }

  test("the first admitted task can pull the group and return results in input order") {
    val firstWaiting = new CountDownLatch(1)
    val admitted = new CountDownLatch(1)
    val calls = new AtomicInteger()
    val batcher = new CrossTaskBatcher[String, Item, Item]("pull", collectMicros = 0,
      pullOnAdmission = true, beforeSeal = () => {
        if (calls.getAndIncrement() == 0) {
          firstWaiting.countDown()
          assert(admitted.await(5, TimeUnit.SECONDS))
        }
      })
    val pool = Executors.newSingleThreadExecutor()
    val inputs = Array(new Item(1), new Item(2))
    val outputs = Array(new Item(11), new Item(12))
    def submit(index: Int): Option[Int] = {
      batcher.submit("key", 1, 1, 10)(inputs(index)) { group =>
        assert(index == 1)
        assert(group.map(_.value) == Seq(1, 2))
        outputs.clone()
      }.map(out => withResource(out)(_.value))
    }
    try {
      val original = pool.submit(new Callable[Option[Int]] {
        override def call(): Option[Int] = submit(0)
      })
      assert(firstWaiting.await(5, TimeUnit.SECONDS))
      assert(submit(1).contains(12))
      admitted.countDown()
      assert(original.get(5, TimeUnit.SECONDS).contains(11))
      assert((inputs ++ outputs).forall(_.closed.get() == 1))
    } finally {
      admitted.countDown()
      pool.shutdownNow()
    }
  }

  test("read ahead never blocks demand on exhausted credit and releases on failure") {
    val budget = new ScanReadAhead(100)
    assert(budget.reserve(50, 49).isEmpty)
    assertThrows[IllegalStateException] {
      withResource(budget.reserve(75, 100).get) { _ =>
        assert(budget.reserve(26, 100).isEmpty)
        withResource(budget.reserve(25, 100).get) { _ =>
          assert(budget.reserve(1, 100).isEmpty)
        }
        throw new IllegalStateException("early reader close")
      }
    }
    withResource(budget.reserve(100, 100).get)(_ => ())
  }

  test("a reader row limit can reject a group independently of its byte size") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("row-limit")
    assert(batcher.submit("key", 1, 8, 100, rowLimit = 8)(
      fail("retained"))(_ => fail("ran")).isEmpty)
  }

  test("inputs above half a limit never start a timed collection window") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("large",
      beforeSeal = () => fail("waited for an incompatible peer"))
    assert(batcher.canBatch("key", 50, 5, 100, 10))
    assert(!batcher.canBatch("key", 51, 5, 100, 10))
    assert(!batcher.canBatch("key", 50, 6, 100, 10))
    assert(batcher.submit("key", 51, 1, 100)(fail("retained"))(_ => fail("ran")).isEmpty)
    assert(batcher.submit("key", 1, 5, 100, rowLimit = 9)(
      fail("retained"))(_ => fail("ran")).isEmpty)
  }

  test("release retained inputs and retry individually on group failure") {
    pair(fail = true, late = false)
  }

  test("a timed out follower leaves its late output with the leader") {
    pair(fail = false, late = true)
  }

  test("large batches bypass retention and a singleton releases its input") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("test", collectMicros = 0)
    val input = new Item(7)
    assert(batcher.submit("one", 100, 1, 100)(fail("retained"))(_ => fail("ran")).isEmpty)
    assert(batcher.submit("two", 1, 1, 100)(input)(_ => fail("ran")).isEmpty)
    assert(input.closed.get() == 1)
  }

  test("interrupting a waiting leader cleans up its group") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("test")
    val input = new Item(42)
    Thread.currentThread().interrupt()
    try {
      assertThrows[InterruptedException] {
        batcher.submit("cancelled", 1, 1, 100)(input)(_ => fail("ran"))
      }
    } finally {
      Thread.interrupted()
    }
    assert(input.closed.get() == 1)
  }

  test("only projections within the combined decode and filter widths fuse with the filter") {
    val input = Array[DataType](LongType)
    val atLimit = CrossTaskProjection(1, input, input ++ input, filter = false, target = 1024)
    assert(atLimit.fitsFilterPipeline)
    assert(!atLimit.copy(outputTypes = atLimit.outputTypes :+ BooleanType).fitsFilterPipeline)
    assert(atLimit.copy(outputTypes = Array.fill[DataType](3)(BooleanType)).fitsFilterPipeline)
  }

  test("a widening projection uses locally coalesced input for small reader limits") {
    val input = Array[DataType](LongType)
    val wider = CrossTaskProjection(1, input, input ++ input, filter = false, target = 1024)
    assert(wider.preferCoalescedInput(64, 1024, 1024))
    assert(wider.preferCoalescedInput(Int.MaxValue, 512, 1024))
    assert(!wider.preferCoalescedInput(65, 513, 1024))
    assert(!wider.copy(outputTypes = input).preferCoalescedInput(32, 256, 1024))
  }

  test("fused scan pulls are isolated by scan id, nested scope and thread") {
    val types = Array[DataType](LongType)
    val outer = CrossTaskFusion.Pipeline(5L, 10, types, types, None, None,
      NoopMetric, preSplit = false, splits = NoopMetric)
    val inner = outer.copy(operatorId = 11)
    val other = Executors.newSingleThreadExecutor()
    try {
      CrossTaskFusion.during(outer) {
        assert(CrossTaskFusion.active(5).contains(outer))
        assert(CrossTaskFusion.active(6).isEmpty)
        assert(other.submit(new Callable[Boolean] {
          override def call(): Boolean = CrossTaskFusion.active(5).isEmpty
        }).get(5, TimeUnit.SECONDS))
        assertThrows[IllegalArgumentException] {
          CrossTaskFusion.during(inner) {
            assert(CrossTaskFusion.active(5).contains(inner))
            throw new IllegalArgumentException("failure during a nested scan")
          }
        }
        assert(CrossTaskFusion.active(5).contains(outer))
      }
      assert(CrossTaskFusion.active(5).isEmpty)
    } finally {
      other.shutdownNow()
    }
  }

  test("supportedType covers decimal, date, string and unsigned chunk types") {
    assert(CrossTaskProjection.supportedType(DecimalType(18, 2)))
    assert(CrossTaskProjection.supportedType(DecimalType(38, 4)))
    assert(CrossTaskProjection.supportedType(DateType))
    assert(CrossTaskProjection.supportedType(StringType))
    assert(CrossTaskProjection.supportedType(GpuUnsignedIntegerType))
    assert(CrossTaskProjection.supportedType(GpuUnsignedLongType))
    assert(!CrossTaskProjection.supportedType(new StructType()))
    assert(!CrossTaskProjection.supportedExpr(GpuSparkPartitionID()))
  }

  test("compact predicates keep validity flags and remap repeated bound references") {
    val purchase = GpuBoundReference(4, BooleanType, nullable = true)(ExprId(7), "purchase")
    val user = GpuBoundReference(0, StringType, nullable = true)(ExprId(8), "user")
    val app = GpuBoundReference(1, StringType, nullable = true)(ExprId(9), "app")
    val expr = GpuAnd(GpuAnd(GpuIsNotNull(purchase), purchase),
      GpuAnd(GpuIsNotNull(user), GpuIsNotNull(app)))
    assert(CrossTaskExpressions.eligible(expr))
    val compact = CrossTaskExpressions.compact(Seq(expr))
    assert(compact.extract.exprTiers.head ==
      Seq(purchase, GpuIsNotNull(user), GpuIsNotNull(app)))
    val refs = compact.compute.exprTiers.head.head.collect { case b: GpuBoundReference => b }
    assert(refs.map(_.ordinal) == Seq(0, 0, 1, 2))
    assert(refs.forall(_.dataType == BooleanType))
    assert(refs.map(_.nullable) == Seq(true, true, false, false))
  }

  test("a narrow filter reads only the predicate input even after cache column pruning") {
    val count = GpuBoundReference(2, IntegerType, nullable = true)(ExprId(3), "count")
    val expr = GpuAnd(GpuIsNotNull(count), GpuGreaterThan(count, GpuLiteral(0, IntegerType)))
    assert(CrossTaskExpressions.eligible(expr))
    val compact = CrossTaskExpressions.compact(Seq(expr))
    assert(compact.extract.exprTiers.head == Seq(count))
    assert(compact.compute.exprTiers.head.head.collect {
      case b: GpuBoundReference => b.ordinal
    } == Seq(0, 0))
  }

  test("partial string projection deduplicates inputs without changing the result order") {
    val first = GpuBoundReference(9, StringType, nullable = true)(ExprId(3), "first")
    val second = GpuBoundReference(2, StringType, nullable = false)(ExprId(4), "second")
    val exprs = Seq(GpuAlias(GpuUpper(first), "upper")(), GpuLength(second), GpuLower(first))
    assert(exprs.forall(CrossTaskExpressions.eligible))
    val compact = CrossTaskExpressions.compact(exprs)
    assert(compact.extract.exprTiers.head == Seq(first, second))
    assert(compact.compute.exprTiers.head.flatMap(_.collect {
      case b: GpuBoundReference => b.ordinal
    }) == Seq(0, 1, 0))
    assert(compact.compute.exprTiers.head.map(_.dataType) ==
      Seq(StringType, IntegerType, StringType))
  }

  test("partition state, CPU bridges and nested inputs are never shared") {
    assert(!CrossTaskExpressions.eligible(GpuSparkPartitionID()))
    val bridge = GpuCpuBridgeExpression(Seq.empty,
      org.apache.spark.sql.catalyst.expressions.Literal("x"), StringType, true)
    assert(!CrossTaskExpressions.eligible(GpuUpper(bridge)))
    val nested = GpuBoundReference(0, new StructType(), true)(ExprId(1), "nested")
    assert(!CrossTaskExpressions.eligible(GpuIsNull(nested)))
  }

  test("overlap local work and let the first ready task claim the group") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("overlap", collectMicros = 5000000)
    val entered = new CountDownLatch(1)
    val release = new CountDownLatch(1)
    val pool = Executors.newSingleThreadExecutor()
    val inputs = Array(new Item(0), new Item(1))
    val outputs = Array(new Item(12), new Item(13))
    val samples = Array.fill(2)(new CrossTaskBatcher.Sample)
    val localCalls = new AtomicInteger()
    def run(i: Int): Option[Int] = {
      def local(): Unit = {
        localCalls.incrementAndGet()
        if (i == 0) {
          entered.countDown()
          assert(release.await(5, TimeUnit.SECONDS))
        }
      }
      val result = batcher.submitWithWork("x", 1, 1, 10, 10, Some(() => local()),
        Some(samples(i)), sealPair = true)(inputs(i)) { group =>
        assert(i == 1)
        assert(group.map(_.value) == Seq(0, 1))
        outputs.clone()
      }
      result.map(out => withResource(out)(_.value))
    }
    try {
      val first = pool.submit(new Callable[Option[Int]] {
        override def call(): Option[Int] = run(0)
      })
      assert(entered.await(5, TimeUnit.SECONDS))
      assert(run(1).contains(13))
      release.countDown()
      assert(first.get(5, TimeUnit.SECONDS).contains(12))
      assert(localCalls.get() == 2)
      assert(samples(1).waitNs == 0 && samples(1).joinNs >= 0)
      assert((inputs ++ outputs).forall(_.closed.get() == 1))
    } finally {
      release.countDown()
      pool.shutdownNow()
    }
  }

  test("failed local work abandons a delivered output without losing its peer's result") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("local failure")
    val first = new Item(1)
    val second = new Item(2)
    val dropped = new Item(10)
    val kept = new Item(20)
    def failAfterDelivery(): Unit = {
      val peer = batcher.submitWithWork("x", 1, 1, 10, 10, Some(() => ()),
        None, sealPair = true)(second)(_ => Array(dropped, kept))
      assert(peer.map(out => withResource(out)(_.value)).contains(20))
      throw new IllegalStateException("local failure")
    }
    val error = intercept[IllegalStateException] {
      batcher.submitWithWork("x", 1, 1, 10, 10, Some(() => failAfterDelivery()),
        None, sealPair = true)(first)(_ => fail("claimed twice"))
    }
    assert(error.getMessage == "local failure")
    assert(Seq(first, second, dropped, kept).forall(_.closed.get() == 1))
  }

  test("overlap singles do not sleep and rejected inputs skip local callbacks") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("bypass", collectMicros = 5000000)
    val input = new Item(1)
    val single = new CrossTaskBatcher.Sample
    val large = new CrossTaskBatcher.Sample
    var calls = 0
    def run(size: Int, sample: CrossTaskBatcher.Sample): Unit = {
      assert(batcher.submitWithWork("x", size, 1, 10, 10, Some(() => calls += 1),
        Some(sample), sealPair = true)(input)(_ => fail("ran a singleton")).isEmpty)
    }
    run(1, single)
    run(9, large)
    assert(calls == 1 && input.closed.get() == 1)
    assert(single.singleton && single.waitNs == 0 && !single.rejected)
    assert(!large.singleton && large.rejected && large.waitNs == 0)
  }

  test("a ready pair wakes the collector without waiting for a full group") {
    val batcher = new CrossTaskBatcher[String, Item, Item]("pair", maxMembers = 8,
      collectMicros = 30000000, responseMillis = 5000)
    val pool = Executors.newFixedThreadPool(2)
    val inputs = Seq(new Item(0), new Item(1))
    try {
      val jobs = inputs.map { in =>
        pool.submit(new Callable[Option[Int]] {
          override def call(): Option[Int] = {
            batcher.submitWithWork("x", 1, 1, 10, 10, None, None, sealPair = true)(in) {
              group => group.map(item => new Item(item.value + 10)).toArray
            }.map(out => withResource(out)(_.value))
          }
        })
      }
      assert(jobs.map(_.get(5, TimeUnit.SECONDS)) == Seq(Some(10), Some(11)))
      assert(inputs.forall(_.closed.get() == 1))
    } finally {
      pool.shutdownNow()
    }
  }

  test("merge local and shared output columns in original projection order") {
    val slots = CrossTaskExpressions.outputSlots(6, Seq(0, 3, 5))
    assert(slots.toSeq == Seq(0, -1, -2, 1, -3, 2))
  }

  test("task ID partitioning preserves per-task rows including empty tasks") {
    withResource(CrossTaskProjection.makeTaskIds(Seq(2L, 0L, 3L, 0L))) { orderedIds =>
      assert(CrossTaskProjection.orderedTaskBoundaries(orderedIds.getBase, 4).toSeq ==
        Seq(2, 2, 5))
    }
    withResource(ColumnVector.fromInts(2, 0, 2, 0, 2)) { unorderedIds =>
      withResource(ColumnVector.fromLongs(20L, 1L, 21L, 2L, 22L)) { vals =>
        withResource(new Table(vals)) { tbl =>
          withResource(CrossTaskBatcher.partitionByTaskId(tbl, unorderedIds, 4).toSeq) { parts =>
            val rows = parts.map { p =>
              withResource(p.getColumn(0).copyToHost()) { h =>
                (0L until p.getRowCount).map(h.getLong)
              }
            }
            assert(rows(0).sorted == Seq(1L, 2L))
            assert(rows(1).isEmpty)
            assert(rows(2).sorted == Seq(20L, 21L, 22L))
            assert(rows(3).isEmpty)
          }
        }
      }
    }
  }

  test("ExpandOp preserves per-task rows across single-chunk and multi-chunk slices") {
    val outTypes = Array[DataType](LongType, IntegerType)
    val ref = GpuBoundReference(0, LongType, nullable = true)(ExprId(1), "x")
    val p0 = GpuTieredProject(Seq(Seq(ref, GpuLiteral(0, IntegerType))))
    val p1 = GpuTieredProject(Seq(Seq(
      GpuAdd(ref, GpuLiteral(10L, LongType), failOnError = false)(),
      GpuLiteral(1, IntegerType))))
    val p2 = GpuTieredProject(Seq(Seq(
      GpuLiteral(null, LongType),
      GpuLiteral(2, IntegerType))))

    Seq(1024L * 1024L, 1L).foreach { budget =>
      val inRowsMetric = new LocalGpuMetric()
      val inBatchesMetric = new LocalGpuMetric()
      val outRowsMetric = new LocalGpuMetric()
      val outBatchesMetric = new LocalGpuMetric()
      val expandOp = CrossTaskFusion.ExpandOp(
        None,
        Seq(p0, p1, p2),
        outTypes,
        budget,
        inRowsMetric,
        inBatchesMetric,
        outRowsMetric,
        outBatchesMetric,
        NoopMetric,
        NoopMetric)
      val pipeline = CrossTaskFusion.Pipeline(
        1L, 99, Array[DataType](LongType), outTypes, Seq(expandOp), None, NoopMetric)

      val inputBatch = withResource(ColumnVector.fromLongs(3L, 4L, 7L)) { cv =>
        new ColumnarBatch(Array(GpuColumnVector.from(cv.incRefCount(), LongType)), 3)
      }
      val res = pipeline.evaluateWithCounts(inputBatch, Array(2L, 0L, 1L))
      withResource(res.tables.toSeq) { parts =>
        val decoded = parts.map { tbl =>
          withResource(tbl.getColumn(0).copyToHost()) { h0 =>
            withResource(tbl.getColumn(1).copyToHost()) { h1 =>
              (0 until tbl.getRowCount.toInt).map { r =>
                val vOpt = if (h0.isNull(r)) None else Some(h0.getLong(r))
                (vOpt, h1.getInt(r))
              }.sortBy { case (vOpt, gid) => (gid, vOpt.getOrElse(-1L)) }
            }
          }
        }
        assert(decoded(0) == Seq(
          (Some(3L), 0), (Some(4L), 0),
          (Some(13L), 1), (Some(14L), 1),
          (None, 2), (None, 2)))
        assert(decoded(1).isEmpty)
        assert(decoded(2) == Seq(
          (Some(7L), 0),
          (Some(17L), 1),
          (None, 2)))
      }
      assert(inRowsMetric.value == 3L)
      assert(inBatchesMetric.value == 3L)
      assert(outRowsMetric.value == 9L)
      assert(outBatchesMetric.value == 9L)
    }
  }
}
