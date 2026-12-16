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

import java.util.concurrent.{ExecutionException, FutureTask, RejectedExecutionException}

import scala.collection.mutable.ArrayBuffer

import org.scalatest.funsuite.AnyFunSuite

class ShuffleCompressionGroupsSuite extends AnyFunSuite {
  test("dispatch immediately, group only queued work and isolate record failures") {
    val queue = ArrayBuffer.empty[FutureTask[Unit]]
    val groups = new ShuffleCompressionGroups(work => queue += work)
    val a = groups.submit(new FutureTask[Int](() => 12), 100)
    assert(queue.length == 1)
    val b = groups.submit(new FutureTask[Int](() => throw new Exception("bad record")), 10)
    val c = groups.submit(new FutureTask[Int](() => 34), 50)
    assert(queue.length == 1)
    queue.head.run()
    assert(a.get() == 12)
    assertThrows[ExecutionException](b.get())
    assert(c.get() == 34)
    val d = groups.submit(new FutureTask[Int](() => 56), 1)
    assert(queue.length == 2)
    queue.last.run()
    assert(d.get() == 56)
  }

  test("limit group bytes and cancel all pending records on shutdown or rejection") {
    val queue = ArrayBuffer.empty[FutureTask[Unit]]
    val groups = new ShuffleCompressionGroups(work => queue += work)
    val records = Seq(1, 3, 1024 * 1024).map { size =>
      groups.submit(new FutureTask[Int](() => size), size)
    }
    assert(queue.length == 2)
    queue.foreach(_.cancel(false))
    assert(records.forall(_.isCancelled))
    val rejected = new ShuffleCompressionGroups(_ => throw new RejectedExecutionException())
    val record = new FutureTask[Int](() => 0)
    assertThrows[RejectedExecutionException](rejected.submit(record, 1))
    assert(record.isCancelled)
  }
}
