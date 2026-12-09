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

/*** spark-rapids-shim-json-lines
{"spark": "350"}
{"spark": "351"}
{"spark": "352"}
{"spark": "353"}
{"spark": "354"}
{"spark": "355"}
{"spark": "356"}
{"spark": "357"}
{"spark": "358"}
{"spark": "359"}
{"spark": "400"}
{"spark": "401"}
{"spark": "402"}
{"spark": "403"}
{"spark": "404"}
{"spark": "411"}
{"spark": "412"}
{"spark": "413"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.iceberg

import java.io.IOException
import java.util.{Arrays, Collections, OptionalLong}
import java.util.concurrent.{Callable, CountDownLatch, CyclicBarrier, ExecutionException, Executors,
  TimeUnit, TimeoutException}
import java.util.concurrent.atomic.AtomicInteger

import ai.rapids.cudf.HostMemoryBuffer
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.fileio.OssParallelRangeReader
import com.nvidia.spark.rapids.fileio.iceberg.IcebergFileIO
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange
import org.apache.hadoop.conf.Configuration
import org.apache.iceberg.io.{FileIO, InputFile, OutputFile, SeekableInputStream}
import org.apache.iceberg.parquet.GpuParquetIO
import org.scalatest.funsuite.AnyFunSuite

class IcebergOssInputFileSuite extends AnyFunSuite {
  private val fileIO = new FileIO {
    override def newInputFile(path: String): InputFile =
      fail(s"Iceberg already supplied the input file for $path")
    override def newOutputFile(path: String): OutputFile = fail("Unexpected output file access")
    override def deleteFile(path: String): Unit = fail("Unexpected delete file access")
  }

  private class InMemoryInputFile(
      override val location: String,
      beforeSeek: Long => Unit = _ => (),
      onClose: Long => Unit = _ => ()) extends InputFile {
    val opened = new AtomicInteger
    val closed = new AtomicInteger

    override def getLength(): Long = 32L
    override def exists(): Boolean = true

    override def newStream(): SeekableInputStream = {
      opened.incrementAndGet()
      new SeekableInputStream {
        private var position = 0L
        private var seekOffset = 0L

        override def getPos(): Long = position

        override def seek(offset: Long): Unit = {
          seekOffset = offset
          beforeSeek(offset)
          position = offset
        }

        override def read(): Int = {
          if (position >= getLength()) {
            -1
          } else {
            val value = 100 + position.toInt
            position += 1
            value
          }
        }

        override def close(): Unit = {
          closed.incrementAndGet()
          onClose(seekOffset)
        }
      }
    }
  }

  private val disjointRanges = Arrays.asList(new CopyRange(7, 3, 0), new CopyRange(20, 2, 3))

  test("OSS parallel ranges use separate streams from the same Iceberg input file") {
    val conf = new Configuration(false)
    assert(!OssParallelRangeReader.isEnabled(conf))
    conf.setBoolean("fs.oss.rapids.perfio.enabled", true)
    val barrier = new CyclicBarrier(2)
    val delegate = new InMemoryInputFile("oss://bucket/file",
      _ => { barrier.await(10, TimeUnit.SECONDS); () })
    val input = new IcebergFileIO(fileIO, OssParallelRangeReader.isEnabled(conf))
      .newInputFile(delegate)
    assert(input.getDelegate eq delegate)
    withResource(HostMemoryBuffer.allocate(5, false)) { output =>
      input.readVectored(output, disjointRanges)
      val actual = new Array[Byte](5)
      output.getBytes(actual, 0, 0, actual.length)
      assert(actual.toSeq == Seq[Byte](107, 108, 109, 120, 121))
    }
    assert(delegate.opened.get() == 2)
    assert(delegate.closed.get() == 2)
  }

  test("parallel reads stay off by default and for non-OSS locations") {
    for ((location, enabled) <- Seq(("oss://bucket/file", false),
        ("s3://bucket/file", true), ("file:/tmp/file", true))) {
      val delegate = new InMemoryInputFile(location)
      val io = if (enabled) new IcebergFileIO(fileIO, true) else new IcebergFileIO(fileIO)
      withResource(HostMemoryBuffer.allocate(5, false)) { output =>
        io.newInputFile(delegate).readVectored(output, disjointRanges)
      }
      assert(delegate.opened.get() == 1)
      assert(delegate.closed.get() == 1)
    }
  }

  test("the shaded Parquet input reuses the planned OSS file length") {
    val delegate = new InMemoryInputFile("oss://bucket/file") {
      override def getLength(): Long = fail("Unexpected remote file length lookup")
    }
    val input = new IcebergFileIO(fileIO).newInputFile(delegate, OptionalLong.of(32L))
    assert(input.getDelegate eq delegate)
    assert(input.getLength == 32L)
    val parquetInput = GpuParquetIO.file(input)
    assert(parquetInput.getLength == 32L)
    withResource(parquetInput.newStream()) { stream =>
      stream.seek(7L)
    }
    assert(delegate.opened.get() == 1)
    assert(delegate.closed.get() == 1)
  }

  test("empty, single and overlapping ranges keep the serial Iceberg behavior") {
    val delegate = new InMemoryInputFile("oss://bucket/file")
    val input = new IcebergFileIO(fileIO, true).newInputFile(delegate)
    withResource(HostMemoryBuffer.allocate(4, false)) { output =>
      input.readVectored(output, Collections.emptyList[CopyRange]())
      assert(delegate.opened.get() == 0)
      input.readVectored(output, Collections.singletonList(new CopyRange(0, 4, 0)))
      assert(delegate.opened.get() == 1)
      input.readVectored(output, Arrays.asList(new CopyRange(1, 4, 0), new CopyRange(10, 2, 1)))
      val actual = new Array[Byte](4)
      output.getBytes(actual, 0, 0, actual.length)
      assert(actual.toSeq == Seq[Byte](101, 110, 111, 104))
      assert(delegate.opened.get() == 2)
    }
    assert(delegate.closed.get() == 2)
  }

  test("a failed range waits for other streams to close before returning") {
    val failureClosed = new CountDownLatch(1)
    val otherStarted = new CountDownLatch(1)
    val releaseOther = new CountDownLatch(1)
    val delegate = new InMemoryInputFile("oss://bucket/file", offset => {
      if (offset == 7) {
        throw new IOException("test range read failure")
      }
      otherStarted.countDown()
      if (!releaseOther.await(10, TimeUnit.SECONDS)) {
        throw new IOException("test timed out waiting to release range")
      }
    }, offset => {
      if (offset == 7) {
        failureClosed.countDown()
      }
    })
    val input = new IcebergFileIO(fileIO, true).newInputFile(delegate)
    withResource(HostMemoryBuffer.allocate(5, false)) { output =>
      val executor = Executors.newSingleThreadExecutor()
      try {
        val result = executor.submit(new Callable[Unit] {
          override def call(): Unit = input.readVectored(output, disjointRanges)
        })
        assert(failureClosed.await(10, TimeUnit.SECONDS))
        assert(otherStarted.await(10, TimeUnit.SECONDS))
        intercept[TimeoutException] {
          result.get(200, TimeUnit.MILLISECONDS)
        }
        releaseOther.countDown()
        val failure = intercept[ExecutionException] {
          result.get(10, TimeUnit.SECONDS)
        }
        assert(failure.getCause.isInstanceOf[IOException])
        assert(failure.getCause.getMessage == "test range read failure")
        assert(delegate.closed.get() == 2)
      } finally {
        releaseOther.countDown()
        executor.shutdown()
        assert(executor.awaitTermination(10, TimeUnit.SECONDS))
      }
    }
  }
}
