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

import java.io.{ByteArrayOutputStream, IOException}
import java.nio.ByteBuffer
import java.nio.channels.WritableByteChannel

import com.nvidia.spark.rapids.spill.SpillablePartialFileHandle
import org.mockito.ArgumentMatchers.{any, anyLong}
import org.mockito.Mockito.{verify, when}
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar.mock

class MultiSegmentFileRegionSuite extends AnyFunSuite {

  private def stubHandleTransferTo(
      handle: SpillablePartialFileHandle,
      data: Array[Byte]): Unit = {
    when(handle.transferTo(anyLong(), anyLong(), any[WritableByteChannel]()))
      .thenAnswer(invocation => {
        val position = invocation.getArgument[Long](0).toInt
        val length = invocation.getArgument[Long](1).toInt
        val target = invocation.getArgument[WritableByteChannel](2)
        val remaining = data.length - position
        if (remaining <= 0) {
          -1L
        } else {
          val toCopy = math.min(length, remaining)
          target.write(ByteBuffer.wrap(data, position, toCopy)).toLong
        }
      })
  }

  test("transferTo returns zero when the target channel is not writable") {
    val data = "shuffle-data".getBytes("UTF-8")
    val handle = mock[SpillablePartialFileHandle]
    stubHandleTransferTo(handle, data)

    val region = new MultiSegmentFileRegion(
      Seq(PartitionSegment(handle, 0, data.length)), Seq(handle))
    val channel = new ZeroThenWriteChannel

    try {
      assert(region.transferTo(channel, 0) === 0)
      assert(region.transferred() === 0)
      assert(channel.writeCalls === 1)

      assert(region.transferTo(channel, 0) === data.length)
      assert(region.transferred() === data.length)
      assert(channel.bytes === data)
    } finally {
      assert(region.release())
    }

    verify(handle).acquireRead()
    verify(handle).releaseRead()
  }

  test("transferTo streams multi-segment data across partial writes without 64KB chunk cap") {
    val seg1 = Array.tabulate[Byte](128 * 1024)(i => (i % 127).toByte)
    val seg2 = Array.tabulate[Byte](96 * 1024)(i => ((i * 7) % 127).toByte)
    val h1 = mock[SpillablePartialFileHandle]
    val h2 = mock[SpillablePartialFileHandle]
    stubHandleTransferTo(h1, seg1)
    stubHandleTransferTo(h2, seg2)

    val region = new MultiSegmentFileRegion(
      Seq(PartitionSegment(h1, 0, seg1.length), PartitionSegment(h2, 0, seg2.length)),
      Seq(h1, h2))
    val channel = new CappedWriteChannel(maxBytesPerWrite = 96 * 1024)

    try {
      var pos = 0L
      while (pos < region.count()) {
        val written = region.transferTo(channel, pos)
        assert(written > 0)
        pos += written
      }
      assert(region.transferTo(channel, pos) === 0)
      assert(channel.bytes === (seg1 ++ seg2))
      assert(channel.maxChunkSeen === 128 * 1024)
    } finally {
      assert(region.release())
    }
  }

  test("transferTo throws IOException on unexpected EOF") {
    val handle = mock[SpillablePartialFileHandle]
    when(handle.transferTo(anyLong(), anyLong(), any[WritableByteChannel]())).thenReturn(-1L)
    val region = new MultiSegmentFileRegion(
      Seq(PartitionSegment(handle, 0, 16)), Seq(handle))
    val channel = new ZeroThenWriteChannel
    try {
      assertThrows[IOException] {
        region.transferTo(channel, 0)
      }
    } finally {
      assert(region.release())
    }
  }

  private final class ZeroThenWriteChannel extends WritableByteChannel {
    private val output = new ByteArrayOutputStream()
    private var open = true
    var writeCalls: Int = 0

    override def write(src: ByteBuffer): Int = {
      writeCalls += 1
      if (writeCalls == 1) {
        0
      } else {
        val bytes = new Array[Byte](src.remaining())
        src.get(bytes)
        output.write(bytes)
        bytes.length
      }
    }

    override def isOpen: Boolean = open

    override def close(): Unit = {
      open = false
    }

    def bytes: Array[Byte] = output.toByteArray
  }

  private final class CappedWriteChannel(maxBytesPerWrite: Int) extends WritableByteChannel {
    private val output = new ByteArrayOutputStream()
    private var open = true
    var maxChunkSeen: Int = 0

    override def write(src: ByteBuffer): Int = {
      maxChunkSeen = math.max(maxChunkSeen, src.remaining())
      val toWrite = math.min(src.remaining(), maxBytesPerWrite)
      val bytes = new Array[Byte](toWrite)
      src.get(bytes)
      output.write(bytes)
      toWrite
    }

    override def isOpen: Boolean = open

    override def close(): Unit = {
      open = false
    }

    def bytes: Array[Byte] = output.toByteArray
  }
}
