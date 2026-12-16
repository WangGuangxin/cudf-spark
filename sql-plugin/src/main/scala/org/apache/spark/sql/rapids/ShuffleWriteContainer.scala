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

import java.io.OutputStream

import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import com.nvidia.spark.rapids.jni.kudo.OpenByteArrayOutputStream

import org.apache.spark.serializer.{SerializationStream, SerializerInstance}

/**
 * A worker appends independent partition frames to one heap buffer. Publish only a completed
 * range and its backing array. If the buffer grows, an earlier future still owns its original
 * array and can be drained concurrently. The worker never rewrites a published prefix.
 */
private[rapids] final class ShuffleWriteContainer extends OutputStream {
  private var buffer: OpenByteArrayOutputStream = _
  private var stream: SerializationStream = _
  private var sink: OutputStream = _

  def enable(estimatedBytes: Long): Unit = {
    // The group is bounded by the scheduler. Avoid reserving its full uncompressed size.
    val initialBytes = math.max(32L, math.min(estimatedBytes, 64L * 1024))
    buffer = new OpenByteArrayOutputStream(initialBytes.toInt)
  }

  def enabled: Boolean = buffer != null
  def hasStream: Boolean = stream != null

  override def write(b: Int): Unit = sink.write(b)
  override def write(a: Array[Byte], off: Int, len: Int): Unit = sink.write(a, off, len)

  // The GPU serializer may buffer bytes. Drain them into this partition's codec. Closing
  // the codec finalizes its frame, so no second codec flush is needed here.
  override def flush(): Unit = ()

  def append(
      serializer: SerializerInstance,
      wrap: OutputStream => OutputStream,
      key: Any,
      value: Any): ShuffleWriteSlice = {
    val offset = buffer.getCount
    withResource(wrap(buffer)) { frame =>
      sink = frame
      var success = false
      try {
        if (stream == null) {
          stream = serializer.serializeStream(this)
        }
        stream.writeKey(key)
        stream.writeValue(value)
        stream.flush()
        success = true
      } finally {
        // A failed write can leave private data in the serializer. Never reuse it.
        try {
          if (!success) close()
        } finally {
          sink = null
        }
      }
    }
    ShuffleWriteSlice(buffer.getBuf, offset, buffer.getCount - offset)
  }

  // SerializationStream.close() also closes its output. Detach it before closing so a
  // recursive close of this relay is harmless, including on an exceptional write.
  override def close(): Unit = {
    val writer = stream
    stream = null
    writer.safeClose()
  }
}

private[rapids] final case class ShuffleWriteSlice(data: Array[Byte], offset: Int, length: Int) {
  def writeTo(out: OutputStream): Unit = if (length > 0) out.write(data, offset, length)
}
