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

import java.io.{BufferedOutputStream, ByteArrayInputStream, ByteArrayOutputStream,
  IOException, OutputStream}
import java.util.zip.{GZIPInputStream, GZIPOutputStream}

import scala.reflect.ClassTag

import com.nvidia.spark.rapids.Arm.withResource
import org.mockito.ArgumentMatchers.any
import org.mockito.Mockito.{mock, when}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.serializer.{SerializationStream, SerializerInstance}

class ShuffleWriteContainerSuite extends AnyFunSuite {
  private def serializer(): SerializerInstance = {
    val instance = mock(classOf[SerializerInstance])
    when(instance.serializeStream(any(classOf[OutputStream]))).thenAnswer { invocation =>
      val sink = new BufferedOutputStream(invocation.getArgument[OutputStream](0))
      new SerializationStream {
        override def writeObject[T: ClassTag](value: T): SerializationStream = {
          sink.write(value.asInstanceOf[Array[Byte]])
          this
        }
        override def writeKey[T: ClassTag](key: T): SerializationStream = this
        override def writeValue[T: ClassTag](value: T): SerializationStream = {
          writeObject(value)
          if (value.asInstanceOf[Array[Byte]].isEmpty) throw new IOException("injected")
          this
        }
        override def flush(): Unit = sink.flush()
        override def close(): Unit = sink.close()
      }
    }
    instance
  }

  private def decode(slice: ShuffleWriteSlice): Array[Byte] = {
    withResource(new ByteArrayOutputStream()) { encoded =>
      slice.writeTo(encoded)
      withResource(new GZIPInputStream(new ByteArrayInputStream(encoded.toByteArray))) { stream =>
        Iterator.continually(stream.read()).takeWhile(_ != -1).map(_.toByte).toArray
      }
    }
  }

  test("partitions share storage but each frame can be decoded independently") {
    val writer = serializer()
    val inputs = Seq(Array.fill[Byte](30)(1), Array.fill[Byte](40)(2))
    val frames = withResource(new ShuffleWriteContainer) { group =>
      group.enable(1024)
      inputs.map(bytes => group.append(writer, new GZIPOutputStream(_), 0, bytes))
    }
    assert(frames.head.data eq frames.last.data)
    assert(frames.last.offset == frames.head.length)
    assert(decode(frames.last).sameElements(inputs.last))
    assert(decode(frames.head).sameElements(inputs.head))
  }

  test("growing the buffer and failing a record preserve earlier slices") {
    val writer = serializer()
    val small = Array.fill[Byte](8)(9)
    val large = new Array[Byte](65536)
    new java.util.Random(17L).nextBytes(large)
    withResource(new ShuffleWriteContainer) { group =>
      group.enable(1)
      val first = group.append(writer, new GZIPOutputStream(_), 1, small)
      assert(group.hasStream)
      intercept[IOException] {
        group.append(writer, new GZIPOutputStream(_), 2, Array.empty[Byte])
      }
      assert(!group.hasStream)
      val last = group.append(writer, new GZIPOutputStream(_), 3, large)
      assert(first.data ne last.data)
      assert(decode(last).sameElements(large))
      assert(decode(first).sameElements(small))
    }
  }
}
