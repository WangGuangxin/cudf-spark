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

package org.apache.spark.shuffle.sort.io

import java.io.File
import java.nio.ByteBuffer
import java.nio.file.Files

import org.mockito.Mockito.when
import org.scalatest.funsuite.AnyFunSuite
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.SparkConf
import org.apache.spark.shuffle.IndexShuffleBlockResolver

class GroupedShuffleWriterSuite extends AnyFunSuite with MockitoSugar {
  test("buffered partition writes retain channel and stream offsets including the final tail") {
    val directory = Files.createTempDirectory("shuffle-grouped-").toFile
    val resolver = mock[IndexShuffleBlockResolver]
    when(resolver.getDataFile(1, 2L)).thenReturn(new File(directory, "shuffle.data"))
    val conf = new SparkConf(false).set("spark.cudf.shuffle.experimental.groupedIO", "true")
    val writer = new RapidsLocalDiskShuffleMapOutputWriter(1, 2L, 4, resolver, conf)
    writer.setForceFileOnlyMode()
    try {
      val first = writer.getPartitionWriter(0).openStream()
      first.write(17)
      first.close()
      val data = Array.tabulate[Byte](65536)(_.toByte)
      val middle = writer.getPartitionWriter(2).openChannelWrapper().get()
      assert(middle.channel().write(ByteBuffer.wrap(data)) == data.length)
      middle.channel().close()
      middle.close()
      val last = writer.getPartitionWriter(3).openStream()
      last.write(Array[Byte](10, 20))
      last.close()
      assert(writer.getPartitionLengths().sameElements(Array[Long](1, 0, 65536, 2)))
      writer.finishWritePhase()
      val actual = new Array[Byte](65539)
      val handle = writer.getPartialFileHandle().get
      assert(handle.getTotalBytesWritten == actual.length)
      assert(handle.readAt(0, actual, 0, actual.length) == actual.length)
      assert(actual.sameElements(Array[Byte](17) ++ data ++ Array[Byte](10, 20)))
    } finally {
      writer.abort(null)
      directory.delete()
    }
  }
}
