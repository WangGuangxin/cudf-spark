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

package com.nvidia.spark.rapids.fileio;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import com.nvidia.spark.rapids.jni.fileio.SeekableInputStream;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.security.UserGroupInformation;

import java.io.DataInputStream;
import java.io.IOException;
import java.security.PrivilegedExceptionAction;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;

/** Parallel byte-range reads through independent streams supplied by the file adapter. */
public final class OssParallelRangeReader {
    private static final String ENABLED = "fs.oss.rapids.perfio.enabled";
    private static final int PARALLEL_READ_THREADS = 8;
    private static final ThreadLocal<Long> WORKER_BYTES_READ = ThreadLocal.withInitial(() -> 0L);

    private static final class ParallelReads {
        private static final ExecutorService POOL = Executors.newFixedThreadPool(
                PARALLEL_READ_THREADS, runnable -> {
                    Thread thread = new Thread(runnable, "rapids-oss-range-reader");
                    thread.setDaemon(true);
                    return thread;
                });
    }

    private OssParallelRangeReader() {}

    public static boolean isEnabled(Configuration conf) {
        return conf.getBoolean(ENABLED, false);
    }

    /** Cumulative Hadoop bytes read by parallel workers on behalf of the calling thread. */
    public static long getWorkerBytesRead() {
        return WORKER_BYTES_READ.get();
    }

    /**
     * Returns false if the caller should use its usual serial read path.
     */
    public static boolean tryRead(RapidsInputFile file, HostMemoryBuffer output,
            List<CopyRange> ranges, int copyBufferSize) throws IOException {
        if (ranges.size() <= 1 || !canReadInParallel(output, ranges)) {
            return false;
        }
        readRangesInParallel(file, output, ranges,
                getCopyBufferAllocationSize(ranges, copyBufferSize));
        return true;
    }

    private static boolean canReadInParallel(HostMemoryBuffer output, List<CopyRange> copyRanges) {
        List<CopyRange> sorted = new ArrayList<>(copyRanges);
        sorted.sort(Comparator.comparingLong(CopyRange::getOutputOffset));
        long previousEnd = 0;
        for (CopyRange range : sorted) {
            long inputOffset = range.getInputOffset();
            long outputOffset = range.getOutputOffset();
            long length = range.getLength();
            if (inputOffset < 0 || outputOffset < previousEnd || length <= 0 ||
                    length > Long.MAX_VALUE - inputOffset ||
                    length > output.getLength() - outputOffset) {
                // Preserve the serial reader's validation and ordering for these ranges.
                return false;
            }
            previousEnd = outputOffset + length;
        }
        return true;
    }

    private static void readRangesInParallel(RapidsInputFile file, HostMemoryBuffer output,
            List<CopyRange> copyRanges, int bufferSize) throws IOException {
        UserGroupInformation user = UserGroupInformation.getCurrentUser();
        ClassLoader classLoader = Thread.currentThread().getContextClassLoader();
        AtomicInteger nextRange = new AtomicInteger();
        int workerCount = Math.min(PARALLEL_READ_THREADS, copyRanges.size());
        List<CompletableFuture<Long>> readers = new ArrayList<>(workerCount);
        for (int i = 0; i < workerCount; i++) {
            readers.add(CompletableFuture.supplyAsync(() -> {
                Thread thread = Thread.currentThread();
                ClassLoader original = thread.getContextClassLoader();
                thread.setContextClassLoader(classLoader);
                try {
                    return user.doAs((PrivilegedExceptionAction<Long>) () -> {
                        long before = currentThreadBytesRead();
                        copyRanges(file, output, copyRanges, nextRange, bufferSize);
                        return Math.max(0L, currentThreadBytesRead() - before);
                    });
                } catch (IOException e) {
                    throw new CompletionException(e);
                } catch (InterruptedException e) {
                    throw new CompletionException(new IOException("OSS range read interrupted", e));
                } finally {
                    thread.setContextClassLoader(original);
                }
            }, ParallelReads.POOL));
        }
        // Wait for every writer before the caller can close the host buffer, even on failure.
        try {
            CompletableFuture.allOf(readers.toArray(new CompletableFuture<?>[0])).join();
        } catch (CompletionException e) {
            if (e.getCause() instanceof IOException) {
                throw (IOException) e.getCause();
            }
            throw e;
        }
        long total = getWorkerBytesRead();
        for (CompletableFuture<Long> reader : readers) {
            total += reader.join();
        }
        WORKER_BYTES_READ.set(total);
    }

    @SuppressWarnings("deprecation")
    private static long currentThreadBytesRead() {
        return FileSystem.getAllStatistics().stream()
                .mapToLong(stats -> stats.getThreadStatistics().getBytesRead())
                .sum();
    }

    private static void copyRanges(RapidsInputFile file, HostMemoryBuffer output,
            List<CopyRange> ranges, AtomicInteger nextRange, int bufferSize) throws IOException {
        int index = nextRange.getAndIncrement();
        if (index >= ranges.size()) {
            return;
        }
        byte[] buffer = new byte[bufferSize];
        // Separate connector streams let workers seek independently and reuse read-ahead.
        try (SeekableInputStream stream = file.open()) {
            DataInputStream input = new DataInputStream(stream);
            do {
                CopyRange range = ranges.get(index);
                stream.seek(range.getInputOffset());
                long copied = 0;
                while (copied < range.getLength()) {
                    int length = (int) Math.min(bufferSize, range.getLength() - copied);
                    input.readFully(buffer, 0, length);
                    output.setBytes(range.getOutputOffset() + copied, buffer, 0, length);
                    copied += length;
                }
                index = nextRange.getAndIncrement();
            } while (index < ranges.size());
        }
    }

    public static int getCopyBufferAllocationSize(
            List<RapidsInputFile.CopyRange> copyRanges, int copyBufferSize) {
        long maxRangeLength = 0;
        for (RapidsInputFile.CopyRange copyRange : copyRanges) {
            maxRangeLength = Math.max(maxRangeLength, copyRange.getLength());
            if (maxRangeLength >= copyBufferSize) {
                return copyBufferSize;
            }
        }
        return (int) maxRangeLength;
    }
}
