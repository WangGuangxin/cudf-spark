/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids.fileio.hadoop;

import ai.rapids.cudf.HostMemoryBuffer;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile.CopyRange;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;

import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.URI;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Logger;

/** Uses the installed Hadoop Aliyun connector's authenticated store for exact ranged GETs. */
public final class OssDirectRangeReader {
    private static final String ALIYUN_FS =
            "org.apache.hadoop.fs.aliyun.oss.AliyunOSSFileSystem";
    private static final String ADB_SPARK_OSS_FS =
            "org.apache.hadoop.fs.aliyun.oss.AdbSparkOSSFileSystem";
    private static final Logger LOG = Logger.getLogger(OssDirectRangeReader.class.getName());
    private static final AtomicBoolean REPORTED = new AtomicBoolean();
    private static final ClassValue<Optional<RangeMethods>> METHODS =
            new ClassValue<Optional<RangeMethods>>() {
                @Override
                protected Optional<RangeMethods> computeValue(Class<?> fsClass) {
                    for (Class<?> type = fsClass; type != null; type = type.getSuperclass()) {
                        if (ALIYUN_FS.equals(type.getName())
                                || ADB_SPARK_OSS_FS.equals(type.getName())) {
                            try {
                                Method getStore = type.getMethod("getStore");
                                Method retrieve = getStore.getReturnType().getMethod(
                                        "retrieve", String.class, long.class, long.class);
                                if (InputStream.class.isAssignableFrom(retrieve.getReturnType())) {
                                    return Optional.of(new RangeMethods(getStore, retrieve));
                                }
                            } catch (NoSuchMethodException | SecurityException ignored) {
                                // A different connector version can still use the stream path.
                            }
                            break;
                        }
                    }
                    return Optional.empty();
                }
            };

    private final Object store;
    private final Method retrieve;
    private final String key;
    private final FileSystem.Statistics statistics;

    private OssDirectRangeReader(Object store, Method retrieve, String key,
            FileSystem.Statistics statistics) {
        this.store = store;
        this.retrieve = retrieve;
        this.key = key;
        this.statistics = statistics;
    }

    @SuppressWarnings("deprecation")
    public static OssDirectRangeReader create(FileSystem fs, Path path) {
        Optional<RangeMethods> api = METHODS.get(fs.getClass());
        if (!api.isPresent()) {
            return null;
        }
        URI object = fs.makeQualified(path).toUri();
        String objectPath = object.getPath();
        if (!"oss".equals(object.getScheme())
                || !Objects.equals(fs.getUri().getAuthority(), object.getAuthority())
                || objectPath == null || !objectPath.startsWith("/") || objectPath.length() <= 1) {
            return null;
        }
        RangeMethods methods = api.get();
        try {
            Object store = methods.getStore.invoke(fs);
            if (store != null) {
                return new OssDirectRangeReader(store, methods.retrieve, objectPath.substring(1),
                        FileSystem.getStatistics("oss", fs.getClass()));
            }
        } catch (IllegalAccessException | InvocationTargetException ignored) {
            // The standard Hadoop read path remains available if discovery fails.
        }
        return null;
    }

    /** Converts a tail read to an absolute byte range using the input file's length. */
    public static void readTail(RapidsInputFile file, long size, HostMemoryBuffer output)
            throws IOException {
        Objects.requireNonNull(output, "output");
        if (size < 0 || size > output.getLength()) {
            throw new IllegalArgumentException("Invalid destination size for OSS tail read");
        }
        if (size == 0) {
            return;
        }
        long length = file.getLength();
        if (size > length) {
            throw new EOFException("Cannot read a tail larger than the OSS object");
        }
        file.readVectored(output, Collections.singletonList(new CopyRange(length - size, size, 0)));
    }

    /** Returns the number of leading ranges handled. The caller reads any remaining ranges. */
    public static int readRanges(
            OssDirectRangeReader reader, HostMemoryBuffer output, List<CopyRange> ranges)
            throws IOException {
        long outputSize = output.getLength();
        boolean hasBytesToRead = false;
        for (CopyRange range : ranges) {
            long input = range.getInputOffset();
            long size = range.getLength();
            long destination = range.getOutputOffset();
            if (input < 0 || size < 0 || input > Long.MAX_VALUE - size || destination < 0
                    || size > outputSize - destination) {
                throw new IllegalArgumentException("Invalid OSS copy range");
            }
            hasBytesToRead |= size > 0;
        }
        if (!hasBytesToRead) {
            return ranges.size();
        }
        int completed = 0;
        if (reader != null) {
            for (CopyRange range : ranges) {
                if (range.getLength() > 0 && !reader.tryRead(output, range)) {
                    break;
                }
                completed++;
            }
        }
        return completed;
    }

    private boolean tryRead(HostMemoryBuffer output, CopyRange range) throws IOException {
        long start = range.getInputOffset();
        long length = range.getLength();
        try (InputStream stream = (InputStream) retrieve.invoke(
                store, key, start, start + (length - 1))) {
            if (stream == null) {
                return false;
            }
            output.copyFromStream(range.getOutputOffset(), stream, length);
            statistics.incrementBytesRead(length);
        } catch (IllegalAccessException ex) {
            return false;
        } catch (InvocationTargetException ex) {
            Throwable cause = ex.getCause();
            if (cause instanceof IOException) {
                throw (IOException) cause;
            }
            if (cause instanceof RuntimeException) {
                throw (RuntimeException) cause;
            }
            if (cause instanceof Error) {
                throw (Error) cause;
            }
            throw new IOException("OSS ranged GET failed", cause);
        }
        if (REPORTED.compareAndSet(false, true)) {
            LOG.info("Using ranged GET through the Hadoop Aliyun OSS connector");
        }
        return true;
    }

    private static final class RangeMethods {
        private final Method getStore;
        private final Method retrieve;

        private RangeMethods(Method getStore, Method retrieve) {
            this.getStore = getStore;
            this.retrieve = retrieve;
        }
    }
}
