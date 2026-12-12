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

package org.apache.hadoop.fs.aliyun.oss;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FSDataInputStream;
import org.apache.hadoop.fs.FSInputStream;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/** An in-memory fixture exposing the ADB Spark OSS connector's ranged-read API. */
public final class AdbSparkOSSFileSystem extends LocalFileSystem {
    private static final byte[] DATA = "0123456789ABCDEF".getBytes(StandardCharsets.US_ASCII);
    public static final int FOOTER_LENGTH = 20 * 1024;
    public static final int FOOTER_OFFSET = 12;
    public static final int PARQUET_LENGTH = FOOTER_OFFSET + FOOTER_LENGTH + 8;
    private static final byte[] PARQUET = parquetBytes();
    private static volatile State CURRENT = new State();

    public static final class State {
        public final AtomicInteger statusCalls = new AtomicInteger();
        public final AtomicInteger openCalls = new AtomicInteger();
        public final AtomicInteger rangeCalls = new AtomicInteger();
        public final AtomicInteger activeRanges = new AtomicInteger();
        public final AtomicInteger maxConcurrentRanges = new AtomicInteger();
        public volatile String key;
        public volatile long start;
        public volatile long end;
        public volatile CountDownLatch concurrencyBarrier;
        public volatile byte[] parquetBytes;

        byte[] bytes(String object) {
            if ("large-footer.parquet".equals(object)) {
                return PARQUET;
            }
            if ("test.parquet".equals(object) && parquetBytes != null) {
                return parquetBytes;
            }
            return DATA;
        }
    }

    public static State reset() {
        State state = new State();
        CURRENT = state;
        return state;
    }

    private URI uri;
    private State state;

    private static byte[] parquetBytes() {
        ByteBuffer file = ByteBuffer.allocate(PARQUET_LENGTH).order(ByteOrder.LITTLE_ENDIAN);
        file.put("PAR1".getBytes(StandardCharsets.US_ASCII));
        file.put(FOOTER_OFFSET, (byte) 42);
        file.put(FOOTER_OFFSET + FOOTER_LENGTH - 1, (byte) 43);
        file.position(FOOTER_OFFSET + FOOTER_LENGTH);
        file.putInt(FOOTER_LENGTH);
        file.put("PAR1".getBytes(StandardCharsets.US_ASCII));
        return file.array();
    }

    @Override
    public void initialize(URI name, Configuration conf) throws IOException {
        state = CURRENT;
        super.initialize(URI.create("file:///"), conf);
        uri = URI.create("oss://" + name.getAuthority());
    }

    @Override
    public URI getUri() {
        return uri;
    }

    @Override
    public Path makeQualified(Path path) {
        return path.makeQualified(uri, new Path("/"));
    }

    public Store getStore() {
        return "fallback".equals(uri.getAuthority()) ? null : new Store(state);
    }

    public static final class Store {
        private final State state;

        Store(State state) {
            this.state = state;
        }

        public InputStream retrieve(String object, long first, long last) throws IOException {
            int active = state.activeRanges.incrementAndGet();
            state.maxConcurrentRanges.accumulateAndGet(active, Math::max);
            try {
                state.rangeCalls.incrementAndGet();
                state.key = object;
                state.start = first;
                state.end = last;
                CountDownLatch barrier = state.concurrencyBarrier;
                if (barrier != null) {
                    barrier.countDown();
                    try {
                        if (!barrier.await(5, TimeUnit.SECONDS)) {
                            throw new IOException("Timed out waiting for concurrent OSS workers");
                        }
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        throw new IOException("Interrupted waiting for concurrency barrier", e);
                    }
                }
                if ("read-error".equals(object)) {
                    throw new IOException("OSS read failure");
                }
                if ("partial".equals(object) && first > 0) {
                    return null;
                }
                byte[] data = state.bytes(object);
                if (first < 0 || first >= data.length || last >= data.length || last < first) {
                    return new ByteArrayInputStream(new byte[0]);
                }
                return new ByteArrayInputStream(data, (int) first, (int) (last - first + 1));
            } finally {
                state.activeRanges.decrementAndGet();
            }
        }
    }

    @Override
    public FileStatus getFileStatus(Path path) {
        state.statusCalls.incrementAndGet();
        return new FileStatus(state.bytes(path.getName()).length, false, 1, 128, 42, path);
    }

    @Override
    public FSDataInputStream open(Path path, int bufferSize) {
        state.openCalls.incrementAndGet();
        byte[] data = state.bytes(path.getName());
        return new FSDataInputStream(new FSInputStream() {
            private int pos;

            @Override
            public void seek(long offset) {
                pos = (int) offset;
            }

            @Override
            public long getPos() {
                return pos;
            }

            @Override
            public boolean seekToNewSource(long targetPos) {
                return false;
            }

            @Override
            public int read() {
                return pos < data.length ? data[pos++] & 0xff : -1;
            }
        });
    }
}
