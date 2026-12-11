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

package org.apache.hadoop.fs.aliyun.oss;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FSDataInputStream;
import org.apache.hadoop.fs.FSDataOutputStream;
import org.apache.hadoop.fs.FSInputStream;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.LocalFileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.fs.permission.FsPermission;
import org.apache.hadoop.util.Progressable;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/** An in-memory fixture exposing the ADB connector's ranged-read API. */
public final class AdbSparkOSSFileSystem extends LocalFileSystem {
    private static final byte[] DATA = "0123456789".getBytes(StandardCharsets.US_ASCII);
    public static final int FOOTER_LENGTH = 20 * 1024;
    public static final int FOOTER_OFFSET = 12;
    public static final int PARQUET_LENGTH = FOOTER_OFFSET + FOOTER_LENGTH + 8;
    private static final byte[] PARQUET = parquetBytes();
    private static final ThreadLocal<State> CURRENT = new ThreadLocal<>();

    public static final class State {
        public int statusCalls;
        public int openCalls;
        public int rangeCalls;
        public int closeCalls;
        public String key;
        public long start;
        public long end;
        public Path outputPath;
        public boolean overwrite;
        public ByteArrayOutputStream written;
        public byte[] icebergParquet;

        private byte[] bytes(String object) {
            if ("large-footer.parquet".equals(object)) {
                return PARQUET;
            }
            return "iceberg.parquet".equals(object) ? icebergParquet : DATA;
        }
    }

    public static State reset() {
        State state = new State();
        CURRENT.set(state);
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
        if (!conf.getBoolean("fs.oss.test.job.config", false)) {
            throw new IOException("Missing Hadoop job configuration");
        }
        state = CURRENT.get();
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
            state.rangeCalls++;
            state.key = object;
            state.start = first;
            state.end = last;
            if ("read-error".equals(object)) {
                throw new IOException("OSS read failure");
            }
            if ("partial".equals(object) && first > 0) {
                return null;
            }
            byte[] data = state.bytes(object);
            return new ByteArrayInputStream(data, (int) first, (int) (last - first + 1));
        }
    }

    @Override
    public FileStatus getFileStatus(Path path) {
        state.statusCalls++;
        return new FileStatus(state.bytes(path.getName()).length, false, 1, 128, 42, path);
    }

    @Override
    public FSDataInputStream open(Path path, int bufferSize) {
        state.openCalls++;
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
                return pos < data.length ? data[pos++] : -1;
            }
        });
    }

    @Override
    public FSDataOutputStream create(Path path, FsPermission permission, boolean replace,
            int bufferSize, short replication, long blockSize, Progressable progress) {
        state.outputPath = path;
        state.overwrite = replace;
        state.written = new ByteArrayOutputStream();
        return new FSDataOutputStream(state.written, null);
    }

    @Override
    public void close() throws IOException {
        state.closeCalls++;
        super.close();
    }
}
