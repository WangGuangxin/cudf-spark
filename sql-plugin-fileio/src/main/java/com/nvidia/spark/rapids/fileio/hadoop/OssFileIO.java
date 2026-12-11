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

import com.nvidia.spark.rapids.jni.fileio.RapidsFileIO;
import com.nvidia.spark.rapids.jni.fileio.RapidsInputFile;
import com.nvidia.spark.rapids.jni.fileio.RapidsOutputFile;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.spark.util.SerializableConfiguration;

import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.List;

/** A per-scheme RapidsFileIO for Hadoop-backed OSS. */
public final class OssFileIO implements RapidsFileIO, AutoCloseable {
    private static final long serialVersionUID = 1L;
    private static final String CACHE_DISABLED = "fs.oss.impl.disable.cache";

    private final SerializableConfiguration hadoopConf;
    private final int copyBufferSize;
    private transient List<FileSystem> ownedFileSystems;
    private transient volatile boolean closed;

    public OssFileIO(Configuration conf) {
        hadoopConf = new SerializableConfiguration(conf);
        copyBufferSize = HadoopInputFile.getCopyBufferSize(conf);
    }

    @Override
    public RapidsInputFile newInputFile(String path) throws IOException {
        return newInputFile(new Path(path));
    }

    @Override
    public RapidsInputFile newInputFile(Path path) throws IOException {
        return openInputFile(path, -1);
    }

    @Override
    public RapidsInputFile newInputFile(String path, long length) throws IOException {
        return newInputFile(new Path(path), length);
    }

    @Override
    public RapidsInputFile newInputFile(Path path, long length) throws IOException {
        if (length < 0) {
            throw new IllegalArgumentException("File length must be non-negative: " + length);
        }
        return openInputFile(path, length);
    }

    private RapidsInputFile openInputFile(Path path, long length) throws IOException {
        Path object = ossPath(path);
        return new OssInputFile(object, fileSystem(object), length, copyBufferSize);
    }

    @Override
    public RapidsOutputFile newOutputFile(String path) throws IOException {
        return newOutputFile(new Path(path));
    }

    @Override
    public RapidsOutputFile newOutputFile(Path path) throws IOException {
        Path object = ossPath(path);
        return new HadoopOutputFile(object, fileSystem(object));
    }

    private static Path ossPath(Path path) {
        URI uri = path.toUri();
        String scheme = uri.getScheme();
        if (!"oss".equalsIgnoreCase(scheme)) {
            throw new IllegalArgumentException("OssFileIO requires an oss:// path");
        }
        return "oss".equals(scheme) ? path
                : new Path(URI.create("oss" + uri.toString().substring(scheme.length())));
    }

    private FileSystem fileSystem(Path path) throws IOException {
        Configuration conf = hadoopConf.value();
        if (conf.getBoolean(CACHE_DISABLED, false)) {
            return openOwnedFileSystem(path, conf);
        }
        checkOpen();
        return path.getFileSystem(conf);
    }

    private synchronized FileSystem openOwnedFileSystem(Path path, Configuration conf)
            throws IOException {
        checkOpen();
        if (ownedFileSystems == null) {
            ownedFileSystems = new ArrayList<>();
        }
        FileSystem fs = path.getFileSystem(conf);
        ownedFileSystems.add(fs);
        return fs;
    }

    private void checkOpen() {
        if (closed) {
            throw new IllegalStateException("OssFileIO is closed");
        }
    }

    @Override
    public synchronized void close() throws IOException {
        closed = true;
        if (ownedFileSystems == null) {
            return;
        }
        IOException first = null;
        for (FileSystem fs : ownedFileSystems) {
            try {
                fs.close();
            } catch (IOException error) {
                if (first == null) {
                    first = error;
                } else {
                    first.addSuppressed(error);
                }
            }
        }
        ownedFileSystems = null;
        if (first != null) {
            throw first;
        }
    }
}
