#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

if (( $# == 0 )); then
  cat >&2 <<'USAGE'
Usage: submit.sh [spark-submit options] application [application arguments]
Set SPARK_HOME, SHS_LOG_DIR, and RAPIDS_BENCH_CUDA_WAIT_LIBRARY. Put the wait
library at the same absolute path on each executor host. Build it with
cc -shared -fPIC -O2 -I "$CUDA_HOME/include" blocking-cuda-sync.c -ldl -o blocking-cuda-sync.so

For the RAM-backed comparison, set SPARK_LOCAL_DIRS to a worker-specific
directory on tmpfs before starting each worker. The measured configuration
used two GPU workers, 16 task slots and 20 physical CPU cores per worker,
and a 224 GiB worker memory limit. Use identical SQL and AQE settings across
runs and verify outputs over the complete query stream.
USAGE
  exit 2
fi

: "${SPARK_HOME:?Specify the Spark distribution}"
: "${SHS_LOG_DIR:?Specify the shared Spark History Server event log directory}"
: "${RAPIDS_BENCH_CUDA_WAIT_LIBRARY:?Specify the executor CUDA wait library}"
[[ "$SHS_LOG_DIR" = /* && "$RAPIDS_BENCH_CUDA_WAIT_LIBRARY" = /* ]]

exec "$SPARK_HOME/bin/spark-submit" \
  --conf spark.eventLog.enabled=true \
  --conf "spark.eventLog.dir=file://$SHS_LOG_DIR" \
  --conf "spark.executorEnv.LD_PRELOAD=$RAPIDS_BENCH_CUDA_WAIT_LIBRARY" \
  --conf spark.executor.cores=16 \
  --conf spark.executor.memory=20g \
  --conf spark.executor.memoryOverhead=48g \
  --conf spark.executor.resource.gpu.amount=1 \
  --conf spark.task.resource.gpu.amount=0.0625 \
  --conf spark.rapids.sql.concurrentGpuTasks=3 \
  --conf spark.rapids.memory.pinnedPool.size=24g \
  --conf spark.rapids.memory.host.spillStorageSize=48g \
  --conf spark.rapids.shuffle.kudo.serializer.write.mode=GPU \
  --conf spark.shuffle.compress=false \
  --conf spark.rapids.sql.format.parquet.deferredNested.enabled=true \
  --conf spark.rapids.sql.format.parquet.cachedSingletonLayout.enabled=true \
  --conf spark.rapids.sql.runtime.deferredStringGather.enabled=true \
  "$@"
