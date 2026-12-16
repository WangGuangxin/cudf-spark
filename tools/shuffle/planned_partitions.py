#
# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Stateless Spark 3.5 driver experiment for a dedicated serial GPU session.

Use only for read-only SQL whose result is independent of partition IDs and order.
The action must run inside the context. No additional Spark job is submitted.
"""

from contextlib import contextmanager
import logging

_INITIAL = "spark.sql.adaptive.coalescePartitions.initialPartitionNum"


@contextmanager
def planned_query(spark, sql):
    """Yield a DataFrame and its requested initial partition count for this action only."""
    conf = spark.conf
    original = conf.get(_INITIAL, None)
    ceiling = int(original or conf.get("spark.sql.shuffle.partitions"))
    frame = spark.sql(sql)
    try:
        planner = spark.sparkContext._jvm.org.apache.spark.sql.rapids.tools.PlannedPartitions
        initial = planner.initial(frame._jdf, ceiling)
    except Exception:
        logging.getLogger(__name__).warning("Skipping shuffle sizing", exc_info=True)
        initial = ceiling
    if initial == ceiling:
        yield frame, ceiling
        return
    conf.set(_INITIAL, str(initial))
    try:
        yield frame, initial
    finally:
        if original is None:
            conf.unset(_INITIAL)
        else:
            conf.set(_INITIAL, original)
