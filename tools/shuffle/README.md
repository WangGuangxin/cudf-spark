# Plan-based shuffle sizing experiment

This driver tool sizes the initial AQE partition count for one read-only SQL action at a time.
It reads the current unprepared physical plan and configured CPU and GPU resources.
It does not collect training samples, store SQL identifiers or read prior executions.
Spark still chooses the final reducer count.

## Running it

Build with the Spark distribution used by the driver. The tool requires a JDK and
the matching Scala compiler in Spark's jars directory.

```bash
bash tools/shuffle/build.sh
python3 -B -m unittest discover -s tools/shuffle
```

Add `target/shuffle-tools/planned-partitions.jar` to the existing driver class path
and make `tools/shuffle/planned_partitions.py` importable by the driver. No executor
JAR or new plugin setting is needed for this tool. Use a dedicated serial SparkSession.
The SQL configuration is temporarily changed for the duration of the context.
Execute the action before leaving it.

```python
from planned_partitions import planned_query

with planned_query(spark, sql) as (frame, initial_partitions):
    rows = frame.collect()
```

## Limits

- Tested with standalone Spark 3.5.7, one GPU per executor and fixed resource counts.
  Rebuild and validate against the exact Spark version in use. The tool uses Spark internals.
- Use deterministic read-only SQL whose result does not depend on partition IDs or row order.
  Avoid concurrent work on this session, including asynchronous actions.
- The prototype targets filtered, grouped aggregates with a broadcast hash join and file
  scans. Explicit exchanges, unknown plan nodes and missing resource sizes opt out.
  Keep AQE and partition coalescing enabled.
- Estimated input bytes equal file bytes scaled by the fraction of projected schema width.
  The count covers the estimated bytes divided by the GPU target batch size, at least
  one wave of CPU tasks and two waves of GPU tasks. It never exceeds the configured initial
  partition count. The estimate cannot predict join fan-out, compression or key skew.
  Check memory, spill and latency on representative queries before extending its use.
