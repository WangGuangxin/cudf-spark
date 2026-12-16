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

package com.nvidia.spark.rapids.io.async

import java.util.concurrent.{Executors, ExecutorService, ScheduledExecutorService, ThreadPoolExecutor, TimeUnit}

import scala.collection.mutable
import scala.util.control.NonFatal

import com.nvidia.spark.rapids.{GpuSemaphore, SemaphoreLoad}

import org.apache.spark.internal.Logging

/**
 * Adapt the scan pool to shuffle demand and GPU pressure. Shuffle pools are observed only.
 * Their configured limits allow compression, merging and deserialization to run concurrently
 * even when the JVM uses more CPU than the number of Spark task slots. Existing byte limits
 * and GPU admission remain authoritative.
 */
private[rapids] class ExecutorIoPipeline extends Logging {
  private val intervalMillis = 20L
  private val samplesPerWindow = 5
  private val pools = mutable.LinkedHashMap.empty[String, Pool]
  @volatile private var timer: Option[ScheduledExecutorService] = None

  private[rapids] def isRunning: Boolean = timer.isDefined
  private var changes = 0L
  private var transfers = 0L
  private var windows = 0L
  private var window = new IoPressureWindow

  private class Pool(val name: String, val executor: ThreadPoolExecutor) {
    val limit: Int = executor.getMaximumPoolSize
    val input: Boolean = name == "scan" || name == "reader"
    // Model each pool's demand when sizing the scan pool. The calculated shuffle shares
    // never become thread limits.
    var share: Int = limit
    private var completed = executor.getCompletedTaskCount
    private var peak = 0
    private val history = new IoDemandHistory

    def sample(): Unit = {
      val outstanding = executor.getActiveCount.toLong + executor.getQueue.size()
      peak = peak.max(outstanding.min(limit).toInt)
    }

    def finishWindow(): IoDemand = {
      // Completions reveal bursts that drained entirely between samples. Retain their
      // workers, but only grow on observed outstanding work.
      val count = executor.getCompletedTaskCount
      val busy = (count - completed).min(share).toInt
      completed = count
      val demand = history.record(peak.max(busy))
      peak = 0
      IoDemand(demand, share, limit, input)
    }

    def resizeScan(size: Int): Unit = {
      if (name == "scan" && executor.getCorePoolSize != size) {
        // Reducing only the core size leaves cached scan workers polling the queue until
        // their keep-alive expires. Lower the maximum too, so excess workers retire after
        // their current operation. Always keep core <= maximum, including during restore.
        if (size > executor.getMaximumPoolSize) {
          executor.setMaximumPoolSize(size)
        }
        executor.setCorePoolSize(size)
        if (size < executor.getMaximumPoolSize) {
          executor.setMaximumPoolSize(size)
        }
        changes += 1
      }
    }
  }

  // Shuffle pools can start before the executor plugin. Scan pools are created lazily.
  def register(name: String, service: ExecutorService): Unit = synchronized {
    service match {
      case pool: ThreadPoolExecutor if pool.getCorePoolSize == pool.getMaximumPoolSize &&
          !pools.get(name).exists(_.executor eq pool) =>
        pools.get(name).filterNot(_.executor.isShutdown).foreach(p => p.resizeScan(p.limit))
        pools.update(name, new Pool(name, pool))
      case _ =>
    }
  }

  def start(cores: Int): Unit = synchronized {
    if (timer.isEmpty) {
      val scheduler = Executors.newSingleThreadScheduledExecutor((work: Runnable) => {
        val thread = new Thread(work, "rapids-io-pipeline")
        thread.setDaemon(true)
        thread
      })
      timer = Some(scheduler)
      changes = 0L
      transfers = 0L
      windows = 0L
      scheduler.scheduleWithFixedDelay(new Runnable {
        override def run(): Unit = try {
          val load = GpuSemaphore.sampleLoad()
          rebalance(scheduler, cores, load)
        } catch {
          case NonFatal(e) => logWarning("Could not rebalance I/O workers", e)
        }
      }, 0L, intervalMillis, TimeUnit.MILLISECONDS)
    }
  }

  // First share workers fairly. Preserve the placement of unused workers between bursts.
  private[rapids] def allocate(cores: Int, pools: Array[IoDemand]): Array[Int] = {
    val slots = Array.fill(pools.length)(1)
    var remaining = cores - slots.length
    def distribute(target: IoDemand => Int): Unit = {
      var advanced = true
      while (remaining > 0 && advanced) {
        advanced = false
        slots.indices.foreach { i =>
          val pool = pools(i)
          if (remaining > 0 && slots(i) < target(pool) && slots(i) < pool.limit) {
            slots(i) += 1
            remaining -= 1
            advanced = true
          }
        }
      }
    }
    distribute(_.work)
    distribute(_.current)
    distribute(_.limit)
    slots
  }

  // Keep one input worker per GPU holder where possible, and lend at most half of the
  // surplus (rounded up) to backlogged outputs. Never take capacity just to leave it idle.
  private[rapids] def prioritizeOutputs(slots: Array[Int], pools: Array[IoDemand],
      holders: Int): Boolean = {
    var changed = false
    if (holders > 0) {
      val outputs = slots.indices.filter(i => !pools(i).input)
      slots.indices.filter(i => pools(i).input).foreach { i =>
        val reserve = holders + (slots(i) - holders).max(0) / 2
        var advanced = true
        while (slots(i) > reserve && advanced) {
          advanced = false
          outputs.foreach { j =>
            if (slots(i) > reserve && slots(j) < pools(j).work.min(pools(j).limit)) {
              slots(i) -= 1
              slots(j) += 1
              changed = true
              advanced = true
            }
          }
        }
      }
    }
    changed
  }

  private def rebalance(owner: ScheduledExecutorService, cores: Int,
      load: Option[SemaphoreLoad]): Unit = synchronized {
    if (timer.contains(owner)) {
      window.sample(load)
      pools.valuesIterator.filterNot(_.executor.isShutdown).foreach(_.sample())
      if (window.samples >= samplesPerWindow) {
        windows += 1
        val holders = window.finish()
        val active = pools.valuesIterator.filterNot(_.executor.isShutdown).toArray
        val demand = active.map(_.finishWindow())
        val sizes = allocate(cores, demand)
        if (prioritizeOutputs(sizes, demand, holders)) {
          transfers += 1
        }
        active.indices.foreach { i =>
          val pool = active(i)
          pool.share = sizes(i)
          pool.resizeScan(pool.share)
        }
      }
    }
  }

  def stop(): Unit = synchronized {
    timer.foreach { scheduler =>
      scheduler.shutdownNow()
      pools.valuesIterator.filterNot(_.executor.isShutdown).foreach(p => p.resizeScan(p.limit))
      logInfo(s"Executor I/O pipeline made $changes scan worker adjustments, " +
        s"GPU pressure changed allocation in $transfers of $windows windows")
      window = new IoPressureWindow
      pools.keysIterator.toList.foreach { name =>
        pools.update(name, new Pool(name, pools(name).executor))
      }
    }
    timer = None
    pools.keysIterator.filter(name => pools(name).executor.isShutdown).toList.foreach(pools.remove)
  }
}

// Keep peaks across short alternating scan and shuffle stages. Each observation covers
// 100 ms, so a pool that stops receiving work gives up its claim in about half a second.
private[rapids] class IoDemandHistory {
  private val recent = new Array[Int](5)
  private var next = 0

  def record(value: Int): Int = {
    recent(next) = value
    next = (next + 1) % recent.length
    recent.max
  }
}

// Require repeated observations of at least one full wave waiting for GPU admission.
// A missed sample never counts as backpressure.
private[rapids] class IoPressureWindow {
  private val history = new IoDemandHistory
  var samples = 0
  private var congested = 0
  private var holders = 0

  def sample(load: Option[SemaphoreLoad]): Unit = {
    samples += 1
    load.foreach { s =>
      if (s.holders > 0 && s.waiting >= s.holders) {
        congested += 1
        holders = holders.max(s.holders.toInt)
      }
    }
  }

  def finish(): Int = {
    val limit = history.record(if (congested >= 2) holders else 0)
    samples = 0
    congested = 0
    holders = 0
    limit
  }
}

private[rapids] case class IoDemand(work: Int, current: Int, limit: Int, input: Boolean)

object ExecutorIoPipeline extends ExecutorIoPipeline
