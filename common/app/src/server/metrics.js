const pidusage = require('pidusage');
const config = require('./config');

/**
 * Shared resource sampler.
 *
 * ONE sampler feeds both the per-request CSV metrics (metricsCollector.js)
 * and the /metrics endpoint the autoscaler polls, so the autoscaler always
 * reacts to exactly the same CPU number that is written to the dataset.
 *
 * pidusage reports CPU as % of ONE core. Dividing by allocatedCores rescales it
 * to % of the CPU budget Docker actually grants this container (e.g. 0.5 cores).
 */
const SAMPLE_INTERVAL_MS = 1000;
const SCALE_FACTOR = 1 / config.allocatedCores;

const state = {
  cpu: 0,          // % of allocated CPU budget (0-100)
  memoryMB: 0,     // resident set size in MB
  eventLoopLagMs: 0,
};

const listeners = [];

async function sample() {
  try {
    const stats = await pidusage(process.pid);
    state.cpu = +Math.min(stats.cpu * SCALE_FACTOR, 100).toFixed(2);
    state.memoryMB = +(stats.memory / 1_048_576).toFixed(2);

    const start = process.hrtime.bigint();
    setImmediate(() => {
      state.eventLoopLagMs = +(Number(process.hrtime.bigint() - start) / 1e6).toFixed(2);
    });

    for (const fn of listeners) fn({ ...state });
  } catch (err) {
    console.error('[metrics] sampler error:', err.message);
  }
}

sample();
setInterval(sample, SAMPLE_INTERVAL_MS).unref();

module.exports = {
  /** Latest snapshot: { cpu, memoryMB, eventLoopLagMs } */
  getSnapshot: () => ({ ...state }),
  /** Register a callback fired after every sample. */
  onSample: (fn) => listeners.push(fn),
};
