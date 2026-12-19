const express = require('express');

const lightRoutes = require('../routes/light');
const moderateRoutes = require('../routes/moderate');
const heavyRoutes = require('../routes/heavy');

const metricsCollector = require('../middleware/metricsCollector');
const requestLogger = require('../middleware/requestLogger');
const { getSnapshot } = require('./metrics');
const config = require('./config');

const app = express();

app.use(express.json({ limit: '1mb' }));
app.use(metricsCollector);   // MUST be first — populates req._metrics before any route runs
app.use(requestLogger);

// ── 6 endpoints, all under /api ───────────────────────────────────────────────
// Light    : GET  /api/users/:id
//            GET  /api/orders/:id
// Moderate : POST /api/orders
//            PATCH /api/orders/:id/status
// Heavy    : GET  /api/reports/user-orders
//            GET  /api/analytics/order-summary
app.use('/api', lightRoutes);
app.use('/api', moderateRoutes);
app.use('/api', heavyRoutes);

app.get('/health', (req, res) => {
  res.json({
    status:    'ok',
    instance:  config.instanceId,
    timestamp: new Date().toISOString(),
  });
});

// Polled by the autoscaler (System B). Reports the same CPU value that is logged to CSV.
app.get('/metrics', (req, res) => {
  const { cpu, memoryMB, eventLoopLagMs } = getSnapshot();
  const m = req._metrics;
  res.json({
    cpu,
    mem: memoryMB,
    eventLoopLagMs,
    uptime: process.uptime(),
    serving_features: m ? {
      observed_at_ms: Date.parse(m.timestamp),
      cpu_utilization_pct: m.cpu_utilization_pct,
      memory_usage_mb: m.memory_usage_mb,
      active_connections: m.active_connections,
      event_loop_lag_ms: m.event_loop_lag_ms,
      rolling_avg_cpu_5s: m.rolling_avg_cpu_5s,
      req_per_sec: m.req_per_sec,
      rolling_avg_latency_5s: m.rolling_avg_latency_5s,
      p95_latency_5s: m.p95_latency_5s,
      p99_latency_5s: m.p99_latency_5s,
    } : null,
  });
});

app.use((req, res) => {
  res.status(404).json({ error: 'Endpoint not found' });
});

module.exports = app;
