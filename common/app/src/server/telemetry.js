
const config = require('./config');

const REQUIRED_FEATURES = [
    'cpu_utilization_pct',
    'memory_usage_mb',
    'active_connections',
    'event_loop_lag_ms',
    'rolling_avg_cpu_5s',
    'req_per_sec',
    'rolling_avg_latency_5s',
    'p95_latency_5s',
    'p99_latency_5s'
];

function createTelemetryHandler(getTelemetrySnapshot) {

    return function telemetryHandler(req, res) {

        try {

            const snapshot = getTelemetrySnapshot();

            if (!snapshot || !snapshot.features) {

                return res.status(503).json({
                    healthy: false,
                    error: 'Telemetry not ready'
                });
            }

            for (const feature of REQUIRED_FEATURES) {

                const value = snapshot.features[feature];

                if (
                    typeof value !== 'number' ||
                    !Number.isFinite(value) ||
                    value < 0
                ) {

                    return res.status(503).json({
                        healthy: false,
                        error: `Invalid telemetry: ${feature}`
                    });
                }
            }

            if (
                !Number.isFinite(
                    snapshot.resource_sample_timestamp_ms
                )
            ) {

                return res.status(503).json({
                    healthy: false,
                    error: 'Resource timestamp unavailable'
                });
            }

            return res.json({

                instance_id: config.instanceId,

                healthy: true,

                snapshot_timestamp_ms: Date.now(),

                resource_sample_timestamp_ms:
                    snapshot.resource_sample_timestamp_ms,

                features: snapshot.features
            });

        } catch (error) {

            console.error(
                '[telemetry]',
                error.message
            );

            return res.status(503).json({

                healthy: false,

                error: 'Telemetry unavailable'
            });
        }
    };
}

module.exports = createTelemetryHandler;
