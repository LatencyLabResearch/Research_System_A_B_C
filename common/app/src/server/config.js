require('dotenv').config();

/**
 * Single source of truth for runtime configuration.
 * Every value can be overridden via environment variables (set in docker-compose).
 */
module.exports = {
  port: parseInt(process.env.PORT, 10) || 3001,
  instanceId: process.env.INSTANCE_ID || 'instance-1',
  logDir: process.env.LOG_DIR || './logging/raw',
  env: process.env.NODE_ENV || 'development',

  // Must match the CPU limit (`cpus:`) given to this container in docker-compose,
  // otherwise cpu_utilization_pct is mis-scaled in the ML dataset.
  allocatedCores: parseFloat(process.env.ALLOCATED_CORES) || 1,

  db: {
    host: process.env.DB_HOST || 'localhost',
    port: parseInt(process.env.DB_PORT, 10) || 5432,
    name: process.env.DB_NAME || 'research',
    user: process.env.DB_USER || 'postgres',
    password: process.env.DB_PASSWORD || 'postgres',
    poolSize: parseInt(process.env.DB_POOL_SIZE, 10) || 10,
  },
};
