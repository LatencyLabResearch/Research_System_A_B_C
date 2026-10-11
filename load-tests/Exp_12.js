/**
 * Exp_12 - Peak Load, Endpoint H2 (GET /api/analytics/order-summary), Isolated
 * Users   : 50 -> 300
 * Duration: 10 minutes
 * Pattern : Peak
 */

import http from 'k6/http';
import { sleep, check } from 'k6';
import { BASE_URL, baseHeaders } from './config.js';

export const options = {
  vus: 50,
  // Explicit starting VU count: k6 ramps from `vus` to the first stage target.
  stages: [
    { duration: '10m', target: 300 }, // ramp 50 -> 300
  ],

  thresholds: {
    http_req_duration: ['p(95)<3000'],
    http_req_failed:   ['rate<0.05'],
  },
};

export default function () {
  const headers = baseHeaders({
    experimentId: 'Exp-12',
    pattern: 'peak',
    workload: 'isolated',
    group: 'heavy',
  });

  const res = http.get(`${BASE_URL}/api/analytics/order-summary`, { headers });

  check(res, {
    'status is 200':          (r) => r.status === 200,
    'response time < 3000 ms': (r) => r.timings.duration < 3000,
  });

  sleep(1);
}
