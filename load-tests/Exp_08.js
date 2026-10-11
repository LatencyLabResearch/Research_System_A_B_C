/**
 * Exp_08 - Peak Load, Endpoint L2 (GET /api/orders/:id), Isolated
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
    http_req_duration: ['p(95)<1000'],
    http_req_failed:   ['rate<0.05'],
  },
};

export default function () {
  const id = Math.floor(Math.random() * 200) + 1; // 1-200
  const headers = baseHeaders({
    experimentId: 'Exp-08',
    pattern: 'peak',
    workload: 'isolated',
    group: 'lightweight',
  });

  const res = http.get(`${BASE_URL}/api/orders/${id}`, { headers });

  check(res, {
    'status is 200':          (r) => r.status === 200,
    'response time < 1000 ms': (r) => r.timings.duration < 1000,
  });

  sleep(1);
}
