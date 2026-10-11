/**
 * Exp_10 - Peak Load, Endpoint M2 (PATCH /api/orders/:id/status), Isolated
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
    http_req_duration: ['p(95)<1500'],
    http_req_failed:   ['rate<0.05'],
  },
};

export default function () {
  const id = Math.floor(Math.random() * 200) + 1; // 1-1=200
  const payload = JSON.stringify({ status: 'processing' });
  const headers = baseHeaders({
    experimentId: 'Exp-10',
    pattern: 'peak',
    workload: 'isolated',
    group: 'medium',
  });

  const res = http.patch(
    `${BASE_URL}/api/orders/${id}/status`,
    payload,
    { headers }
  );

  check(res, {
    'status is 200':          (r) => r.status === 200,
    'response time < 1500 ms': (r) => r.timings.duration < 1500,
  });

  sleep(1);
}
