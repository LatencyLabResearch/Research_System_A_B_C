/**
 * Exp_09 - Peak Load, Endpoint M1 (POST /api/orders), Isolated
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
  const payload = JSON.stringify({
    user_id: Math.floor(Math.random() * 20) + 1, // 1-20
    product: `product-${Math.floor(Math.random() * 1000)}`,
    quantity: Math.floor(Math.random() * 10) + 1, // 1-10
    amount: Number((Math.random() * 100 + 1).toFixed(2)), // 1.00-100.99
  });
  const headers = baseHeaders({
    experimentId: 'Exp-09',
    pattern: 'peak',
    workload: 'isolated',
    group: 'medium',
  });

  const res = http.post(`${BASE_URL}/api/orders`, payload, { headers });

  check(res, {
    'status is 201':          (r) => r.status === 201,
    'response time < 1500 ms': (r) => r.timings.duration < 1500,
  });

  sleep(1);
}
