/**
 * Exp_03 - Steady Load, Endpoint M1 (POST /api/orders), Isolated
 * Users   : 50 (constant)
 * Duration: 10 minutes
 * Pattern : Steady
 */

import http from 'k6/http';
import { sleep, check } from 'k6';
import { BASE_URL, baseHeaders } from './config.js';

export const options = {
  vus: 50,
  duration: '10m',

  thresholds: {
    http_req_duration: ['p(95)<800'],
    http_req_failed:   ['rate<0.01'],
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
    experimentId: 'Exp-03',
    pattern: 'steady',
    workload: 'isolated',
    group: 'medium',
  });

  const res = http.post(`${BASE_URL}/api/orders`, payload, { headers });

  check(res, {
    'status is 201':          (r) => r.status === 201,
    'response time < 800 ms': (r) => r.timings.duration < 800,
  });

  sleep(1);
}
