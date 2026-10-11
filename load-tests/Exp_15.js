/**
 * Exp_15 - Burst Load, Endpoint M1 (POST /api/orders), Isolated
 * Users   : 50 -> 500 sudden spike
 * Duration: 5 minutes
 * Pattern : Burst
 */

import http from 'k6/http';
import { sleep, check } from 'k6';
import { BASE_URL, baseHeaders } from './config.js';

export const options = {
  vus: 50,
  stages: [
    { duration: '30s', target: 50  }, // baseline
    { duration: '30s', target: 500 }, // burst spike
    { duration: '4m',  target: 500 }, // sustain
  ],

  thresholds: {
    http_req_duration: ['p(95)<3000'],
    http_req_failed:   ['rate<0.1'],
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
    experimentId: 'Exp-15',
    pattern: 'burst',
    workload: 'isolated',
    group: 'medium',
  });

  const res = http.post(`${BASE_URL}/api/orders`, payload, { headers });

  check(res, {
    'status is 201':          (r) => r.status === 201,
    'response time < 3000 ms': (r) => r.timings.duration < 3000,
  });

  sleep(1);
}
