/**
 * Exp_04 - Steady Load, Endpoint M2 (PATCH /api/orders/:id/status), Isolated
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
  const id = Math.floor(Math.random() * 200) + 1; // 1-200
  const payload = JSON.stringify({ status: 'processing' });
  const headers = baseHeaders({
    experimentId: 'Exp-04',
    pattern: 'steady',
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
    'response time < 800 ms': (r) => r.timings.duration < 800,
  });

  sleep(1);
}
