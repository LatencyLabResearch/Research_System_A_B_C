/**
 * Exp_02 - Steady Load, Endpoint L2 (GET /api/orders/:id), Isolated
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
    http_req_duration: ['p(95)<500'],
    http_req_failed:   [{ threshold: 'rate<0.01', abortOnFail: false }],
  },
};

export default function () {
  const id = Math.floor(Math.random() * 200) + 1; // 1-200
  const headers = baseHeaders({
    experimentId: 'Exp-02',
    pattern: 'steady',
    workload: 'isolated',
    group: 'lightweight',
  });
  const params = { headers, timeout: '5s' }; // fail fast instead of hanging

  const res = http.get(`${BASE_URL}/api/orders/${id}`, params);

  check(res, {
    'status is 200':          (r) => r.status === 200,
    'response time < 500 ms': (r) => r.timings.duration < 500,
  });

  sleep(1);
}
