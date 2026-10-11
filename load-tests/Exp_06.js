/**
 * Exp_06 - Steady Load, Endpoint H2 (GET /api/analytics/order-summary), Isolated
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
    http_req_duration: ['p(95)<2000'],
    http_req_failed:   ['rate<0.01'],
  },
};

export default function () {
  const headers = baseHeaders({
    experimentId: 'Exp-06',
    pattern: 'steady',
    workload: 'isolated',
    group: 'heavy',
  });

  const res = http.get(`${BASE_URL}/api/analytics/order-summary`, { headers });

  check(res, {
    'status is 200':          (r) => r.status === 200,
    'response time < 2000 ms': (r) => r.timings.duration < 2000,
  });

  sleep(1);
}
