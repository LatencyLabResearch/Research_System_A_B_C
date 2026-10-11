/**
 * Exp_18 - Burst Load, Endpoint H2 (GET /api/analytics/order-summary), Isolated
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
    http_req_duration: ['p(95)<5000'],
    http_req_failed:   ['rate<0.1'],
  },
};

export default function () {
  const headers = baseHeaders({
    experimentId: 'Exp-18',
    pattern: 'burst',
    workload: 'isolated',
    group: 'heavy',
  });

  const res = http.get(`${BASE_URL}/api/analytics/order-summary`, { headers });

  check(res, {
    'status is 200':          (r) => r.status === 200,
    'response time < 5000 ms': (r) => r.timings.duration < 5000,
  });

  sleep(1);
}
