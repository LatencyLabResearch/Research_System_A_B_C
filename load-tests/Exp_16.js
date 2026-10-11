/**
 * Exp_16 - Burst Load, Endpoint M2 (PATCH /api/orders/:id/status), Isolated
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
  const id = Math.floor(Math.random() * 200) + 1; // 1-200
  const payload = JSON.stringify({ status: 'processing' });
  const headers = baseHeaders({
    experimentId: 'Exp-16',
    pattern: 'burst',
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
    'response time < 3000 ms': (r) => r.timings.duration < 3000,
  });

  sleep(1);
}
