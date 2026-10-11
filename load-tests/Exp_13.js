/**
 * Exp_13 - Burst Load, Endpoint L1 (GET /api/users/:id), Isolated
 * Users   : 50 -> 500 sudden spike
 * Duration: 5 minutes
 * Pattern : Burst
 *
 * How the burst is modelled:
 *   Stage 1 (30 s) : hold at 50 VUs  - normal period before the spike
 *   Stage 2 (30 s) : ramp sharply to 500 VUs - the burst itself
 *   Stage 3 (4 min): hold at 500 VUs - sustained high load after spike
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
    http_req_duration: ['p(95)<2000'],
    http_req_failed:   ['rate<0.1'],
  },
};

export default function () {
  const id = Math.floor(Math.random() * 20) + 1; // 1-20
  const headers = baseHeaders({
    experimentId: 'Exp-13',
    pattern: 'burst',
    workload: 'isolated',
    group: 'lightweight',
  });

  const res = http.get(`${BASE_URL}/api/users/${id}`, { headers });

  check(res, {
    'status is 200':          (r) => r.status === 200,
    'response time < 2000 ms': (r) => r.timings.duration < 2000,
  });

  sleep(1);
}
