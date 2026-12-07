import http from 'k6/http';
import exec from 'k6/execution';
import { check, fail, sleep } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';

const topics = [
  'a token bucket', 'a database index', 'a DNS resolver', 'a load balancer',
  'an HTTP cache', 'a circuit breaker', 'an idempotency key', 'a message queue',
];
const prefixes = [
  'Explain', 'Describe', 'Define', 'Give an overview of', 'What is',
  'Help me understand', 'Tell me about', 'Summarize', 'Introduce',
  'Give a brief explanation of', 'Clarify', 'Walk me through',
];
const suffixes = [
  '.', ' in simple terms.', ' for someone new to backend systems.', ' without code.',
  ' at a high level.', ' and its main purpose.', ' using a short everyday example.',
  ' as a quick refresher.', ' for a software engineering interview.',
  ' with a concise definition.', ' for a developer learning distributed systems.',
  ' and why it matters.',
];

function positiveNumber(name, fallback, integer = false) {
  const value = __ENV[name] === undefined ? fallback : Number(__ENV[name]);
  if (!Number.isFinite(value) || value <= 0 || (integer && !Number.isInteger(value))) {
    throw new Error(`${name} must be a positive ${integer ? 'integer' : 'number'}`);
  }
  return value;
}

const iterations = positiveNumber('ITERATIONS', 1000, true);
const vus = positiveNumber('VUS', 10, true);
const p95 = positiveNumber('P95_MS', 1500);
const cycles = iterations / 20;
if (iterations % 20 !== 0 || vus > iterations) {
  throw new Error('ITERATIONS must be a multiple of 20 and at least VUS');
}
if (cycles * 8 > topics.length * prefixes.length * suffixes.length) {
  throw new Error('Too many semantic requests: extend the paraphrase pool or use ITERATIONS <= 2880');
}
const baseUrl = (__ENV.BASE_URL === undefined ? 'http://127.0.0.1:8000' : __ENV.BASE_URL)
  .replace(/\/+$/, '');
const model = __ENV.MODEL === undefined ? 'gpt-4o-mini' : __ENV.MODEL;
if (!/^https?:\/\/[^\s/]+(?:\/[^\s]*)?$/.test(baseUrl) || !model.trim()) {
  throw new Error('BASE_URL must be an HTTP(S) URL and MODEL must not be blank');
}
const headers = { 'Content-Type': 'application/json' };
if (__ENV.STRATA_API_KEY !== undefined) {
  if (!__ENV.STRATA_API_KEY.trim()) throw new Error('STRATA_API_KEY must not be blank');
  headers.Authorization = `Bearer ${__ENV.STRATA_API_KEY}`;
}

const requests = new Counter('strata_requests');
const cacheHits = new Rate('strata_cache_hits');
const semanticHits = new Rate('strata_semantic_hits');
const cacheCounts = new Counter('strata_cache_responses');
const latencies = {
  'L1-HIT': new Trend('strata_l1_ms', true),
  'L2-HIT': new Trend('strata_l2_ms', true),
  MISS: new Trend('strata_miss_ms', true),
};

export const options = {
  scenarios: {
    mixed: {
      executor: 'shared-iterations',
      vus,
      iterations,
      maxDuration: __ENV.MAX_DURATION === undefined ? '2m' : __ENV.MAX_DURATION,
    },
  },
  setupTimeout: '2m',
  summaryTrendStats: ['avg', 'med', 'p(95)', 'max'],
  thresholds: {
    'http_req_duration{phase:measured}': [`p(95)<${p95}`],
    'http_req_failed{phase:measured}': ['rate<0.01'],
    'checks{phase:measured}': ['rate==1'],
    'strata_requests{workload:exact}': [`count==${cycles * 7}`],
    'strata_requests{workload:semantic}': [`count==${cycles * 8}`],
    'strata_requests{workload:unique_multi_turn}': [`count==${cycles * 5}`],
  },
};

function header(response, name) {
  const key = Object.keys(response.headers).find((item) => item.toLowerCase() === name.toLowerCase());
  return key === undefined ? undefined : response.headers[key];
}

function payload(messages, runId) {
  return JSON.stringify({
    model, messages, stream: false, temperature: 0, max_tokens: 64,
    // The standard OpenAI user option isolates cache scope without changing prompt meaning.
    user: `strata-benchmark-${runId}`,
  });
}

function post(messages, runId, tags) {
  return http.post(`${baseUrl}/v1/chat/completions`, payload(messages, runId), {
    headers, timeout: __ENV.REQUEST_TIMEOUT === undefined ? '30s' : __ENV.REQUEST_TIMEOUT,
    tags: { name: 'POST /v1/chat/completions', ...tags },
  });
}

function canonical(index) {
  return `What is ${topics[index]} and how does it work?`;
}

export function setup() {
  const runId = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
  for (let index = 0; index < topics.length; index += 1) {
    const response = post([{ role: 'user', content: canonical(index) }], runId, { phase: 'warmup' });
    if (!check(response, {
      'warmup succeeds': (r) => r.status === 200,
      'warmup has a cache status': (r) => ['L1-HIT', 'L2-HIT', 'MISS']
        .includes(header(r, 'X-Strata-Cache-Status')),
    }, { phase: 'warmup' })) {
      fail(`Warmup failed (HTTP ${response.status}); check readiness, credentials and RPM/TPM quotas`);
    }
  }
  return { runId };
}

export default function (data) {
  const iteration = exec.scenario.iterationInTest;
  const slot = iteration % 20;
  let workload;
  let messages;
  if (slot < 7) {
    workload = 'exact';
    messages = [{ role: 'user', content: canonical(iteration % topics.length) }];
  } else if (slot < 15) {
    workload = 'semantic';
    const index = Math.floor(iteration / 20) * 8 + slot - 7;
    const variant = Math.floor(index / topics.length);
    const prefix = prefixes[variant % prefixes.length];
    const suffix = suffixes[Math.floor(variant / prefixes.length)];
    messages = [{ role: 'user', content: `${prefix} ${topics[index % topics.length]}${suffix}` }];
  } else {
    workload = 'unique_multi_turn';
    messages = [
      { role: 'user', content: 'I need help understanding the delivery status of my order.' },
      { role: 'assistant', content: 'What is the order reference and the latest tracking update?' },
      {
        role: 'user',
        content: `Order ${data.runId}-${iteration} shipped yesterday but tracking has not updated. `
          + 'What should I check before contacting support?',
      },
    ];
  }

  const tags = { phase: 'measured', workload };
  requests.add(1, { workload });
  const response = post(messages, data.runId, tags);
  const status = header(response, 'X-Strata-Cache-Status');
  const rawLatency = header(response, 'X-Strata-Latency-Ms');
  const latency = Number(rawLatency);
  const validLatency = rawLatency !== undefined && rawLatency.trim() !== ''
    && Number.isFinite(latency) && latency >= 0;
  check(response, {
    'HTTP 200': (r) => r.status === 200,
    'valid cache-status header': () => Object.hasOwn(latencies, status),
    'valid latency header': () => validLatency,
    'cache path matches workload': () => {
      if (workload === 'exact') return status === 'L1-HIT';
      if (workload === 'semantic') return status === 'L2-HIT' || status === 'MISS';
      return status === 'MISS';
    },
  }, tags);
  cacheHits.add(response.status === 200 && (status === 'L1-HIT' || status === 'L2-HIT'));
  if (workload === 'semantic') semanticHits.add(response.status === 200 && status === 'L2-HIT');
  cacheCounts.add(1, { cache_status: Object.hasOwn(latencies, status) ? status : 'INVALID' });
  if (validLatency && Object.hasOwn(latencies, status)) latencies[status].add(latency);
  sleep(0.2);
}
