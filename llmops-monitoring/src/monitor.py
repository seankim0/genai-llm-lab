"""Offline, transparent monitoring of model-serving events."""
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def read_events(path):
    events = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    required = {'timestamp', 'model_version', 'latency_ms', 'status_code', 'prompt_length', 'grounded'}
    for event in events:
        if not required.issubset(event):
            raise ValueError(f'Missing event fields: {sorted(required - set(event))}')
        datetime.fromisoformat(event['timestamp'].replace('Z', '+00:00'))
        if event['latency_ms'] < 0 or event['prompt_length'] < 0:
            raise ValueError('Latency and prompt length must be nonnegative')
    return events


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = math.floor(index)
    hi = math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def psi(reference, current, bins=(0, 20, 40, 80, float('inf'))):
    """Population Stability Index using fixed, declared prompt-length bins."""
    if not reference or not current:
        return None
    def proportions(values):
        counts = [sum(bins[i] <= value < bins[i + 1] for value in values) for i in range(len(bins) - 1)]
        return [(count + 0.5) / (len(values) + 0.5 * len(counts)) for count in counts]
    old, new = proportions(reference), proportions(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(old, new))


def summarize(events):
    if not events:
        return {'requests': 0, 'error_rate': None, 'latency_p50_ms': None, 'latency_p95_ms': None,
                'grounding_proxy_rate': None, 'model_versions': {}}
    latencies = [event['latency_ms'] for event in events]
    return {
        'requests': len(events),
        'error_rate': sum(event['status_code'] >= 500 for event in events) / len(events),
        'latency_p50_ms': percentile(latencies, 0.5),
        'latency_p95_ms': percentile(latencies, 0.95),
        'grounding_proxy_rate': sum(event['grounded'] is True for event in events) / len(events),
        'model_versions': dict(Counter(event['model_version'] for event in events)),
    }


def analyze(reference, current, thresholds=None):
    thresholds = thresholds or {'max_error_rate': 0.05, 'max_p95_ms': 500, 'min_grounding_proxy_rate': 0.9, 'max_psi': 0.2}
    baseline = summarize(reference)
    observed = summarize(current)
    drift = psi([event['prompt_length'] for event in reference], [event['prompt_length'] for event in current])
    alerts = []
    if not current:
        alerts.append({'severity': 'warning', 'metric': 'requests', 'message': 'No current events; monitoring is inconclusive.'})
    else:
        checks = [('error_rate', observed['error_rate'], thresholds['max_error_rate'], '>'),
                  ('latency_p95_ms', observed['latency_p95_ms'], thresholds['max_p95_ms'], '>'),
                  ('grounding_proxy_rate', observed['grounding_proxy_rate'], thresholds['min_grounding_proxy_rate'], '<')]
        for name, value, limit, direction in checks:
            if (value > limit if direction == '>' else value < limit):
                alerts.append({'severity': 'warning', 'metric': name, 'observed': value, 'threshold': limit})
        if drift is not None and drift > thresholds['max_psi']:
            alerts.append({'severity': 'warning', 'metric': 'prompt_length_psi', 'observed': drift, 'threshold': thresholds['max_psi']})
    return {'baseline': baseline, 'current': observed, 'prompt_length_psi': drift,
            'thresholds': thresholds, 'alerts': alerts,
            'limitations': ['Grounding flag is synthetic/externally supplied, not measured faithfulness.',
                            'PSI is only for prompt length, not semantic drift.',
                            'Thresholds are illustrative and require validation.',
                            'Small samples produce unstable rates and percentiles.']}


def write_report(report, output):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return path
