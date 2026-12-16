import argparse
import json
from src.monitor import analyze, read_events, write_report


def main():
    parser = argparse.ArgumentParser(description='Offline LLMOps monitoring lab')
    parser.add_argument('--baseline', default='data/baseline.jsonl')
    parser.add_argument('--current', default='data/current.jsonl')
    parser.add_argument('--output', default='reports/monitoring.json')
    parser.add_argument('--max-error-rate', type=float, default=0.05)
    parser.add_argument('--max-p95-ms', type=float, default=500)
    parser.add_argument('--min-grounding-rate', type=float, default=0.9)
    parser.add_argument('--max-psi', type=float, default=0.2)
    args = parser.parse_args()
    if not 0 <= args.max_error_rate <= 1 or not 0 <= args.min_grounding_rate <= 1 or args.max_p95_ms <= 0 or args.max_psi < 0:
        parser.error('Invalid monitoring thresholds')
    thresholds = {'max_error_rate': args.max_error_rate, 'max_p95_ms': args.max_p95_ms,
                  'min_grounding_proxy_rate': args.min_grounding_rate, 'max_psi': args.max_psi}
    report = analyze(read_events(args.baseline), read_events(args.current), thresholds)
    write_report(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
