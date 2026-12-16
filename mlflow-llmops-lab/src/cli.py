import argparse
import json
from pathlib import Path

from src.training import fit


def main():
    parser = argparse.ArgumentParser(description='PyTorch + MLflow experiment tracking lab')
    parser.add_argument('--data', default='data/sample.txt')
    parser.add_argument('--model', choices=['rnn', 'gru', 'transformer', 'all'], default='all')
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--eval-every', type=int, default=10)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--context', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='runs')
    parser.add_argument('--tracking-uri', default='sqlite:///mlflow.db')
    parser.add_argument('--experiment', default='pytorch-llmops-comparison')
    parser.add_argument('--no-mlflow', action='store_true', help='Train offline without MLflow')
    args = parser.parse_args()
    text = Path(args.data).read_text(encoding='utf-8')
    kinds = ['rnn', 'gru', 'transformer'] if args.model == 'all' else [args.model]
    if not args.no_mlflow:
        import mlflow
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(args.experiment)
    for kind in kinds:
        if args.no_mlflow:
            metrics, path = fit(text, kind, args.steps, args.eval_every, args.patience,
                                args.context, seed=args.seed, output=args.output)
        else:
            with mlflow.start_run(run_name=f'{kind}-steps{args.steps}-seed{args.seed}'):
                mlflow.log_params({'architecture': kind, 'steps': args.steps,
                                   'eval_every': args.eval_every, 'patience': args.patience,
                                   'context': args.context, 'seed': args.seed,
                                   'learning_rate': 0.003, 'split': '70/15/15 contiguous'})
                metrics, path = fit(text, kind, args.steps, args.eval_every, args.patience,
                                    args.context, seed=args.seed, output=args.output,
                                    tracker=lambda row: mlflow.log_metrics({k: v for k, v in row.items() if k != 'step'}, step=row['step']))
                mlflow.log_metrics({k: float(metrics[k]) for k in ('best_validation_loss', 'best_validation_perplexity', 'test_loss', 'test_perplexity', 'parameters', 'best_step', 'completed_steps')})
                mlflow.set_tag('data_sha256', metrics['data_sha256'])
                mlflow.log_artifacts(str(path), artifact_path='checkpoint')
        print(json.dumps({k: v for k, v in metrics.items() if k != 'history'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
