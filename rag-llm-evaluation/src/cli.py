import argparse
import json
from src.rag import Retriever, answer
from src.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description='Offline RAG retrieval and evaluation lab')
    commands = parser.add_subparsers(dest='command', required=True)
    ask = commands.add_parser('ask')
    ask.add_argument('--question', required=True)
    check = commands.add_parser('evaluate')
    check.add_argument('--dataset', default='data/eval.jsonl')
    check.add_argument('--output', default='results/evaluation.json')
    for command in (ask, check):
        command.add_argument('--docs', default='data/docs')
        command.add_argument('--top-k', type=int, default=2)
        command.add_argument('--threshold', type=float, default=0.12)
    args = parser.parse_args()
    if args.top_k < 1 or not 0 <= args.threshold <= 1:
        parser.error('top-k must be positive and threshold must be between 0 and 1')
    if args.command == 'ask':
        print(json.dumps(answer(Retriever(args.docs), args.question, args.top_k, args.threshold), indent=2))
    else:
        print(json.dumps(evaluate(args.docs, args.dataset, args.output, args.top_k, args.threshold)['summary'], indent=2))


if __name__ == '__main__':
    main()
