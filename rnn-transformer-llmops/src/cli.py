import argparse
from pathlib import Path
from src.experiment import run, generate


def main():
    parser = argparse.ArgumentParser(description='RNN / GRU / causal Transformer comparison')
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    train.add_argument('--model', choices=['rnn', 'gru', 'transformer', 'all'], default='all')
    train.add_argument('--data', default='data/sample.txt')
    train.add_argument('--steps', type=int, default=40)
    train.add_argument('--context', type=int, default=16)
    train.add_argument('--output', default='runs')
    gen = sub.add_parser('generate')
    gen.add_argument('--model', choices=['rnn', 'gru', 'transformer'], required=True)
    gen.add_argument('--prompt', default='Model validation')
    gen.add_argument('--tokens', type=int, default=80)
    gen.add_argument('--output', default='runs')
    args = parser.parse_args()
    if args.command == 'train':
        text = Path(args.data).read_text(encoding='utf-8')
        kinds = ['rnn', 'gru', 'transformer'] if args.model == 'all' else [args.model]
        for kind in kinds:
            print(run(text, kind, args.output, args.steps, args.context), flush=True)
    else:
        print(generate(args.prompt, args.model, args.output, args.tokens))


if __name__ == '__main__':
    main()
