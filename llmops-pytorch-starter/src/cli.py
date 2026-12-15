import argparse
from pathlib import Path

from src.pipeline import generate, train


def main():
    parser = argparse.ArgumentParser(description='Local PyTorch GenAI + LLMOps starter')
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    training.add_argument('--data', default='data/sample.txt')
    training.add_argument('--output', default='artifacts')
    training.add_argument('--epochs', type=int, default=40)
    training.add_argument('--seq-len', type=int, default=32)
    inference = commands.add_parser('generate')
    inference.add_argument('--prompt', default='Model validation')
    inference.add_argument('--output', default='artifacts')
    inference.add_argument('--tokens', type=int, default=80)
    inference.add_argument('--temperature', type=float, default=0.8)
    args = parser.parse_args()
    if args.command == 'train':
        result = train(Path(args.data).read_text(encoding='utf-8'), args.output, args.epochs, args.seq_len)
        print(result)
    else:
        print(generate(args.prompt, args.output, args.tokens, args.temperature))


if __name__ == '__main__':
    main()
