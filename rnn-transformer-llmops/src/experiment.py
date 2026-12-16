import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models import build_model


def encode_corpus(text):
    vocab = {ch: i for i, ch in enumerate(sorted(set(text)))}
    return vocab, torch.tensor([vocab[ch] for ch in text], dtype=torch.long)


def make_windows(ids, context):
    if len(ids) <= context:
        raise ValueError('Corpus must contain more characters than context length')
    x = torch.stack([ids[i:i + context] for i in range(len(ids) - context)])
    y = torch.stack([ids[i + 1:i + context + 1] for i in range(len(ids) - context)])
    return x, y


def evaluate(model, x, y, batch_size=64):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb, yb = x[start:start + batch_size], y[start:start + batch_size]
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction='sum')
            total_loss += loss.item()
            total_tokens += yb.numel()
    return total_loss / total_tokens


def run(text, kind, output='runs', steps=40, context=16, seed=42, hidden_size=64):
    if steps < 1 or context < 1:
        raise ValueError('steps and context must be positive')
    random.seed(seed)
    torch.manual_seed(seed)
    # Split raw text before building windows to avoid overlapping train/validation windows.
    split = int(len(text) * 0.8)
    train_text, val_text = text[:split], text[split:]
    if len(train_text) <= context or len(val_text) <= context:
        raise ValueError('Corpus is too short for an 80/20 split at this context length')
    vocab, _ = encode_corpus(text)
    train_ids = torch.tensor([vocab[c] for c in train_text], dtype=torch.long)
    val_ids = torch.tensor([vocab[c] for c in val_text], dtype=torch.long)
    x_train, y_train = make_windows(train_ids, context)
    x_val, y_val = make_windows(val_ids, context)
    model = build_model(kind, len(vocab), hidden_size, context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        indices = torch.randint(len(x_train), (min(16, len(x_train)),))
        logits = model(x_train[indices])
        loss = F.cross_entropy(logits.reshape(-1, len(vocab)), y_train[indices].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append({'step': step, 'train_batch_loss': round(loss.item(), 6)})
    val_loss = evaluate(model, x_val, y_val)
    train_loss = evaluate(model, x_train, y_train)
    metrics = {
        'architecture': kind, 'seed': seed, 'steps': steps, 'context': context,
        'vocab_size': len(vocab), 'parameters': sum(p.numel() for p in model.parameters()),
        'train_loss': round(train_loss, 6), 'validation_loss': round(val_loss, 6),
        'validation_perplexity': round(math.exp(min(val_loss, 80)), 6),
        'elapsed_seconds': round(time.perf_counter() - started, 3),
        'split': 'first 80% train / last 20% validation',
        'history': history,
    }
    path = Path(output) / kind
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / 'model.pt')
    (path / 'config.json').write_text(json.dumps({'vocab': vocab, 'hidden_size': hidden_size, 'context': context, 'architecture': kind}, indent=2), encoding='utf-8')
    (path / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return {k: v for k, v in metrics.items() if k != 'history'}


@torch.no_grad()
def generate(prompt, kind, output='runs', new_tokens=80, temperature=0.8, seed=42):
    if not prompt or new_tokens < 0 or temperature <= 0:
        raise ValueError('Prompt must be nonempty, tokens nonnegative, and temperature positive')
    path = Path(output) / kind
    config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    vocab = config['vocab']
    unknown = set(prompt) - set(vocab)
    if unknown:
        raise ValueError(f'Unknown prompt characters: {sorted(unknown)}')
    model = build_model(kind, len(vocab), config['hidden_size'], config['context'])
    model.load_state_dict(torch.load(path / 'model.pt', map_location='cpu', weights_only=True))
    model.eval()
    torch.manual_seed(seed)
    inverse = {i: ch for ch, i in vocab.items()}
    tokens = [vocab[ch] for ch in prompt]
    for _ in range(new_tokens):
        window = tokens[-config['context']:]
        logits = model(torch.tensor([window]))[0, -1] / temperature
        next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
        tokens.append(next_id)
    return ''.join(inverse[i] for i in tokens)
