import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models import build_model


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def windows(ids, context):
    if len(ids) <= context:
        raise ValueError('Split is too short for the context length')
    return (torch.stack([ids[i:i + context] for i in range(len(ids) - context)]),
            torch.stack([ids[i + 1:i + context + 1] for i in range(len(ids) - context)]))


def prepare(text, context):
    if len(text) < 3 * (context + 2):
        raise ValueError('Provide more data or reduce context')
    # Build vocabulary only on training data, with UNK reserved for unseen characters.
    a, b = int(len(text) * 0.7), int(len(text) * 0.85)
    splits = [text[:a], text[a:b], text[b:]]
    vocab = {'<UNK>': 0}
    for ch in sorted(set(splits[0])):
        vocab[ch] = len(vocab)
    tensors = [torch.tensor([vocab.get(ch, 0) for ch in split], dtype=torch.long) for split in splits]
    return vocab, [windows(ids, context) for ids in tensors]


def evaluate(model, x, y, batch_size=128):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            logits = model(x[i:i + batch_size])
            targets = y[i:i + batch_size]
            total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction='sum').item()
            count += targets.numel()
    return total / count


def fit(text, architecture='gru', steps=120, eval_every=10, patience=5, context=16,
        hidden_size=64, seed=42, lr=0.003, output='runs', tracker=None):
    if min(steps, eval_every, patience, context, hidden_size) < 1 or lr <= 0:
        raise ValueError('Steps, evaluation interval, patience, context, hidden size and lr must be positive')
    seed_everything(seed)
    vocab, splits = prepare(text, context)
    (tx, ty), (vx, vy), (sx, sy) = splits
    model = build_model(architecture, len(vocab), hidden_size, context)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    best_loss, best_state, best_step, stale = float('inf'), None, 0, 0
    history = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(tx), (min(16, len(tx)),))
        logits = model(tx[idx])
        batch_loss = F.cross_entropy(logits.reshape(-1, len(vocab)), ty[idx].reshape(-1))
        optimizer.zero_grad()
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            val_loss = evaluate(model, vx, vy)
            train_loss = evaluate(model, tx, ty)
            entry = {'step': step, 'train_loss': train_loss, 'validation_loss': val_loss,
                     'validation_perplexity': math.exp(min(val_loss, 80))}
            history.append(entry)
            if tracker is not None:
                tracker(entry)
            if val_loss < best_loss - 1e-6:
                best_loss, best_step, stale = val_loss, step, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
    model.load_state_dict(best_state)
    # The test set is evaluated once, after checkpoint selection using validation data.
    test_loss = evaluate(model, sx, sy)
    metrics = {
        'architecture': architecture, 'seed': seed, 'requested_steps': steps,
        'completed_steps': history[-1]['step'], 'best_step': best_step,
        'best_validation_loss': best_loss, 'best_validation_perplexity': math.exp(min(best_loss, 80)),
        'test_loss': test_loss, 'test_perplexity': math.exp(min(test_loss, 80)),
        'parameters': sum(p.numel() for p in model.parameters()),
        'vocab_size': len(vocab), 'elapsed_seconds': time.perf_counter() - start,
        'data_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest(),
        'history': history,
    }
    dest = Path(output) / architecture / f'seed_{seed}_steps_{steps}'
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), dest / 'model.pt')
    (dest / 'config.json').write_text(json.dumps({'architecture': architecture, 'vocab': vocab, 'hidden_size': hidden_size, 'context': context}, indent=2), encoding='utf-8')
    (dest / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics, dest
