import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from src.model import TinyLanguageModel


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)


def make_vocab(text):
    chars = sorted(set(text))
    return {char: index for index, char in enumerate(chars)}


def train(text, output_dir='artifacts', epochs=40, seq_len=32, hidden_size=64, seed=42):
    if len(text) < 3:
        raise ValueError('Training text must contain at least 3 characters.')
    if epochs < 1 or seq_len < 1:
        raise ValueError('epochs and seq_len must be positive.')
    set_seed(seed)
    vocab = make_vocab(text)

    # Test 
    print("Vocabulary:", vocab)
    print("Vocabulary size:", len(vocab))

    encoded = torch.tensor([vocab[char] for char in text], dtype=torch.long)

    # Test
    print("First 20 token IDs:", encoded[:20])

    model = TinyLanguageModel(len(vocab), hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    history = []
    for epoch in range(epochs):
        model.train()
        starts = torch.randint(0, len(encoded) - 1, (min(16, len(encoded) - 1),))
        # Cyclic fixed-length windows support small educational datasets.
        positions = (starts[:, None] + torch.arange(seq_len)[None, :]) % (len(encoded) - 1)
        x, y = encoded[positions], encoded[positions + 1]
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, len(vocab)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append({'epoch': epoch + 1, 'train_loss': round(loss.item(), 6)})
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output / 'model.pt')
    (output / 'config.json').write_text(json.dumps({'vocab': vocab, 'hidden_size': hidden_size, 'seed': seed}, indent=2), encoding='utf-8')
    (output / 'metrics.json').write_text(json.dumps({'history': history, 'final_train_loss': history[-1]['train_loss']}, indent=2), encoding='utf-8')
    return history[-1]


def load_model(output_dir='artifacts'):
    output = Path(output_dir)
    config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
    model = TinyLanguageModel(len(config['vocab']), config['hidden_size'])
    model.load_state_dict(torch.load(output / 'model.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model, config['vocab']


@torch.no_grad()
def generate(prompt, output_dir='artifacts', max_new_tokens=80, temperature=0.8, seed=42):
    if not prompt:
        raise ValueError('Prompt cannot be empty.')
    if max_new_tokens < 0 or temperature <= 0:
        raise ValueError('max_new_tokens must be nonnegative and temperature positive.')
    set_seed(seed)
    model, vocab = load_model(output_dir)
    unknown = sorted(set(prompt) - set(vocab))
    if unknown:
        raise ValueError(f'Prompt contains characters outside training vocabulary: {unknown}')
    reverse = {value: key for key, value in vocab.items()}
    tokens = [vocab[char] for char in prompt]
    for _ in range(max_new_tokens):
        logits = model(torch.tensor([tokens], dtype=torch.long))[0, -1] / temperature
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
        tokens.append(next_token)
    return ''.join(reverse[token] for token in tokens)
