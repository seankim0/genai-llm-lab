"""Checkpoint loading and deterministic character-level sampling."""
import hashlib
import json
from pathlib import Path

import torch

from app.models import build_model


class Predictor:
    def __init__(self, checkpoint_dir):
        path = Path(checkpoint_dir)
        config_file = path / 'config.json'
        weights_file = path / 'model.pt'
        if not config_file.is_file() or not weights_file.is_file():
            raise FileNotFoundError(f'Missing config.json or model.pt in {path}')
        config = json.loads(config_file.read_text(encoding='utf-8'))
        self.vocab = config['vocab']
        self.context = int(config['context'])
        self.architecture = config['architecture']
        self.inverse = {int(index): char for char, index in self.vocab.items() if char != '<UNK>'}
        self.model = build_model(self.architecture, len(self.vocab), int(config['hidden_size']), self.context)
        # Only load trusted local checkpoints; weights_only avoids general pickle object loading.
        self.model.load_state_dict(torch.load(weights_file, map_location='cpu', weights_only=True))
        self.model.eval()
        self.checkpoint_sha256 = hashlib.sha256(weights_file.read_bytes()).hexdigest()

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=40, temperature=0.8, seed=42):
        unknown = sorted(set(prompt) - set(self.vocab))
        if unknown:
            raise ValueError(f'Prompt contains characters outside vocabulary: {unknown}')
        if not prompt:
            raise ValueError('Prompt cannot be empty')
        tokens = [self.vocab[ch] for ch in prompt]
        # Dedicated RNG generator makes identical requests repeatable without resetting global RNG.
        rng = torch.Generator(device='cpu').manual_seed(seed)
        for _ in range(max_new_tokens):
            current = torch.tensor([tokens[-self.context:]], dtype=torch.long)
            logits = self.model(current)[0, -1] / temperature
            probabilities = torch.softmax(logits, dim=-1)
            # The reserved unknown token has no text representation and is not sampled.
            if '<UNK>' in self.vocab:
                probabilities[self.vocab['<UNK>']] = 0
                probabilities /= probabilities.sum()
            next_id = torch.multinomial(probabilities, 1, generator=rng).item()
            tokens.append(next_id)
        return ''.join(self.inverse[index] for index in tokens)
