"""Exact architecture definitions used by the preceding MLflow training lab."""
import torch
from torch import nn


class RecurrentLM(nn.Module):
    def __init__(self, vocab_size, hidden_size=64, kind='gru'):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.network = {'rnn': nn.RNN, 'gru': nn.GRU}[kind](hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens):
        output, _ = self.network(self.embedding(tokens))
        return self.head(output)


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, hidden_size=64, context=16):
        super().__init__()
        self.context = context
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.position = nn.Embedding(context, hidden_size)
        layer = nn.TransformerEncoderLayer(hidden_size, 4, hidden_size * 4, dropout=0.0, batch_first=True)
        self.network = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens):
        _, length = tokens.shape
        if length > self.context:
            raise ValueError('Input exceeds context window')
        positions = torch.arange(length, device=tokens.device)
        embedded = self.embedding(tokens) + self.position(positions)[None, :, :]
        mask = torch.triu(torch.ones(length, length, device=tokens.device, dtype=torch.bool), diagonal=1)
        return self.head(self.network(embedded, mask=mask))


def build_model(kind, vocab_size, hidden_size=64, context=16):
    if kind in ('rnn', 'gru'):
        return RecurrentLM(vocab_size, hidden_size, kind)
    if kind == 'transformer':
        return TransformerLM(vocab_size, hidden_size, context)
    raise ValueError(f'Unknown architecture: {kind}')
