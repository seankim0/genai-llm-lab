import torch
from torch import nn


class RecurrentLM(nn.Module):
    def __init__(self, vocab_size, hidden_size=64, kind='rnn'):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        recurrent = {'rnn': nn.RNN, 'gru': nn.GRU}[kind]
        self.network = recurrent(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens):
        states, _ = self.network(self.embedding(tokens))
        return self.head(states)


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, hidden_size=64, heads=4, layers=2, max_context=64):
        super().__init__()
        self.max_context = max_context
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.position = nn.Embedding(max_context, hidden_size)
        block = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=heads, dim_feedforward=hidden_size * 4, dropout=0.0, batch_first=True)
        self.network = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens):
        batch, length = tokens.shape
        if length > self.max_context:
            raise ValueError('Sequence exceeds configured max_context')
        positions = torch.arange(length, device=tokens.device)
        states = self.embedding(tokens) + self.position(positions)[None, :, :]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1)
        return self.head(self.network(states, mask=mask))


def build_model(kind, vocab_size, hidden_size=64, max_context=64):
    if kind in ('rnn', 'gru'):
        return RecurrentLM(vocab_size, hidden_size, kind)
    if kind == 'transformer':
        return TransformerLM(vocab_size, hidden_size, max_context=max_context)
    raise ValueError(f'Unknown architecture: {kind}')
