import torch
from torch import nn


class TinyLanguageModel(nn.Module):
    """Character-level causal language model using PyTorch GRU."""

    def __init__(self, vocab_size: int, hidden_size: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:

        # Test
        print("Input shape:", tokens.shape)

        embeddings = self.embedding(tokens)
        print("Embedding shape:", embeddings.shape)

        output, _ = self.rnn(embeddings)
        print("GRU output shape:", output.shape)

        logits = self.head(output)
        print("Logits shape:", logits.shape)

        return logits
    
