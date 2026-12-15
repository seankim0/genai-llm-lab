import pytest
from src.model import TinyLanguageModel
from src.pipeline import generate, train
import torch


def test_forward_shape():
    assert TinyLanguageModel(8, 16)(torch.ones((2, 5), dtype=torch.long)).shape == (2, 5, 8)


def test_train_and_generate(tmp_path):
    result = train('model risk validation ' * 4, tmp_path, epochs=2, seq_len=8)
    assert result['final_train_loss'] > 0
    assert generate('model', tmp_path, max_new_tokens=5).startswith('model')


def test_invalid_prompt(tmp_path):
    train('abcabcabc', tmp_path, epochs=1)
    with pytest.raises(ValueError):
        generate('xyz', tmp_path)
