import torch
import pytest
from src.models import build_model
from src.experiment import run, generate


@pytest.mark.parametrize('kind', ['rnn', 'gru', 'transformer'])
def test_shapes(kind):
    model = build_model(kind, 20, hidden_size=16, max_context=8)
    assert model(torch.ones((2, 8), dtype=torch.long)).shape == (2, 8, 20)


@pytest.mark.parametrize('kind', ['rnn', 'gru', 'transformer'])
def test_causal_behavior(kind):
    model = build_model(kind, 20, hidden_size=16, max_context=8).eval()
    a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    b = torch.tensor([[1, 2, 3, 4, 9, 9, 9, 9]])
    with torch.no_grad():
        assert torch.allclose(model(a)[:, :4], model(b)[:, :4], atol=1e-5)


def test_end_to_end(tmp_path):
    text = 'Model validation and monitoring. ' * 10
    result = run(text, 'transformer', tmp_path, steps=1, context=8, hidden_size=16)
    assert result['validation_loss'] > 0
    assert generate('Model', 'transformer', tmp_path, new_tokens=3).startswith('Model')
