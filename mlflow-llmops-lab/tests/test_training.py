import pytest
import torch
from src.models import build_model
from src.training import fit, prepare


@pytest.mark.parametrize('kind', ['rnn', 'gru', 'transformer'])
def test_shapes_and_causality(kind):
    model = build_model(kind, 12, 16, 8).eval()
    a = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    b = torch.tensor([[1, 2, 3, 4, 9, 9, 9, 9]])
    with torch.no_grad():
        assert model(a).shape == (1, 8, 12)
        assert torch.allclose(model(a)[:, :4], model(b)[:, :4], atol=1e-5)


def test_split_and_training(tmp_path):
    text = 'Model validation and monitoring. ' * 20
    vocab, splits = prepare(text, 8)
    assert len(splits) == 3 and '<UNK>' in vocab
    result, dest = fit(text, steps=3, eval_every=1, patience=2, context=8,
                       hidden_size=16, output=tmp_path)
    assert result['test_loss'] > 0
    assert result['best_step'] <= result['completed_steps']
    assert (dest / 'model.pt').exists()
