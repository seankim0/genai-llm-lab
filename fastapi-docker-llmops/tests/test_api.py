import torch
from fastapi.testclient import TestClient
from app.main import app
from app.models import build_model
from app.inference import Predictor
import json


def make_checkpoint(path):
    path.mkdir(parents=True, exist_ok=True)
    config = {'architecture': 'gru', 'vocab': {'<UNK>': 0, 'M': 1, 'o': 2, 'd': 3, 'e': 4, 'l': 5}, 'hidden_size': 16, 'context': 8}
    (path / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    torch.save(build_model('gru', 6, 16, 8).state_dict(), path / 'model.pt')


def test_api_success(tmp_path, monkeypatch):
    path = tmp_path / 'checkpoint'
    make_checkpoint(path)
    monkeypatch.setenv('MODEL_DIR', str(path))
    with TestClient(app) as client:
        assert client.get('/health').json()['status'] == 'ok'
        assert client.get('/ready').status_code == 200
        request = {'prompt': 'Model', 'max_new_tokens': 5, 'seed': 42}
        response = client.post('/generate', json=request)
        assert response.status_code == 200
        assert len(response.json()['generated_text']) == 10
        assert response.json() == client.post('/generate', json=request).json()
        assert client.post('/generate', json={'prompt': 'Unknown'}).status_code == 422
        assert client.post('/generate', json={'prompt': 'Model', 'max_new_tokens': 999}).status_code == 422


def test_missing_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_DIR', str(tmp_path / 'missing'))
    with TestClient(app) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').status_code == 503
        assert client.post('/generate', json={'prompt': 'Model'}).status_code == 503
