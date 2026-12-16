"""FastAPI service for the best checkpoint from the MLflow training lab."""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.inference import Predictor


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=500)
    max_new_tokens: int = Field(default=40, ge=0, le=200)
    temperature: float = Field(default=0.8, gt=0, le=2.0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class GenerateResponse(BaseModel):
    generated_text: str
    architecture: str
    checkpoint_sha256: str
    generated_tokens: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    checkpoint = Path(os.getenv('MODEL_DIR', 'model_artifacts'))
    try:
        app.state.predictor = Predictor(checkpoint)
        app.state.load_error = None
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        app.state.predictor = None
        app.state.load_error = str(exc)
    yield


app = FastAPI(title='PyTorch LLMOps Inference API', version='1.0.0', lifespan=lifespan)


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/ready')
def ready(request: Request):
    predictor = getattr(request.app.state, 'predictor', None)
    if predictor is None:
        raise HTTPException(status_code=503, detail='Model checkpoint is not loaded')
    return {'status': 'ready', 'architecture': predictor.architecture,
            'checkpoint_sha256': predictor.checkpoint_sha256}


@app.post('/generate', response_model=GenerateResponse)
def generate(body: GenerateRequest, request: Request):
    predictor = getattr(request.app.state, 'predictor', None)
    if predictor is None:
        raise HTTPException(status_code=503, detail='Model checkpoint is not loaded')
    try:
        text = predictor.generate(body.prompt, body.max_new_tokens, body.temperature, body.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return GenerateResponse(generated_text=text, architecture=predictor.architecture,
                            checkpoint_sha256=predictor.checkpoint_sha256,
                            generated_tokens=body.max_new_tokens)
