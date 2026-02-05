"""
API сервер для доступа к обученным моделям GigaFlex.
Позволяет обращаться к моделям через REST API для использования в агентах и других приложениях.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

app = FastAPI(title="GigaFlex API", description="API для доступа к обученным моделям")

# Добавляем CORS для доступа из браузера
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Глобальные переменные для загруженной модели
loaded_model = None
loaded_tokenizer = None
loaded_pipeline = None
current_model_path = None


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    num_return_sequences: int = 1


class ModelInfo(BaseModel):
    model_path: str
    model_name: Optional[str] = None
    device: str
    loaded: bool


@app.get("/")
async def root():
    """Информация об API."""
    return {
        "name": "GigaFlex API",
        "version": "1.0.0",
        "endpoints": {
            "/models": "Список доступных моделей",
            "/load": "Загрузить модель",
            "/info": "Информация о загруженной модели",
            "/generate": "Генерация текста",
            "/health": "Проверка здоровья сервера",
        },
    }


@app.get("/health")
async def health():
    """Проверка здоровья сервера."""
    return {
        "status": "healthy",
        "model_loaded": loaded_model is not None,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.get("/models")
async def list_models(models_dir: str = "ui_data/models"):
    """Список доступных моделей."""
    models_path = Path(models_dir)
    if not models_path.exists():
        return {"models": []}
    
    models = [d.name for d in models_path.iterdir() if d.is_dir()]
    return {"models": models, "models_dir": str(models_path)}


@app.post("/load")
async def load_model(model_path: str):
    """
    Загружает модель для использования.
    
    Args:
        model_path: Путь к модели (относительно ui_data/models или абсолютный)
    """
    global loaded_model, loaded_tokenizer, loaded_pipeline, current_model_path
    
    try:
        # Проверяем, является ли путь абсолютным или относительным
        if Path(model_path).is_absolute():
            full_path = Path(model_path)
        else:
            # Пробуем найти в ui_data/models
            models_dir = Path("ui_data/models")
            full_path = models_dir / model_path
        
        if not full_path.exists():
            raise HTTPException(status_code=404, detail=f"Модель не найдена: {full_path}")
        
        # Загружаем модель и токенизатор
        loaded_tokenizer = AutoTokenizer.from_pretrained(str(full_path))
        if loaded_tokenizer.pad_token is None:
            loaded_tokenizer.pad_token = loaded_tokenizer.eos_token
        
        loaded_model = AutoModelForCausalLM.from_pretrained(str(full_path))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        loaded_model = loaded_model.to(device)
        loaded_model.eval()
        
        # Создаём pipeline для удобства
        loaded_pipeline = pipeline(
            "text-generation",
            model=loaded_model,
            tokenizer=loaded_tokenizer,
            device=0 if torch.cuda.is_available() else -1,
        )
        
        current_model_path = str(full_path)
        
        return {
            "status": "loaded",
            "model_path": current_model_path,
            "device": device,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка загрузки модели: {str(e)}")


@app.get("/info")
async def model_info():
    """Информация о загруженной модели."""
    if loaded_model is None:
        raise HTTPException(status_code=404, detail="Модель не загружена. Используйте /load")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {
        "model_path": current_model_path,
        "device": device,
        "loaded": True,
        "model_type": type(loaded_model).__name__,
    }


@app.post("/generate")
async def generate(request: GenerateRequest):
    """
    Генерирует текст на основе промпта.
    
    Args:
        request: Параметры генерации (prompt, max_new_tokens, temperature, и т.д.)
    """
    if loaded_pipeline is None:
        raise HTTPException(status_code=404, detail="Модель не загружена. Используйте /load")
    
    try:
        outputs = loaded_pipeline(
            request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=request.do_sample,
            num_return_sequences=request.num_return_sequences,
        )
        
        results = [output["generated_text"] for output in outputs]
        
        return {
            "prompt": request.prompt,
            "generated_texts": results,
            "num_sequences": len(results),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации: {str(e)}")


@app.post("/generate/simple")
async def generate_simple(prompt: str, max_new_tokens: int = 128):
    """Упрощённый endpoint для генерации (только промпт и длина)."""
    if loaded_pipeline is None:
        raise HTTPException(status_code=404, detail="Модель не загружена. Используйте /load")
    
    try:
        outputs = loaded_pipeline(prompt, max_new_tokens=max_new_tokens, do_sample=True, num_return_sequences=1)
        return {"prompt": prompt, "generated_text": outputs[0]["generated_text"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка генерации: {str(e)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GigaFlex API Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host для запуска сервера")
    parser.add_argument("--port", type=int, default=8000, help="Порт для запуска сервера")
    parser.add_argument("--model", type=str, default=None, help="Путь к модели для автоматической загрузки")
    args = parser.parse_args()
    
    # Автоматическая загрузка модели, если указана
    if args.model:
        import asyncio
        asyncio.run(load_model(args.model))
    
    uvicorn.run(app, host=args.host, port=args.port)

