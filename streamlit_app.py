import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import shlex
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from gigaflex.config import AuditConfig, CryptoConfig, DLPPolicy, DataConfig, TrainingConfig
from gigaflex.hf_utils import download_model, download_model_with_progress
from gigaflex.training import LoRATrainer


st.set_page_config(page_title="GigaFlex", layout="wide")

# расширяем сайдбар
st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] {width: 420px !important; min-width: 420px !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_DATA_DIR = Path("ui_data/uploads")
DEFAULT_OUTPUT_DIR = Path("ui_data/outputs")
DEFAULT_ADAPTERS_DIR = Path("ui_data/adapters")
DEFAULT_MODEL = "distilgpt2"
REMOTE_MIN_REQS = [
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "evaluate",
    "safetensors",
]
LORA_PRESETS = {
    "Быстрый CPU (tiny)": {
        "epochs": 1,
        "batch_size": 1,
        "max_length": 256,
        "learning_rate": 1e-4,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.1,
    },
    "Сбалансированный": {
        "epochs": 1,
        "batch_size": 2,
        "max_length": 512,
        "learning_rate": 2e-4,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
    },
    "Качество (дольше)": {
        "epochs": 2,
        "batch_size": 2,
        "max_length": 768,
        "learning_rate": 1e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
    },
}


def ensure_dirs() -> None:
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)


def read_metrics_from_audit(log_path: Path) -> Dict[str, List[float]]:
    metrics: Dict[str, List[float]] = {
        "step": [],
        "loss": [],
        "eval_loss": [],
        "accuracy": [],
        "learning_rate": [],
        "grad_norm": [],
    }
    if not log_path.exists():
        return metrics
    with log_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("event") != "training_log":
                continue
            payload = obj.get("payload", {})
            step = payload.get("step")
            if step is None:
                continue
            metrics["step"].append(step)
            for key in ("loss", "eval_loss", "accuracy", "learning_rate", "grad_norm"):
                if key in payload:
                    metrics[key].append(payload[key])
    return metrics


def read_audit_tail(log_path: Path, limit: int = 30) -> List[dict]:
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    tail = lines[-limit:]
    events = []
    for line in tail:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def read_progress_from_audit(log_path: Path) -> Dict[str, float]:
    """Extract total_steps and last step to build progress bar."""
    progress = {"total_steps": 0, "last_step": 0, "pct": 0.0}
    if not log_path.exists():
        return progress
    total = 0
    last_step = 0
    with log_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            event = obj.get("event")
            payload = obj.get("payload", {})
            if event == "training_total_steps":
                total = int(payload.get("total_steps", 0)) or total
            elif event == "training_log":
                step = payload.get("step")
                if isinstance(step, (int, float)):
                    last_step = max(last_step, int(step))
            elif event == "training_finished":
                last_step = total or last_step
    progress["total_steps"] = total
    progress["last_step"] = last_step
    if total:
        progress["pct"] = min(1.0, last_step / total)
    return progress


@st.cache_resource(show_spinner=False)
def load_inference_model(base_model: str, adapter_paths: Optional[List[Path]]) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Загружает базовую модель и применяет один или несколько LoRA адаптеров параллельно.
    
    При применении нескольких адаптеров они комбинируются (adapter composition):
    выходы всех адаптеров суммируются, что позволяет комбинировать разные навыки.
    Важно: адаптеры должны быть обучены на совместимых задачах или нацелены на разные модули.
    """
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model)
    
    if adapter_paths:
        adapter_names = []
        # Загружаем все адаптеры в модель
        for idx, adapter_path in enumerate(adapter_paths):
            if adapter_path and adapter_path.exists():
                if isinstance(model, PeftModel):
                    # Если модель уже имеет адаптеры, добавляем новый с уникальным именем
                    adapter_name = f"adapter_{idx}"
                    try:
                        model.load_adapter(str(adapter_path), adapter_name=adapter_name)
                        adapter_names.append(adapter_name)
                    except Exception as e:
                        raise ValueError(f"Не удалось загрузить адаптер {adapter_path}: {e}")
                else:
                    # Первый адаптер
                    model = PeftModel.from_pretrained(model, str(adapter_path))
                    # Получаем имя первого адаптера (обычно "default")
                    if hasattr(model, 'peft_config') and len(model.peft_config) > 0:
                        first_key = list(model.peft_config.keys())[0]
                        adapter_names.append(first_key)
                    else:
                        adapter_names.append("default")
            else:
                raise ValueError(f"Адаптер не найден: {adapter_path}")
        
        # Если несколько адаптеров, активируем все одновременно для параллельного использования
        # В PEFT это называется "adapter composition" - выходы адаптеров суммируются
        if len(adapter_names) > 1:
            try:
                # set_adapter с списком активирует все адаптеры параллельно
                model.set_adapter(adapter_names)
            except Exception as e:
                # Если set_adapter не поддерживает множественные адаптеры, пробуем альтернативный способ
                try:
                    # Альтернатива: активируем все адаптеры по очереди (менее эффективно)
                    for adapter_name in adapter_names:
                        model.set_adapter([adapter_name])
                    # В этом случае будет использован только последний адаптер
                    import warnings
                    warnings.warn(f"PEFT не поддерживает параллельное применение всех адаптеров. Используется только последний: {adapter_names[-1]}")
                except Exception as e2:
                    raise ValueError(f"Не удалось активировать адаптеры: {e}. Альтернативный способ также не сработал: {e2}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    return model, tokenizer


def save_adapter_with_name(source_adapter_path: Path, adapter_name: str) -> Path:
    """
    Сохраняет адаптер с заданным именем в папку adapters.
    
    Args:
        source_adapter_path: Путь к исходному адаптеру (обычно outputs/lora/adapter)
        adapter_name: Имя для сохранения адаптера
        
    Returns:
        Путь к сохранённому адаптеру
    """
    ensure_dirs()
    
    # Создаём папку для адаптера
    saved_adapter_dir = DEFAULT_ADAPTERS_DIR / adapter_name
    saved_adapter_dir.mkdir(parents=True, exist_ok=True)
    
    # Копируем все файлы адаптера
    
    if source_adapter_path.is_dir():
        # Копируем всю директорию
        if saved_adapter_dir.exists():
            shutil.rmtree(saved_adapter_dir)
        shutil.copytree(source_adapter_path, saved_adapter_dir)
    else:
        # Если это файл, копируем его
        shutil.copy2(source_adapter_path, saved_adapter_dir / source_adapter_path.name)
    
    return saved_adapter_dir


def save_full_model_with_adapter(
    base_model_name: str,
    adapter_path: Path,
    model_name: str,
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Сохраняет полную модель (базовая модель + адаптер объединённые).
    Это позволяет использовать модель без необходимости загружать адаптер отдельно.
    
    Args:
        base_model_name: Имя базовой модели (HF repo id или путь)
        adapter_path: Путь к адаптеру
        model_name: Имя для сохранённой модели
        output_dir: Директория для сохранения (по умолчанию ui_data/models)
        
    Returns:
        Путь к сохранённой полной модели
    """
    ensure_dirs()
    
    if output_dir is None:
        models_dir = Path("ui_data/models")
        models_dir.mkdir(parents=True, exist_ok=True)
        output_dir = models_dir / model_name
    else:
        output_dir = output_dir / model_name
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Загружаем базовую модель
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(base_model_name)
    
    # Загружаем и применяем адаптер
    if adapter_path.exists():
        model = PeftModel.from_pretrained(model, str(adapter_path))
        # Объединяем адаптер с базовой моделью (merge)
        model = model.merge_and_unload()
    else:
        raise ValueError(f"Адаптер не найден: {adapter_path}")
    
    # Сохраняем полную модель
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    return output_dir


def fetch_remote_audit_log(remote_config: Dict[str, str], remote_log_path: str, local_log_path: Path) -> None:
    """Скачивает audit.log с удалённой машины в локальный путь."""
    try:
        local_log_path.parent.mkdir(parents=True, exist_ok=True)
        scp_cmd = ["scp", "-o", "StrictHostKeyChecking=no", "-P", str(remote_config["port"])]
        if remote_config.get("key_path"):
            scp_cmd.extend(["-i", remote_config["key_path"]])
        scp_cmd.append(f"{remote_config['user']}@{remote_config['host']}:{remote_log_path}")
        scp_cmd.append(str(local_log_path))
        subprocess.run(scp_cmd, capture_output=True, text=True, timeout=120)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Не удалось получить audit.log с удалённой машины: {exc}")


def scp_to_remote(remote_config: Dict[str, str], src: Path, dst: str, recursive: bool = False) -> subprocess.CompletedProcess:
    cmd = ["scp", "-o", "StrictHostKeyChecking=no", "-P", str(remote_config["port"])]
    if remote_config.get("key_path"):
        cmd.extend(["-i", remote_config["key_path"]])
    if recursive:
        cmd.append("-r")
    cmd.append(str(src))
    cmd.append(f"{remote_config['user']}@{remote_config['host']}:{dst}")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900)


def ssh_run(remote_config: Dict[str, str], command: str) -> subprocess.CompletedProcess:
    cmd = ["ssh"]
    if remote_config.get("key_path"):
        cmd.extend(["-i", remote_config["key_path"]])
    cmd.extend(["-o", "StrictHostKeyChecking=no"])
    cmd.extend(["-p", str(remote_config["port"])])
    cmd.append(f"{remote_config['user']}@{remote_config['host']}")
    # Выполняем в bash, чтобы работал source
    cmd.extend(["bash", "-lc", command])
    return subprocess.run(cmd, capture_output=True, text=True, timeout=900)


class CombinedStopEvent:
    def __init__(self, *events) -> None:
        self.events = events

    def is_set(self) -> bool:
        return any(ev.is_set() for ev in self.events)


def rerun_if_possible():
    fn = getattr(st, "experimental_rerun", None) or getattr(st, "rerun", None)
    if callable(fn):
        fn()


def plot_metrics(metrics: Dict[str, List[float]]) -> None:
    def aligned_series(step_list: List[float], values: List[float]) -> pd.DataFrame:
        # align by min length to avoid shape issues
        n = min(len(step_list), len(values))
        return pd.DataFrame({"step": step_list[:n], "value": values[:n]}).set_index("step")

    if metrics["step"]:
        # Loss chart
        charts = {}
        if metrics["loss"]:
            df = aligned_series(metrics["step"], metrics["loss"])
            if not df.empty:
                charts["train_loss"] = df["value"]
        if metrics["eval_loss"]:
            df = aligned_series(metrics["step"], metrics["eval_loss"])
            if not df.empty:
                charts["eval_loss"] = df["value"]
        if charts:
            df_loss = pd.concat(charts, axis=1)
            st.line_chart(df_loss, height=250)

        # LR / grad_norm chart
        charts_other = {}
        if metrics["learning_rate"]:
            df = aligned_series(metrics["step"], metrics["learning_rate"])
            if not df.empty:
                charts_other["lr"] = df["value"]
        if metrics["grad_norm"]:
            df = aligned_series(metrics["step"], metrics["grad_norm"])
            if not df.empty:
                charts_other["grad_norm"] = df["value"]
        if charts_other:
            df_other = pd.concat(charts_other, axis=1)
            st.line_chart(df_other, height=250)

        # Accuracy chart
        if metrics["accuracy"]:
            df = aligned_series(metrics["step"], metrics["accuracy"])
            if not df.empty:
                st.line_chart(df["value"].to_frame("accuracy"), height=250)


def run_training_thread(
    data_dir: Path,
    output_dir: Path,
    model_name: str,
    epochs: int,
    batch_size: int,
    max_length: int,
    learning_rate: float,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    eval_split: float,
    chunk_chars: int,
    deduplicate: bool,
    use_fp16: bool,
    use_bf16: bool,
    approve_dlp: bool,
    dlp_enabled: bool,
    use_crypto: bool,
    secret_key_path: Path,
    stop_event: threading.Event,
) -> None:
    data_cfg = DataConfig(
        data_dir=data_dir,
        eval_split=eval_split,
        chunk_chars=chunk_chars,
        deduplicate=deduplicate,
    )
    train_cfg = TrainingConfig(
        model_name_or_path=model_name,
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        max_seq_length=max_length,
        learning_rate=learning_rate,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        fp16=use_fp16,
        bf16=use_bf16,
    )
    audit_cfg = AuditConfig(log_path=output_dir / "audit.log")
    crypto_cfg = CryptoConfig(key_path=secret_key_path, enabled=use_crypto)
    trainer = LoRATrainer(
        data_config=data_cfg,
        training_config=train_cfg,
        dlp_policy=DLPPolicy(),
        audit_config=audit_cfg,
        crypto_config=crypto_cfg,
    )
    try:
        metrics = trainer.start_training(approve_dlp=approve_dlp, stop_event=stop_event, enable_dlp=dlp_enabled)
        st.session_state["last_result"] = metrics
        st.session_state["last_finished_ts"] = time.time()
    except Exception as exc:  # noqa: BLE001
        st.session_state["last_error"] = str(exc)
    finally:
        st.session_state["training_running"] = False


def run_remote_training_thread(
    remote_config: Dict[str, str],
    data_dir: Path,
    output_dir: Path,
    model_name: str,
    epochs: int,
    batch_size: int,
    max_length: int,
    learning_rate: float,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    eval_split: float,
    chunk_chars: int,
    deduplicate: bool,
    use_fp16: bool,
    use_bf16: bool,
    approve_dlp: bool,
    dlp_enabled: bool,
    use_crypto: bool,
    secret_key_path: Path,
    stop_event: threading.Event,
) -> None:
    """Запуск обучения на удалённой инфраструктуре через SSH."""
    try:
        # Инициализируем логи, чтобы экспандер не был пустым
        st.session_state["last_remote_cmd"] = "remote job started"
        st.session_state["last_remote_stdout"] = ""
        st.session_state["last_remote_stderr"] = ""

        # Базовая валидация конфигурации
        if not remote_config.get("host") or not remote_config.get("user") or not remote_config.get("work_dir"):
            st.session_state["last_error"] = "Неверная конфигурация удалённого подключения: заполните host, user и work_dir."
            st.session_state["training_running"] = False
            return

        # Формируем пути (валидируем и экранируем)
        remote_work_dir_raw = remote_config["work_dir"].strip()
        if not remote_work_dir_raw:
            st.session_state["last_error"] = "Рабочая директория (work_dir) не задана."
            st.session_state["training_running"] = False
            return

        # Если путь относительный — оставляем как есть (используется на стороне сервера относительно $HOME)
        remote_work_dir = remote_work_dir_raw

        remote_data_dir = f"{remote_work_dir}/data"
        remote_output_dir = f"{remote_work_dir}/outputs"
        remote_runner_path = f"{remote_work_dir}/remote_runner.py"
        remote_reqs_path = f"{remote_work_dir}/requirements_remote.txt"
        remote_secret_path = f"{remote_output_dir}/secret.key"

        # Проверяем, что пути не пустые
        if not (remote_work_dir and remote_data_dir and remote_output_dir):
            st.session_state["last_error"] = "Пути work_dir/data/outputs не заданы."
            st.session_state["training_running"] = False
            return
        # Сброс последних логов
        st.session_state["last_remote_cmd"] = ""
        st.session_state["last_remote_stdout"] = ""
        st.session_state["last_remote_stderr"] = ""

        # 0) Проверяем SSH соединение
        ssh_check = ssh_run(remote_config, "echo ssh_ok")
        st.session_state["last_remote_cmd"] = "ssh check: echo ssh_ok"
        st.session_state["last_remote_stdout"] = ssh_check.stdout
        st.session_state["last_remote_stderr"] = ssh_check.stderr
        if ssh_check.returncode != 0:
            st.session_state["last_error"] = f"SSH connection failed: {ssh_check.stderr}"
            st.session_state["training_running"] = False
            return
        
        # Путь к venv (может быть пустым)
        venv_path = remote_config.get("venv")
        venv_path = venv_path.strip() if venv_path else ""
        venv_python = f"{venv_path}/bin/python" if venv_path else "python3"
        
        # Готовим файлы для удалённого запуска: requirements и runner
        reqs_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".txt")
        reqs_tmp.write("\n".join(REMOTE_MIN_REQS).encode("utf-8"))
        reqs_tmp.close()

        runner_code = f"""
import argparse
import sys
from pathlib import Path

# Добавляем путь к gigaflex в PYTHONPATH
gigaflex_path = Path(__file__).parent.parent / "gigaflex"
if gigaflex_path.exists():
    sys.path.insert(0, str(gigaflex_path.parent))
else:
    # Альтернативный путь: если gigaflex лежит рядом с runner
    alt_path = Path(__file__).parent / "gigaflex"
    if alt_path.exists():
        sys.path.insert(0, str(Path(__file__).parent))

from gigaflex.training import LoRATrainer
from gigaflex.config import AuditConfig, CryptoConfig, DLPPolicy, DataConfig, TrainingConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-length", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--lora-r", type=int, required=True)
    parser.add_argument("--lora-alpha", type=int, required=True)
    parser.add_argument("--lora-dropout", type=float, required=True)
    parser.add_argument("--eval-split", type=float, required=True)
    parser.add_argument("--chunk-chars", type=int, required=True)
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--no-deduplicate", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--approve-dlp", action="store_true")
    parser.add_argument("--enable-dlp", action="store_true")
    parser.add_argument("--use-crypto", action="store_true")
    parser.add_argument("--secret-key-path", type=str, required=True)
    args = parser.parse_args()

    dedup = False if args.no_deduplicate else True if args.deduplicate else True

    data_cfg = DataConfig(
        data_dir=Path(args.data_dir),
        eval_split=args.eval_split,
        chunk_chars=args.chunk_chars,
        deduplicate=dedup,
    )
    train_cfg = TrainingConfig(
        model_name_or_path=args.model,
        output_dir=Path(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_seq_length=args.max_length,
        learning_rate=args.learning_rate,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        fp16=args.fp16,
        bf16=args.bf16,
    )
    audit_cfg = AuditConfig(log_path=Path(args.output_dir) / "audit.log")
    crypto_cfg = CryptoConfig(key_path=Path(args.secret_key_path), enabled=args.use_crypto)

    trainer = LoRATrainer(
        data_config=data_cfg,
        training_config=train_cfg,
        dlp_policy=DLPPolicy(),
        audit_config=audit_cfg,
        crypto_config=crypto_cfg,
    )
    metrics = trainer.start_training(
        approve_dlp=args.approve_dlp,
        stop_event=None,
        enable_dlp=args.enable_dlp,
    )
    print(f"Training completed: {{metrics}}")


if __name__ == "__main__":
    main()
"""
        runner_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".py")
        runner_tmp.write(runner_code.encode("utf-8"))
        runner_tmp.close()
        
        # 1) Создаём директории на сервере через os.makedirs (без mkdir)
        st.session_state["last_remote_cmd"] = ""
        st.session_state["last_remote_stdout"] = ""
        st.session_state["last_remote_stderr"] = ""

        # Создаём директории без активации venv (просто системный python3)
        mkdir_py = (
            "python3 - <<'PY'\n"
            "import os\n"
            f"os.makedirs({remote_work_dir!r}, exist_ok=True)\n"
            f"os.makedirs({remote_data_dir!r}, exist_ok=True)\n"
            f"os.makedirs({remote_output_dir!r}, exist_ok=True)\n"
            "print('dirs_ready')\n"
            "PY"
        )
        res_mkdir = ssh_run(remote_config, mkdir_py)
        st.session_state["last_remote_cmd"] = mkdir_py
        st.session_state["last_remote_stdout"] = res_mkdir.stdout or ""
        st.session_state["last_remote_stderr"] = res_mkdir.stderr or ""
        if res_mkdir.returncode != 0:
            st.session_state["last_error"] = f"SSH mkdir failed: {res_mkdir.stderr}"
            st.session_state["training_running"] = False
            return

        # 2) Копируем requirements, runner и папку gigaflex
        res_scp_reqs = scp_to_remote(remote_config, Path(reqs_tmp.name), remote_reqs_path)
        res_scp_runner = scp_to_remote(remote_config, Path(runner_tmp.name), remote_runner_path)
        
        # Копируем папку gigaflex на сервер (в work_dir)
        gigaflex_local = Path("gigaflex")
        remote_gigaflex_path = f"{remote_work_dir}/gigaflex"
        if gigaflex_local.exists() and gigaflex_local.is_dir():
            res_scp_gigaflex = scp_to_remote(remote_config, gigaflex_local, shlex.quote(remote_gigaflex_path), recursive=True)
        else:
            # Если gigaflex не найден локально, создаём пустой результат
            from types import SimpleNamespace
            res_scp_gigaflex = SimpleNamespace(returncode=0, stdout="", stderr="gigaflex not found locally")
        
        st.session_state["last_remote_cmd"] += f"\nscp requirements -> {remote_reqs_path}\nscp runner -> {remote_runner_path}\nscp gigaflex -> {remote_gigaflex_path}"
        st.session_state["last_remote_stdout"] += f"\n{res_scp_reqs.stdout}\n{res_scp_runner.stdout}\n{res_scp_gigaflex.stdout}"
        st.session_state["last_remote_stderr"] += f"\n{res_scp_reqs.stderr}\n{res_scp_runner.stderr}\n{res_scp_gigaflex.stderr}"
        if res_scp_reqs.returncode != 0 or res_scp_runner.returncode != 0 or res_scp_gigaflex.returncode != 0:
            st.session_state["last_error"] = f"SCP failed: {res_scp_reqs.stderr or res_scp_runner.stderr or res_scp_gigaflex.stderr}"
            st.session_state["training_running"] = False
            return

        # 3) Устанавливаем зависимости (минимальный список) через venv python (или python3)
        if venv_path:
            pip_cmd = (
                f"{shlex.quote(venv_python)} -m pip install --upgrade pip; "
                f"{shlex.quote(venv_python)} -m pip install -r {shlex.quote(remote_reqs_path)}"
            )
        else:
            pip_cmd = (
                f"{shlex.quote(venv_python)} -m pip install --upgrade pip; "
                f"{shlex.quote(venv_python)} -m pip install -r {shlex.quote(remote_reqs_path)}"
            )
        res_pip = ssh_run(remote_config, pip_cmd)
        st.session_state["last_remote_cmd"] += "\n" + pip_cmd
        st.session_state["last_remote_stdout"] += "\n" + res_pip.stdout
        st.session_state["last_remote_stderr"] += "\n" + res_pip.stderr
        if res_pip.returncode != 0:
            st.session_state["last_error"] = f"Pip install failed: {res_pip.stderr}"
            st.session_state["training_running"] = False
            return

        # 4) Копируем данные, если выбрано (по умолчанию True)
        copy_data = remote_config.get("copy_data", True)
        if copy_data and data_dir.exists():
            res_scp_data = scp_to_remote(remote_config, data_dir, shlex.quote(remote_data_dir), recursive=True)
            st.session_state["last_remote_cmd"] += f"\nscp data -> {remote_data_dir}"
            st.session_state["last_remote_stdout"] += f"\n{res_scp_data.stdout}"
            st.session_state["last_remote_stderr"] += f"\n{res_scp_data.stderr}"
            if res_scp_data.returncode != 0:
                st.session_state["last_error"] = f"SCP data failed: {res_scp_data.stderr}"
                st.session_state["training_running"] = False
                return

        # 5) Копируем ключ, если есть
        if secret_key_path.exists():
            res_scp_key = scp_to_remote(remote_config, secret_key_path, shlex.quote(remote_secret_path))
            st.session_state["last_remote_cmd"] += f"\nscp key -> {remote_secret_path}"
            st.session_state["last_remote_stdout"] += f"\n{res_scp_key.stdout}"
            st.session_state["last_remote_stderr"] += f"\n{res_scp_key.stderr}"
            if res_scp_key.returncode != 0:
                st.session_state["last_error"] = f"SCP key failed: {res_scp_key.stderr}"
                st.session_state["training_running"] = False
                return

        # 6) Запускаем обучение
        dedup_flag = "--deduplicate" if deduplicate else "--no-deduplicate"
        fp16_flag = "--fp16" if use_fp16 else ""
        bf16_flag = "--bf16" if use_bf16 else ""
        approve_flag = "--approve-dlp" if approve_dlp else ""
        dlp_flag = "--enable-dlp" if dlp_enabled else ""
        crypto_flag = "--use-crypto" if use_crypto else ""

        runner_cmd_part = (
            f"{shlex.quote(venv_python)} {shlex.quote(remote_runner_path)} "
            f"--data-dir {shlex.quote(remote_data_dir)} --output-dir {shlex.quote(remote_output_dir)} --model {shlex.quote(model_name)} "
            f"--epochs {epochs} --batch-size {batch_size} --max-length {max_length} --learning-rate {learning_rate} "
            f"--lora-r {lora_r} --lora-alpha {lora_alpha} --lora-dropout {lora_dropout} "
            f"--eval-split {eval_split} --chunk-chars {chunk_chars} {dedup_flag} {fp16_flag} {bf16_flag} "
            f"{approve_flag} {dlp_flag} {crypto_flag} --secret-key-path {shlex.quote(remote_secret_path)}"
        )
        train_cmd = runner_cmd_part
        res_train = ssh_run(remote_config, train_cmd)
        st.session_state["last_remote_cmd"] += "\n" + train_cmd
        st.session_state["last_remote_stdout"] += "\n" + res_train.stdout
        st.session_state["last_remote_stderr"] += "\n" + res_train.stderr

        if res_train.returncode == 0:
            st.session_state["last_result"] = {"status": "completed", "output": res_train.stdout}
            st.session_state["last_finished_ts"] = time.time()
        else:
            st.session_state["last_error"] = f"Ошибка удалённого обучения: {res_train.stderr}"
            st.session_state["training_running"] = False
            return

    except Exception as exc:  # noqa: BLE001
        st.session_state["last_error"] = f"Ошибка подключения к удалённой инфраструктуре: {exc}"
    finally:
        # Пытаемся забрать audit.log с удалённой машины в локальный output_dir
        try:
            local_output_dir = output_dir if output_dir else DEFAULT_OUTPUT_DIR
            local_output_dir.mkdir(parents=True, exist_ok=True)
            remote_log_path = f"{remote_config['work_dir']}/outputs/audit.log"
            local_log_path = local_output_dir / "audit.log"
            fetch_remote_audit_log(remote_config, remote_log_path, local_log_path)
        except Exception:
            # уже логируем в fetch_remote_audit_log
            pass
        st.session_state["training_running"] = False


def main_ui() -> None:
    ensure_dirs()
    st.title("GigaFlex — LoRA fine-tuning")

    @st.cache_resource
    def get_global_stop_event():
        return threading.Event()

    global_stop_event = get_global_stop_event()
    # единожды на холодном старте останавливаем возможные старые тренинги
    if "boot_reset_done" not in st.session_state:
        global_stop_event.set()
        st.session_state["boot_reset_done"] = True

    defaults = {
        "training_running": False,
        "last_error": None,
        "stop_event": None,
        "infer_pipeline": None,
        "infer_model_id": None,
        "infer_adapter": None,
        "last_result": None,
        "last_finished_ts": None,
        "params_ready": True,
        "pending_params": {
            "epochs": 1,
            "batch_size": 2,
            "max_length": 512,
            "learning_rate": 2e-4,
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "eval_split": 0.1,
            "secret_key_path": str(DEFAULT_OUTPUT_DIR / "secret.key"),
            "output_dir": str(DEFAULT_OUTPUT_DIR),
        },
        "preset_active": "Сбалансированный",
        "current_output_dir": str(DEFAULT_OUTPUT_DIR),
        "last_poll_ts": 0.0,
        "stop_requested": False,
        "data_mode": "Сырые файлы (.txt/.jsonl)",
        "ready_dataset_dir": str(DEFAULT_DATA_DIR),
        "data_dir": str(DEFAULT_DATA_DIR),
        "dlp_enabled": True,
        "chunk_chars": 1200,
        "deduplicate": True,
        "prefill_model_name": DEFAULT_MODEL,
        "last_remote_cmd": "",
        "last_remote_stdout": "",
        "last_remote_stderr": "",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    # ensure preset keys exist
    for preset_vals in LORA_PRESETS.values():
        for k, v in preset_vals.items():
            st.session_state.setdefault(k, v)

    tabs = st.tabs(["Модели", "Данные", "Обучение", "Логи", "Чат с моделью", "API"])

    # ---------- МОДЕЛИ ----------
    with tabs[0]:
        st.subheader("Модели")
        source_choice = st.radio("Источник модели", ["HuggingFace", "Локальная"], horizontal=True)
        if source_choice == "HuggingFace":
            model_default = st.session_state.get("prefill_model_name", DEFAULT_MODEL)
            hf_model_id = st.text_input("HF repo id", value=model_default, key="model_name_input", help="Например Qwen/Qwen2.5-0.5B-Instruct")
            with st.expander("Скачать модель с HF"):
                hf_revision = st.text_input("Ревизия (опционально)", value="")
                hf_cache = st.text_input("Кэш-директория (опционально)", value="")
                progress_ph = st.empty()
                status_ph = st.empty()
                if st.button("Скачать", type="primary", use_container_width=True):
                    try:
                        progress_bar = progress_ph.progress(0.0, text="Начинаем загрузку...")

                        def _cb(done: int, total: int, filename: str) -> None:
                            pct = done / max(total, 1)
                            progress_bar.progress(pct, text=f"{done}/{total} · {filename}")
                            status_ph.write(f"Скачиваем: {filename}")

                        target = download_model_with_progress(
                            hf_model_id,
                            cache_dir=Path(hf_cache) if hf_cache else None,
                            revision=hf_revision or None,
                            progress_cb=_cb,
                        )
                        progress_bar.progress(1.0, text="Готово")
                        status_ph.success(f"Скачано в {target}")
                        st.session_state["prefill_model_name"] = str(target)
                        rerun_if_possible()
                    except Exception as exc:  # noqa: BLE001
                        progress_ph.empty()
                        status_ph.error(f"Ошибка скачивания: {exc}")
            model_name = hf_model_id
        else:
            local_dir = st.text_input("Путь к локальной модели", value=str(Path.cwd()), help="Укажите директорию с моделью/весами")
            model_name = local_dir

    # ---------- ДАННЫЕ ----------
    with tabs[1]:
        st.subheader("Данные")
        data_mode = st.radio(
            "Источник данных",
            ["Сырые файлы (.txt/.jsonl)", "Готовый датасет (папка)"],
            key="data_mode",
            horizontal=True,
            help="Выберите: загрузить сырые тексты и дать системе их нарезать/почистить, или указать готовую папку с датасетом.",
        )
        if data_mode == "Сырые файлы (.txt/.jsonl)":
            st.session_state["data_dir"] = str(DEFAULT_DATA_DIR)
            st.session_state["chunk_chars"] = 1200
            st.session_state["deduplicate"] = True
            st.write(f"Каталог загрузки (сырые данные): {DEFAULT_DATA_DIR}")
            uploaded = st.file_uploader("Загрузите .txt или .jsonl", accept_multiple_files=True, help="Файлы будут сохранены в каталог данных")
            if uploaded:
                for file in uploaded:
                    target = DEFAULT_DATA_DIR / file.name
                    target.write_bytes(file.getbuffer())
                st.success(f"Загружено {len(uploaded)} файлов")
        else:
            ready_dir = st.text_input(
                "Путь к готовому датасету (папка)",
                value=st.session_state.get("ready_dataset_dir", str(DEFAULT_DATA_DIR)),
                key="ready_dataset_dir",
                help="Папка с уже подготовленными .txt/.jsonl. Мы просто их возьмём без загрузки.",
            )
            st.session_state["data_dir"] = ready_dir
            st.session_state["chunk_chars"] = 0  # не нарезаем
            st.session_state["deduplicate"] = False  # не дедуплицируем
            ready_path = Path(ready_dir)
            if not ready_path.exists():
                st.warning("Путь не найден — проверьте, что каталог существует.")
            else:
                st.info(f"Используем готовый датасет из: {ready_path}")

    # ---------- ОБУЧЕНИЕ ----------
    with tabs[2]:
        st.subheader("Обучение")

        # Логи удалённого запуска — показываем всегда, если что-то есть
        has_remote_logs = bool(
            st.session_state.get("last_remote_cmd")
            or st.session_state.get("last_remote_stdout")
            or st.session_state.get("last_remote_stderr")
        )
        with st.expander("Логи удалённого запуска", expanded=has_remote_logs):
            if has_remote_logs:
                if st.session_state.get("last_remote_cmd"):
                    st.markdown("**Команды:**")
                    st.code(st.session_state["last_remote_cmd"], language="bash")
                if st.session_state.get("last_remote_stdout"):
                    st.markdown("**stdout:**")
                    st.code(st.session_state["last_remote_stdout"], language="text")
                if st.session_state.get("last_remote_stderr"):
                    st.markdown("**stderr:**")
                    st.code(st.session_state["last_remote_stderr"], language="text")
            else:
                st.info("Пока нет логов удалённого запуска. Запустите обучение на удалённой инфраструктуре.")
            if st.button("Обновить логи", key="refresh_remote_logs"):
                rerun_if_possible()

        # Окно настроек в одном месте
        with st.expander("Окно настроек обучения", expanded=False):
            with st.form("train_params_form"):
                preset_choice = st.selectbox(
                    "Выберите пресет",
                    list(LORA_PRESETS.keys()),
                    index=list(LORA_PRESETS.keys()).index(st.session_state["preset_active"]),
                    help="Быстрый выбор набора гиперпараметров",
                )
                base_params = dict(st.session_state["pending_params"])
                base_params.update(LORA_PRESETS.get(preset_choice, {}))
                col_left, col_right = st.columns(2)
                with col_left:
                    epochs = st.number_input("Эпохи", min_value=1, max_value=10, value=base_params.get("epochs", 1), key="epochs", help="Сколько проходов по датасету")
                    batch_size = st.number_input(
                        "Размер батча",
                        min_value=1,
                        max_value=8,
                        value=base_params.get("batch_size", 2),
                        key="batch_size",
                        help="Уменьшите для экономии памяти/CPU/GPU",
                    )
                    max_length = st.number_input(
                        "Макс. длина последовательности",
                        min_value=64,
                        max_value=2048,
                        value=base_params.get("max_length", 512),
                        step=64,
                        key="max_length",
                        help="Больше — лучше контекст, но медленнее/дороже",
                    )
                    learning_rate = st.number_input(
                        "Скорость обучения (lr)",
                        min_value=1e-5,
                        max_value=1e-2,
                        value=base_params.get("learning_rate", 2e-4),
                        format="%.5f",
                        step=1e-5,
                        key="learning_rate",
                        help="По умолчанию 2e-4, уменьшайте при нестабильности",
                    )
                with col_right:
                    lora_r = st.number_input("LoRA r", min_value=1, max_value=128, value=base_params.get("lora_r", 8), key="lora_r", help="Размер ранга LoRA")
                    lora_alpha = st.number_input(
                        "LoRA alpha",
                        min_value=1,
                        max_value=256,
                        value=base_params.get("lora_alpha", 16),
                        key="lora_alpha",
                        help="Чем больше alpha, тем сильнее влияние LoRA",
                    )
                    lora_dropout = st.number_input(
                        "LoRA dropout",
                        min_value=0.0,
                        max_value=0.5,
                        value=base_params.get("lora_dropout", 0.05),
                        format="%.3f",
                        step=0.01,
                        key="lora_dropout",
                        help="Регуляризация LoRA",
                    )
                    eval_split = st.slider(
                        "Доля валидации",
                        min_value=0.05,
                        max_value=0.3,
                        value=base_params.get("eval_split", 0.1),
                        step=0.05,
                        key="eval_split",
                        help="Часть данных для проверки качества",
                    )
                    secret_key_path = st.text_input(
                        "Путь для ключа шифрования",
                        value=base_params.get("secret_key_path", str(DEFAULT_OUTPUT_DIR / "secret.key")),
                        help="Файл с ключом Fernet; создастся автоматически, если нет",
                    )
                    output_dir = st.text_input(
                        "Каталог вывода (output_dir)",
                        value=base_params.get("output_dir", str(DEFAULT_OUTPUT_DIR)),
                        help="Куда сохраняются логи/артефакты обучения",
                    )
                submitted = st.form_submit_button("Сохранить параметры")
                if submitted:
                    st.session_state["preset_active"] = preset_choice
                    st.session_state["pending_params"] = {
                        "epochs": epochs,
                        "batch_size": batch_size,
                        "max_length": max_length,
                        "learning_rate": learning_rate,
                        "lora_r": lora_r,
                        "lora_alpha": lora_alpha,
                        "lora_dropout": lora_dropout,
                        "eval_split": eval_split,
                        "secret_key_path": secret_key_path,
                        "output_dir": output_dir,
                    }
                    st.session_state["current_output_dir"] = output_dir
                    st.session_state["params_ready"] = True
                    st.success("Параметры сохранены")

        st.markdown("**Шаг 2. Подтвердите политики и запустите**")
        if st.session_state["params_ready"]:
            p = st.session_state["pending_params"]
            selected_data_dir = Path(st.session_state.get("data_dir", str(DEFAULT_DATA_DIR)))
            dlp_enabled = st.checkbox(
                "DLP-проверка данных",
                value=st.session_state.get("dlp_enabled", True),
                help="Включите, чтобы сканировать данные на PII/секреты. Отключите, если доверяете датасету.",
            )
            st.session_state["dlp_enabled"] = dlp_enabled
            use_fp16 = st.checkbox(
                "fp16 (float16)",
                value=True,
                help=(
                    "При включении: память ~вдвое меньше и шаги быстрее, но точность ниже, чем в стандартном FP32. "
                    "Нужно: GPU с поддержкой FP16. На CPU не работает; на старых GPU возможны NaN/скачки."
                ),
            )
            use_bf16 = st.checkbox(
                "bf16 (bfloat16)",
                value=False,
                help=(
                    "При включении: экономия памяти и ускорение почти как у fp16, но стабильность ближе к FP32. "
                    "Нужно: современный GPU с BF16 (A100/4090/TPU). На CPU и старых GPU обычно не работает."
                ),
            )
            if dlp_enabled:
                approve_dlp = st.checkbox(
                    "Продолжить при DLP срабатываниях (approve)",
                    value=False,
                    help="Разрешить обучение даже при найденных нарушениях (после ручной проверки).",
                )
            else:
                approve_dlp = False
                st.info("DLP отключена — сканирование пропущено, данные сразу пойдут в обучение.")
            use_crypto = st.checkbox("Шифровать артефакты", value=True)

            # Выбор места выполнения обучения
            execution_mode = st.radio(
                "Место выполнения обучения",
                ["Локально (на этом сервере)", "На удалённой инфраструктуре"],
                key="execution_mode",
                horizontal=True,
                help="Выберите, где запускать обучение: локально на сервере, где развёрнут UI, или на удалённой инфраструктуре",
            )

            # Настройки подключения к удалённой инфраструктуре
            remote_config = None
            if execution_mode == "На удалённой инфраструктуре":
                with st.expander("Настройки подключения к удалённой инфраструктуре", expanded=True):
                    remote_host = st.text_input("Хост", value=st.session_state.get("remote_host", ""), key="remote_host")
                    remote_port = st.number_input("Порт SSH", min_value=1, max_value=65535, value=st.session_state.get("remote_port", 22), key="remote_port")
                    remote_user = st.text_input("Пользователь", value=st.session_state.get("remote_user", ""), key="remote_user")
                    remote_key_path = st.text_input("Путь к SSH ключу", value=st.session_state.get("remote_key_path", ""), key="remote_key_path")
                    remote_work_dir = st.text_input(
                        "Рабочая директория на удалённом сервере",
                        value=st.session_state.get("remote_work_dir", "/tmp/gigaflex"),
                        key="remote_work_dir",
                        help="Абсолютный путь, где будут храниться data/outputs и временные файлы runner/requirements. Пример: /home/user/gigaflex_run",
                    )
                    remote_venv = st.text_input(
                        "Путь к виртуальному окружению (опционально)",
                        value=st.session_state.get("remote_venv", ""),
                        key="remote_venv",
                        help="Пример: /home/user/gigaflex_venv (активация через '. venv/bin/activate')",
                    )
                    copy_model = st.checkbox(
                        "Копировать модель (если указан локальный путь к модели)",
                        value=st.session_state.get("remote_copy_model", True),
                        help="Если model_name — локальная папка, отправим её на сервер в work_dir/model. Для HF id — не копируем, будет использоваться id.",
                    )
                    
                    remote_work_dir_stripped = remote_work_dir.strip()
                    remote_venv_stripped = remote_venv.strip()
                    if remote_host and remote_user and remote_work_dir_stripped:
                        remote_config = {
                            "host": remote_host,
                            "port": remote_port,
                            "user": remote_user,
                            "key_path": remote_key_path if remote_key_path else None,
                            "work_dir": remote_work_dir_stripped,
                            "venv": remote_venv_stripped if remote_venv_stripped else None,
                            "copy_model": copy_model,
                        }
                        st.session_state["remote_config"] = remote_config
                        st.session_state["remote_copy_model"] = copy_model
                    else:
                        st.warning("Заполните обязательные поля: хост, пользователь и рабочая директория")

            if st.button("Старт обучения", type="primary", use_container_width=True, disabled=st.session_state["training_running"]):
                execution_mode = st.session_state.get("execution_mode", "Локально (на этом сервере)")
                
                if execution_mode == "На удалённой инфраструктуре":
                    remote_config = st.session_state.get("remote_config")
                    if not remote_config or not remote_config.get("host") or not remote_config.get("user"):
                        st.error("Заполните настройки подключения к удалённой инфраструктуре.")
                    else:
                        global_stop_event.clear()
                        st.session_state["training_running"] = True
                        st.session_state["last_error"] = None
                        st.session_state["stop_event"] = threading.Event()
                        st.session_state["stop_requested"] = False
                        combined_stop = CombinedStopEvent(st.session_state["stop_event"], global_stop_event)
                        ctx = get_script_run_ctx()
                        thread = threading.Thread(
                            target=run_remote_training_thread,
                            args=(
                                remote_config,
                                selected_data_dir,
                                Path(p["output_dir"]),
                                model_name,
                                p["epochs"],
                                p["batch_size"],
                                p["max_length"],
                                p["learning_rate"],
                                p["lora_r"],
                                p["lora_alpha"],
                                p["lora_dropout"],
                                p["eval_split"],
                                st.session_state.get("chunk_chars", 1200),
                                st.session_state.get("deduplicate", True),
                                use_fp16,
                                use_bf16,
                                approve_dlp,
                                dlp_enabled,
                                use_crypto,
                                Path(p["secret_key_path"]),
                                combined_stop,
                            ),
                            daemon=True,
                        )
                        if ctx:
                            add_script_run_ctx(thread, ctx)
                        thread.start()
                        st.session_state["training_thread"] = thread
                        st.info("Обучение запущено на удалённой инфраструктуре. Мониторинг через SSH.")
                else:
                    # Локальное выполнение
                    global_stop_event.clear()
                    st.session_state["training_running"] = True
                    st.session_state["last_error"] = None
                    st.session_state["stop_event"] = threading.Event()
                    st.session_state["stop_requested"] = False
                    combined_stop = CombinedStopEvent(st.session_state["stop_event"], global_stop_event)
                    ctx = get_script_run_ctx()
                    if not selected_data_dir.exists():
                        st.error("Каталог данных не найден. Проверьте путь во вкладке «Данные».")
                        st.session_state["training_running"] = False
                    else:
                        thread = threading.Thread(
                            target=run_training_thread,
                            args=(
                                selected_data_dir,
                                Path(p["output_dir"]),
                                model_name,
                                p["epochs"],
                                p["batch_size"],
                                p["max_length"],
                                p["learning_rate"],
                                p["lora_r"],
                                p["lora_alpha"],
                                p["lora_dropout"],
                                p["eval_split"],
                                st.session_state.get("chunk_chars", 1200),
                                st.session_state.get("deduplicate", True),
                                use_fp16,
                                use_bf16,
                                approve_dlp,
                                dlp_enabled,
                                use_crypto,
                                Path(p["secret_key_path"]),
                                combined_stop,
                            ),
                            daemon=True,
                        )
                        if ctx:
                            add_script_run_ctx(thread, ctx)
                        thread.start()
                        st.session_state["training_thread"] = thread
            # Метрики и управление прямо здесь (переносим из вкладки логов)
            log_path_local = Path(st.session_state.get("current_output_dir", str(DEFAULT_OUTPUT_DIR))) / "audit.log"
            metrics = read_metrics_from_audit(log_path_local)
            plot_metrics(metrics)
            progress_info_local = read_progress_from_audit(log_path_local)
            if progress_info_local["total_steps"]:
                st.progress(
                    progress_info_local["pct"],
                    text=f"Прогресс: {progress_info_local['last_step']}/{progress_info_local['total_steps']} шагов",
                )
            if st.session_state["training_running"]:
                col_refresh, col_stop = st.columns(2)
                with col_refresh:
                    if st.button("Обновить метрики", use_container_width=True):
                        rerun_if_possible()
                with col_stop:
                    if st.button("Остановить обучение", type="secondary", use_container_width=True):
                        if st.session_state.get("stop_event"):
                            st.session_state["stop_event"].set()
                        global_stop_event.set()
                        st.session_state["stop_requested"] = True
                        st.session_state["training_running"] = False
                        st.info("Остановка обучения запрошена.")
            else:
                # Показываем логи удалённого запуска всегда, если они есть
                if st.session_state.get("last_remote_cmd") or st.session_state.get("last_remote_stdout") or st.session_state.get("last_remote_stderr"):
                    with st.expander("Логи удалённого запуска", expanded=False):
                        if st.session_state.get("last_remote_cmd"):
                            st.code(st.session_state["last_remote_cmd"], language="bash")
                        if st.session_state.get("last_remote_stdout"):
                            st.markdown("**stdout:**")
                            st.code(st.session_state["last_remote_stdout"], language="text")
                        if st.session_state.get("last_remote_stderr"):
                            st.markdown("**stderr:**")
                            st.code(st.session_state["last_remote_stderr"], language="text")

                if st.session_state.get("last_finished_ts"):
                    st.success("Обучение завершено. Можно запускать новое.")
                    if st.session_state.get("last_result"):
                        st.json(st.session_state["last_result"])
                    
                    # Кнопки сохранения адаптера и полной модели
                    current_output_dir = Path(st.session_state.get("current_output_dir", str(DEFAULT_OUTPUT_DIR)))
                    adapter_path = current_output_dir / "adapter"
                    model_name = st.session_state.get("model_name_main", DEFAULT_MODEL)
                    
                    if adapter_path.exists():
                        st.markdown("---")
                        st.markdown("**Сохранение результатов обучения:**")
                        
                        # Сохранение адаптера
                        st.markdown("**1. Сохранить адаптер:**")
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            adapter_name = st.text_input(
                                "Имя адаптера",
                                value="",
                                key="save_adapter_name",
                                placeholder="например: medical_lora, legal_lora",
                                help="Введите уникальное имя для сохранения адаптера. Он будет сохранён в папке adapters и доступен для использования в чате.",
                            )
                        with col2:
                            save_disabled = not adapter_name.strip() or adapter_name.strip() in [d.name for d in DEFAULT_ADAPTERS_DIR.iterdir() if d.is_dir()]
                            if st.button("Сохранить адаптер", key="save_adapter_btn", use_container_width=True, disabled=save_disabled):
                                try:
                                    saved_path = save_adapter_with_name(adapter_path, adapter_name.strip())
                                    st.success(f"✅ Адаптер сохранён: {saved_path}")
                                    st.session_state["save_adapter_name"] = ""  # Очищаем поле
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Ошибка при сохранении адаптера: {e}")
                        
                        if adapter_name.strip() and adapter_name.strip() in [d.name for d in DEFAULT_ADAPTERS_DIR.iterdir() if d.is_dir()]:
                            st.warning(f"⚠️ Адаптер с именем '{adapter_name.strip()}' уже существует. Выберите другое имя.")
                        
                        # Сохранение полной модели
                        st.markdown("**2. Сохранить полную модель (для API и агентов):**")
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            full_model_name = st.text_input(
                                "Имя модели",
                                value="",
                                key="save_full_model_name",
                                placeholder="например: medical_model, legal_model",
                                help="Сохранит полную модель (базовая + адаптер объединённые) в папке models. Модель можно использовать через API или подключить к агенту.",
                            )
                        with col2:
                            models_dir = Path("ui_data/models")
                            models_dir.mkdir(parents=True, exist_ok=True)
                            save_model_disabled = not full_model_name.strip() or (models_dir / full_model_name.strip()).exists()
                            if st.button("Сохранить модель", key="save_full_model_btn", use_container_width=True, disabled=save_model_disabled):
                                try:
                                    with st.spinner("Объединяю модель с адаптером и сохраняю..."):
                                        saved_model_path = save_full_model_with_adapter(
                                            model_name,
                                            adapter_path,
                                            full_model_name.strip(),
                                        )
                                    st.success(f"✅ Полная модель сохранена: {saved_model_path}")
                                    st.info(f"💡 Для запуска API сервера используйте команду:\n```bash\npython api_server.py --model {full_model_name.strip()}\n```")
                                    st.session_state["save_full_model_name"] = ""  # Очищаем поле
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Ошибка при сохранении модели: {e}")
                        
                        if full_model_name.strip() and (models_dir / full_model_name.strip()).exists():
                            st.warning(f"⚠️ Модель с именем '{full_model_name.strip()}' уже существует. Выберите другое имя.")
                    
                # кнопка сразу для нового запуска (сохраняет параметры)
                if st.button("Запустить новое обучение", use_container_width=True):
                    st.session_state["training_running"] = False
                    st.session_state["last_error"] = None
                    st.session_state["last_result"] = None
                    st.session_state["last_finished_ts"] = None
                    st.session_state["stop_event"] = None
                    rerun_if_possible()
        else:
            st.info("Сначала сохраните параметры (Шаг 1).")

    # ---------- ЛОГИ ----------
    with tabs[3]:
        st.subheader("Логи")
        log_path = Path(st.session_state.get("current_output_dir", str(DEFAULT_OUTPUT_DIR))) / "audit.log"
        if st.session_state.get("last_error"):
            st.error(f"Ошибка: {st.session_state['last_error']}")
        with st.expander("События аудита (последние)"):
            events = read_audit_tail(log_path, limit=50)
            if not events:
                st.write("Пока нет событий.")
            else:
                st.json(events)
        if st.button("Обновить логи", use_container_width=True):
            rerun_if_possible()

    # ---------- ЧАТ С МОДЕЛЬЮ ----------
    with tabs[4]:
        st.subheader("Чат с моделью (базовая или с адаптерами)")
        infer_base = st.text_input("Базовая модель для чата", value=st.session_state.get("model_name_main", DEFAULT_MODEL), key="infer_base_model")
        
        # Инициализация списка адаптеров в session_state
        if "infer_adapters" not in st.session_state:
            st.session_state["infer_adapters"] = []
        
        st.markdown("**LoRA адаптеры (можно выбрать несколько):**")
        if len(st.session_state.get("infer_adapters", [])) > 1:
            st.info("ℹ️ При выборе нескольких адаптеров они применяются **параллельно** (adapter composition): выходы всех адаптеров суммируются, что позволяет комбинировать разные навыки. Адаптеры должны быть совместимы (обучены на совместимых задачах или нацелены на разные модули модели).")
        
        # Показываем сохранённые адаптеры для быстрого выбора
        saved_adapters = [d.name for d in DEFAULT_ADAPTERS_DIR.iterdir() if d.is_dir()] if DEFAULT_ADAPTERS_DIR.exists() else []
        if saved_adapters:
            st.markdown("**Сохранённые адаптеры:**")
            selected_saved = st.multiselect(
                "Выберите сохранённые адаптеры",
                options=saved_adapters,
                key="selected_saved_adapters",
                help="Выберите один или несколько сохранённых адаптеров для быстрого добавления",
            )
            if selected_saved:
                if st.button("Добавить выбранные адаптеры", key="add_saved_adapters"):
                    for adapter_name in selected_saved:
                        adapter_path = str(DEFAULT_ADAPTERS_DIR / adapter_name)
                        if adapter_path not in st.session_state["infer_adapters"]:
                            st.session_state["infer_adapters"].append(adapter_path)
                    st.rerun()
            st.markdown("---")
        
        # Отображение текущих адаптеров
        adapters_to_remove = []
        for idx, adapter_path in enumerate(st.session_state["infer_adapters"]):
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                st.text_input(
                    f"Адаптер {idx + 1}",
                    value=adapter_path,
                    key=f"adapter_{idx}",
                    disabled=True,
                )
            with col2:
                if st.button("Удалить", key=f"remove_{idx}", use_container_width=True):
                    adapters_to_remove.append(idx)
        
        # Удаляем адаптеры (в обратном порядке, чтобы индексы не сбились)
        for idx in sorted(adapters_to_remove, reverse=True):
            st.session_state["infer_adapters"].pop(idx)
            st.rerun()
        
        # Добавление нового адаптера: только загрузка zip
        st.markdown("**Добавить адаптер:**")
        uploaded_zip = st.file_uploader(
            "Загрузите архив адаптера (adapter.zip)",
            type=["zip"],
            key="adapter_zip_uploader",
            help="Загрузите zip с адаптером (как генерируется после обучения). Он будет сохранён в ui_data/adapters и добавлен в список.",
        )

        if uploaded_zip is not None:
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp_file:
                    tmp_file.write(uploaded_zip.getvalue())
                    tmp_zip_path = Path(tmp_file.name)

                target_dir = DEFAULT_ADAPTERS_DIR / Path(uploaded_zip.name).stem
                if target_dir.exists():
                    st.warning(f"⚠️ Адаптер с именем '{target_dir.name}' уже существует. Переименуйте архив и загрузите снова.")
                else:
                    target_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(tmp_zip_path, "r") as zf:
                        zf.extractall(target_dir)

                    adapter_config = target_dir / "adapter_config.json"
                    adapter_model = target_dir / "adapter_model.safetensors"
                    if adapter_config.exists() or adapter_model.exists() or (target_dir / "adapter_model.bin").exists():
                        st.session_state["infer_adapters"].append(str(target_dir))
                        st.success(f"✅ Адаптер загружен и добавлен: {target_dir}")
                        st.rerun()
                    else:
                        st.warning(f"В архиве не найдены файлы адаптера в {target_dir}")
                tmp_zip_path.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ошибка при загрузке адаптера: {exc}")
        else:
            st.info("Загрузите архив adapter.zip, чтобы добавить адаптер.")
        
        if len(st.session_state["infer_adapters"]) == 0:
            st.info("Оставьте список пустым для использования базовой модели без адаптеров")
        
        max_new = st.slider("Максимум новых токенов", min_value=16, max_value=512, value=128, step=16)
        temperature = st.slider("Температура", min_value=0.1, max_value=1.5, value=0.7, step=0.1)
        top_p = st.slider("Top-p", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
        if st.button("Обратиться к модели", use_container_width=True):
            try:
                adapter_paths = None
                if st.session_state["infer_adapters"]:
                    adapter_paths = [Path(p) for p in st.session_state["infer_adapters"]]
                    # Проверяем существование всех адаптеров
                    for adapter_path in adapter_paths:
                        if not adapter_path.exists():
                            st.error(f"Адаптер не найден: {adapter_path}")
                            raise ValueError(f"Адаптер не найден: {adapter_path}")
                
                model, tok = load_inference_model(infer_base, adapter_paths)
                st.session_state["infer_model_id"] = infer_base
                st.session_state["infer_adapters_loaded"] = [str(p) for p in adapter_paths] if adapter_paths else []
                st.session_state["infer_pipeline"] = pipeline(
                    "text-generation",
                    model=model,
                    tokenizer=tok,
                    device=0 if torch.cuda.is_available() else -1,
                )
                adapter_info = f" с {len(adapter_paths)} адаптерами" if adapter_paths else " (базовая)"
                st.success(f"Модель готова{adapter_info} — можно отправлять запросы.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Не удалось обратиться к модели: {exc}")

        infer_pipe = st.session_state.get("infer_pipeline")
        if infer_pipe is None:
            st.info("Обратитесь к модели, чтобы отправить запрос.")
        else:
            prompt = st.text_area("Запрос к модели", value="Привет, расскажи кратко о GigaFlex.")
            if st.button("Отправить", use_container_width=True):
                try:
                    with st.spinner("Генерируем..."):
                        out = infer_pipe(
                            prompt,
                            max_new_tokens=max_new,
                            temperature=temperature,
                            top_p=top_p,
                            do_sample=True,
                            num_return_sequences=1,
                        )
                    st.write(out[0]["generated_text"])
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Ошибка генерации: {exc}")

    # ---------- API ----------
    with tabs[5]:
        st.subheader("API для доступа к моделям")
        st.markdown("""
        ### Использование API сервера
        
        После сохранения полной модели вы можете запустить API сервер для доступа к модели через REST API.
        Это позволяет использовать модель в агентах, других приложениях и через HTTP запросы.
        """)
        
        # Список сохранённых моделей
        models_dir = Path("ui_data/models")
        if models_dir.exists():
            saved_models = [d.name for d in models_dir.iterdir() if d.is_dir()]
            if saved_models:
                st.markdown("**Сохранённые модели:**")
                for model_name in saved_models:
                    st.code(f"ui_data/models/{model_name}", language="text")
            else:
                st.info("Пока нет сохранённых моделей. Сохраните модель после обучения.")
        else:
            st.info("Пока нет сохранённых моделей. Сохраните модель после обучения.")
        
        st.markdown("---")
        st.markdown("### Запуск API сервера")
        
        st.code("""
# Запуск API сервера с автоматической загрузкой модели
python api_server.py --model имя_модели --port 8000

# Или запуск без автоматической загрузки (загрузить через API)
python api_server.py --port 8000
        """, language="bash")
        
        st.markdown("---")
        st.markdown("### Примеры использования API")
        
        with st.expander("Примеры запросов", expanded=True):
            st.markdown("""
            **1. Проверка здоровья сервера:**
            ```bash
            curl http://localhost:8000/health
            ```
            
            **2. Список доступных моделей:**
            ```bash
            curl http://localhost:8000/models
            ```
            
            **3. Загрузка модели:**
            ```bash
            curl -X POST http://localhost:8000/load?model_path=имя_модели
            ```
            
            **4. Генерация текста (простой способ):**
            ```bash
            curl -X POST "http://localhost:8000/generate/simple?prompt=Привет&max_new_tokens=50"
            ```
            
            **5. Генерация текста (полный контроль):**
            ```bash
            curl -X POST http://localhost:8000/generate \\
              -H "Content-Type: application/json" \\
              -d '{
                "prompt": "Привет, расскажи о",
                "max_new_tokens": 128,
                "temperature": 0.7,
                "top_p": 0.9
              }'
            ```
            
            **6. Использование в Python:**
            ```python
            import requests
            
            # Загрузить модель
            response = requests.post("http://localhost:8000/load?model_path=имя_модели")
            
            # Генерация
            response = requests.post(
                "http://localhost:8000/generate",
                json={
                    "prompt": "Ваш промпт",
                    "max_new_tokens": 128
                }
            )
            result = response.json()
            print(result["generated_texts"][0])
            ```
            """)
        
        st.markdown("---")
        st.markdown("### Документация API")
        st.info("После запуска сервера полная документация доступна по адресу: http://localhost:8000/docs")


if __name__ == "__main__":
    main_ui()

