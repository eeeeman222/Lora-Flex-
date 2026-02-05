from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class DataConfig:
    data_dir: Path
    max_samples: Optional[int] = None
    chunk_chars: int = 1200
    eval_split: float = 0.1
    deduplicate: bool = True
    block_on_dlp: bool = True


@dataclass
class DLPPolicy:
    block_severities: List[str] = field(default_factory=lambda: ["high"])
    require_manual_approval: bool = True


@dataclass
class TrainingConfig:
    # lightweight модель по умолчанию для быстрых шагов на CPU
    model_name_or_path: str = "distilgpt2"
    output_dir: Path = Path("outputs/lora")
    learning_rate: float = 2e-4
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 1
    max_seq_length: int = 512
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 200
    warmup_steps: int = 0
    weight_decay: float = 0.01
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    bf16: bool = False
    fp16: bool = True


@dataclass
class CryptoConfig:
    enabled: bool = True
    key_path: Optional[Path] = None
    key_env_var: str = "GIGAFLEX_SECRET_KEY"


@dataclass
class AuditConfig:
    log_path: Path = Path("outputs/audit.log")

