import json
import math
import traceback
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .audit import AuditLogger
from .config import AuditConfig, CryptoConfig, DLPPolicy, DataConfig, TrainingConfig
from .crypto import CryptoBox
from .data import DataIngestor
from .dlp import DLPScanner
from .monitor import TrainingMonitorCallback


def _guess_target_modules(model: nn.Module) -> Optional[List[str]]:
    candidates = {"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "c_attn", "fc1", "fc2", "dense"}
    found = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            short = name.split(".")[-1]
            if any(tag in short for tag in candidates):
                found.add(short)
    return sorted(found) or None


def _compute_accuracy(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    labels = labels.reshape(preds.shape)
    mask = labels != -100
    total = np.maximum(mask.sum(), 1)
    correct = (preds == labels) * mask
    accuracy = float(correct.sum() / total)
    return {"accuracy": accuracy}


class LoRATrainer:
    def __init__(
        self,
        data_config: DataConfig,
        training_config: TrainingConfig,
        dlp_policy: DLPPolicy,
        audit_config: Optional[AuditConfig] = None,
        crypto_config: Optional[CryptoConfig] = None,
    ) -> None:
        self.data_config = data_config
        self.training_config = training_config
        self.dlp_policy = dlp_policy
        self.audit_config = audit_config or AuditConfig()
        self.audit = AuditLogger(self.audit_config.log_path)
        self.scanner = DLPScanner()
        self.ingestor = DataIngestor(data_config, self.scanner, self.audit, dlp_policy)
        self.crypto = None
        if crypto_config and crypto_config.enabled:
            self.crypto = CryptoBox(key_env_var=crypto_config.key_env_var, key_path=crypto_config.key_path)

    def start_training(self, approve_dlp: bool = False, stop_event=None, enable_dlp: bool = True) -> Dict[str, float]:
        try:
            # clear audit log for a fresh run
            DataIngestor.clear_log(self.audit_config.log_path)
            print("[GigaFlex] start_training_called")

            self.audit.info(
                "start_training_called",
                {
                    "data_dir": str(self.data_config.data_dir),
                    "output_dir": str(self.training_config.output_dir),
                    "model": self.training_config.model_name_or_path,
                    "eval_split": self.data_config.eval_split,
                },
            )

            # log data dir contents (limited)
            try:
                files = [str(p) for p in sorted(self.data_config.data_dir.glob("*")) if p.is_file()]
                self.audit.info(
                    "data_dir_listing",
                    {"files": files[:50], "total_files": len(files)},
                )
            except Exception as exc:  # noqa: BLE001
                self.audit.info("data_dir_listing_failed", {"error": str(exc)})

            texts, findings, blocked_indices, stats = self.ingestor.prepare(enable_dlp=enable_dlp)
            self.audit.info(
                "data_prep_stats",
                {
                    "raw_texts": stats.get("raw_texts", 0),
                    "chunked": stats.get("chunked", 0),
                    "deduped": stats.get("deduped", 0),
                    "max_samples": self.data_config.max_samples,
                },
            )
            print(f"[GigaFlex] data prepared: {stats.get('deduped', 0)} samples after filtering")

            if enable_dlp:
                if blocked_indices and self.dlp_policy.require_manual_approval and not approve_dlp:
                    self.audit.info(
                        "dlp_block",
                        {"blocked": len(blocked_indices), "findings": len(findings), "message": "Manual approval required"},
                    )
                    raise RuntimeError(
                        f"DLP found {len(blocked_indices)} blocked chunks. "
                        "Pass approve_dlp=True after manual review to continue."
                    )
                if not findings:
                    self.audit.info("dlp_ok", {"message": "DLP enabled, блокировок нет"})
            else:
                self.audit.info("dlp_disabled", {"message": "DLP scan skipped by user"})

            allowed_texts = DataIngestor.filter_allowed(texts, blocked_indices) if enable_dlp and blocked_indices else texts
            if not allowed_texts:
                raise ValueError("No training samples after DLP filtering.")

            self.audit.info(
                "data_approved",
                {
                    "allowed_samples": len(allowed_texts),
                    "blocked_samples": len(blocked_indices),
                    "findings": len(findings),
                    "dlp_enabled": enable_dlp,
                },
            )

            self.audit.info("dataset_prepared", {"samples": len(allowed_texts), "eval_split": self.data_config.eval_split})

            dataset = Dataset.from_dict({"text": allowed_texts})
            split_dataset = dataset.train_test_split(test_size=self.data_config.eval_split, shuffle=True)

            self.audit.info("tokenizer_loading_start", {"model": self.training_config.model_name_or_path})
            tokenizer = AutoTokenizer.from_pretrained(self.training_config.model_name_or_path)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            self.audit.info("tokenizer_loaded", {"pad_token": tokenizer.pad_token, "model": self.training_config.model_name_or_path})
            print("[GigaFlex] tokenizer loaded")

            def tokenize_batch(batch):
                return tokenizer(batch["text"], truncation=True, max_length=self.training_config.max_seq_length)

            tokenized = split_dataset.map(tokenize_batch, batched=True, remove_columns=["text"])
            data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

            self.audit.info("tokenization_finished", {"train": len(tokenized["train"]), "eval": len(tokenized["test"])})

            # estimate total steps (optimizer steps) for progress UI
            train_len = len(tokenized["train"])
            steps_per_epoch = math.ceil(
                train_len
                / max(1, self.training_config.per_device_train_batch_size)
                / max(1, self.training_config.gradient_accumulation_steps)
            )
            total_steps = max(1, steps_per_epoch * self.training_config.num_train_epochs)
            self.audit.info(
                "training_total_steps",
                {"train_samples": train_len, "steps_per_epoch": steps_per_epoch, "total_steps": total_steps},
            )

            self.audit.info("model_loading_start", {"model": self.training_config.model_name_or_path})
            model = AutoModelForCausalLM.from_pretrained(self.training_config.model_name_or_path)
            target_modules = _guess_target_modules(model)
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self.training_config.lora_r,
                lora_alpha=self.training_config.lora_alpha,
                lora_dropout=self.training_config.lora_dropout,
                target_modules=target_modules,
            )
            model = get_peft_model(model, lora_config)
            self.audit.info("model_loaded", {"target_modules": target_modules})
            print("[GigaFlex] model + LoRA loaded")

            # adjust precision based on hardware
            has_cuda = torch.cuda.is_available()
            use_fp16 = self.training_config.fp16 and has_cuda
            use_bf16 = self.training_config.bf16 and has_cuda
            if (self.training_config.fp16 and not has_cuda) or (self.training_config.bf16 and not has_cuda):
                self.audit.info(
                    "precision_adjusted",
                    {"requested_fp16": self.training_config.fp16, "requested_bf16": self.training_config.bf16, "has_cuda": has_cuda},
                )

            self.audit.info(
                "training_args_build_start",
                {
                    "logging_steps": self.training_config.logging_steps,
                    "eval_steps": self.training_config.eval_steps,
                    "save_steps": self.training_config.save_steps,
                    "fp16": use_fp16,
                    "bf16": use_bf16,
                    "has_cuda": has_cuda,
                },
            )
            try:
                import inspect

                sig_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
                kwargs = dict(
                    output_dir=str(self.training_config.output_dir),
                    learning_rate=self.training_config.learning_rate,
                    num_train_epochs=self.training_config.num_train_epochs,
                    per_device_train_batch_size=self.training_config.per_device_train_batch_size,
                    per_device_eval_batch_size=self.training_config.per_device_eval_batch_size,
                    gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
                    evaluation_strategy="steps",
                    logging_steps=self.training_config.logging_steps,
                    eval_steps=self.training_config.eval_steps,
                    save_steps=self.training_config.save_steps,
                    warmup_steps=self.training_config.warmup_steps,
                    weight_decay=self.training_config.weight_decay,
                    fp16=use_fp16,
                    bf16=use_bf16,
                    logging_first_step=True,
                    no_cuda=not has_cuda,
                    report_to=[],
                )
                # backward compatibility for older transformers without evaluation_strategy
                if "evaluation_strategy" not in sig_params:
                    kwargs.pop("evaluation_strategy", None)
                    kwargs.pop("eval_steps", None)
                    self.audit.info("training_args_compat", {"removed": ["evaluation_strategy", "eval_steps"]})
                training_args = TrainingArguments(
                    **kwargs,
                )
            except Exception as exc:  # noqa: BLE001
                self.audit.info("training_args_build_failed", {"error": str(exc)})
                raise
            self.audit.info("training_args_built", {})
            self.training_config.output_dir.mkdir(parents=True, exist_ok=True)
            print("[GigaFlex] training args built")

            monitor = TrainingMonitorCallback(self.audit, total_steps=total_steps, stop_event=stop_event)

            self.audit.info("trainer_init_start", {})
            try:
                trainer = Trainer(
                    model=model,
                    args=training_args,
                    train_dataset=tokenized["train"],
                    eval_dataset=tokenized["test"],
                    tokenizer=tokenizer,
                    data_collator=data_collator,
                    compute_metrics=_compute_accuracy,
                    callbacks=[monitor],
                )
            except Exception as exc:  # noqa: BLE001
                self.audit.info("trainer_init_failed", {"error": str(exc)})
                raise
            print("[GigaFlex] trainer initialized")

            self.audit.info(
                "trainer_built",
                {
                    "logging_steps": self.training_config.logging_steps,
                    "eval_steps": self.training_config.eval_steps,
                    "save_steps": self.training_config.save_steps,
                },
            )

            self.audit.info("train_call_start", {})
            try:
                train_result = trainer.train()
            except KeyboardInterrupt:
                self.audit.info("train_interrupted", {"reason": "stop_requested"})
                print("[GigaFlex] training interrupted by user")
                return {"train": {}, "eval": {}}
            except Exception as exc:  # noqa: BLE001
                self.audit.info("train_call_failed", {"error": str(exc)})
                raise
            print("[GigaFlex] training finished")

            # Сохраняем артефакты сразу после train
            adapter_dir = self.training_config.output_dir / "adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            trainer.model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(self.training_config.output_dir / "tokenizer")

            zip_path = self.training_config.output_dir / "adapter.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file in adapter_dir.rglob("*"):
                    if file.is_file():
                        zf.write(file, file.relative_to(adapter_dir.parent))

            # Затем финальная оценка
            eval_result = trainer.evaluate()

            training_info = {
                "train_metrics": {k: float(v) for k, v in train_result.metrics.items()},
                "eval_metrics": {k: float(v) for k, v in eval_result.items()},
                "model_name": self.training_config.model_name_or_path,
                "samples": len(allowed_texts),
            }
            info_path = self.training_config.output_dir / "training_info.json"
            info_path.write_text(json.dumps(training_info, indent=2), encoding="utf-8")
            print(f"[GigaFlex] artifacts saved to {self.training_config.output_dir}")

            if self.crypto:
                encrypted_zip = self.crypto.encrypt_file(zip_path)
                encrypted_info = self.crypto.encrypt_file(info_path)
                self.audit.info(
                    "artifacts_encrypted",
                    {"adapter": str(encrypted_zip), "training_info": str(encrypted_info)},
                )
                print("[GigaFlex] artifacts encrypted")

            self.audit.info("training_artifacts_saved", {"adapter_dir": str(adapter_dir), "zip": str(zip_path)})
            return {"train": train_result.metrics, "eval": eval_result}
        except Exception as exc:  # noqa: BLE001
            self.audit.info("fatal_error", {"error": str(exc)})
            print("[GigaFlex] fatal error during training")
            traceback.print_exc()
            raise

