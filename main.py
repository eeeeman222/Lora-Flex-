import argparse
from pathlib import Path

from gigaflex.config import AuditConfig, CryptoConfig, DLPPolicy, DataConfig, TrainingConfig
from gigaflex.hf_utils import download_model
from gigaflex.training import LoRATrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GigaFlex LoRA fine-tuning runner")
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory with .txt or .jsonl data")
    parser.add_argument("--model", default="distilgpt2", help="Base model name or path")
    parser.add_argument("--output-dir", default="outputs/lora", type=Path, help="Where to store artifacts")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-split", type=float, default=0.1)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--approve-dlp", action="store_true", help="Override DLP block after manual review")
    parser.add_argument("--fp16", action="store_true", help="Enable fp16")
    parser.add_argument("--bf16", action="store_true", help="Enable bf16")
    parser.add_argument("--no-crypto", action="store_true", help="Disable artifact encryption")
    parser.add_argument("--secret-key-path", type=Path, default=None, help="Path to store/read Fernet key")
    parser.add_argument("--download-model", action="store_true", help="Snapshot model from Hugging Face before training")
    parser.add_argument("--hf-revision", type=str, default=None, help="HF revision/tag/commit to download")
    parser.add_argument("--hf-cache-dir", type=Path, default=None, help="HF cache dir for downloads")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model
    if args.download_model:
        downloaded = download_model(args.model, cache_dir=args.hf_cache_dir, revision=args.hf_revision)
        model_path = str(downloaded)
    data_cfg = DataConfig(data_dir=args.data_dir, max_samples=args.max_samples, eval_split=args.eval_split)
    train_cfg = TrainingConfig(
        model_name_or_path=model_path,
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_seq_length=args.max_length,
        fp16=args.fp16,
        bf16=args.bf16,
    )
    dlp_policy = DLPPolicy()
    audit_cfg = AuditConfig(log_path=Path(args.output_dir) / "audit.log")
    crypto_cfg = None
    if not args.no_crypto:
        crypto_cfg = CryptoConfig(key_path=args.secret_key_path)

    runner = LoRATrainer(
        data_config=data_cfg,
        training_config=train_cfg,
        dlp_policy=dlp_policy,
        audit_config=audit_cfg,
        crypto_config=crypto_cfg,
    )
    metrics = runner.start_training(approve_dlp=args.approve_dlp)
    print("Training complete")
    print(metrics)


if __name__ == "__main__":
    main()

