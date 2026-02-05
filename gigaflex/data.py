import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .audit import AuditLogger
from .config import DLPPolicy, DataConfig
from .dlp import DLPScanner, ScanFinding


def _chunk_text(text: str, max_chars: int) -> List[str]:
    if max_chars <= 0:
        return [text]
    chunks: List[str] = []
    buffer: List[str] = []
    current_len = 0
    for paragraph in text.split("\n"):
        if not paragraph.strip():
            continue
        if current_len + len(paragraph) > max_chars and buffer:
            chunks.append("\n".join(buffer).strip())
            buffer, current_len = [], 0
        buffer.append(paragraph)
        current_len += len(paragraph)
    if buffer:
        chunks.append("\n".join(buffer).strip())
    return chunks or [text]


class DataIngestor:
    def __init__(self, config: DataConfig, scanner: DLPScanner, audit: AuditLogger, policy: DLPPolicy) -> None:
        self.config = config
        self.scanner = scanner
        self.audit = audit
        self.policy = policy

    @staticmethod
    def clear_log(path: Path) -> None:
        if path.exists():
            path.write_text("", encoding="utf-8")

    def _read_text_files(self) -> List[str]:
        texts: List[str] = []
        for path in sorted(self.config.data_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() in {".txt"}:
                texts.append(path.read_text(encoding="utf-8"))
            elif path.suffix.lower() in {".jsonl", ".json"}:
                with path.open("r", encoding="utf-8") as fp:
                    for line in fp:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            text = obj.get("text") or obj.get("instruction")
                            if text and obj.get("output"):
                                text = f"Instruction: {text}\nResponse: {obj['output']}"
                            if not text:
                                continue
                            texts.append(str(text))
                        except json.JSONDecodeError:
                            continue
        return texts

    def load_texts_with_stats(self) -> Tuple[List[str], Dict[str, int]]:
        texts = self._read_text_files()
        stats = {
            "raw_files": 0,
            "raw_texts": len(texts),
            "chunked": 0,
            "deduped": 0,
        }
        expanded: List[str] = []
        for text in texts:
            expanded.extend(_chunk_text(text, self.config.chunk_chars))
        stats["chunked"] = len(expanded)

        if self.config.deduplicate:
            seen = set()
            unique: List[str] = []
            for item in expanded:
                if item not in seen:
                    unique.append(item)
                    seen.add(item)
            expanded = unique
        stats["deduped"] = len(expanded)

        if self.config.max_samples:
            expanded = expanded[: self.config.max_samples]
        return expanded, stats

    def load_texts(self) -> List[str]:
        texts, _ = self.load_texts_with_stats()
        return texts

    def prepare(self, enable_dlp: bool = True) -> Tuple[List[str], List[ScanFinding], List[int], Dict[str, int]]:
        texts, stats = self.load_texts_with_stats()
        findings: List[ScanFinding] = []
        blocked_idxs: List[int] = []
        if enable_dlp:
            findings = self.scanner.scan(texts)
            blocked_idxs = self.scanner.filter_blocking(findings, self.policy.block_severities)

        self.audit.info(
            "data_scanned",
            {
                "total": len(texts),
                "findings": len(findings),
                "blocked": len(blocked_idxs),
                "blocked_indices": blocked_idxs,
                "dlp_enabled": enable_dlp,
            },
        )
        return texts, findings, blocked_idxs, stats

    @staticmethod
    def filter_allowed(texts: Sequence[str], blocked_indices: Sequence[int]) -> List[str]:
        blocked_set = set(blocked_indices)
        return [text for idx, text in enumerate(texts) if idx not in blocked_set]

