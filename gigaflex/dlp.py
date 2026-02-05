import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass
class ScanFinding:
    idx: int
    rule: str
    severity: str
    snippet: str


class DLPScanner:
    """
    Lightweight DLP-lite scanner. Not a replacement for production DLP,
    but catches common PII/secret patterns to block or require approval.
    """

    RULES = {
        "email": (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "medium"),
        "phone": (re.compile(r"\b(?:\+?\d{1,3})?[\s-]?\(?\d{3}\)?[\s-]?\d{3}[\s-]?\d{2,4}\b"), "medium"),
        "card": (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), "high"),
        "secret": (re.compile(r"(?i)(aws_|secret|token|password)[=:]\s*\S+"), "high"),
        "passport": (re.compile(r"\b\d{2}\s?\d{2}\s?\d{6}\b"), "medium"),
    }

    def scan_text(self, text: str, idx: int) -> List[ScanFinding]:
        findings: List[ScanFinding] = []
        for name, (pattern, severity) in self.RULES.items():
            for match in pattern.finditer(text):
                snippet = text[max(0, match.start() - 12) : match.end() + 12]
                findings.append(ScanFinding(idx=idx, rule=name, severity=severity, snippet=snippet.strip()))
        return findings

    def scan(self, texts: Sequence[str]) -> List[ScanFinding]:
        findings: List[ScanFinding] = []
        for i, text in enumerate(texts):
            findings.extend(self.scan_text(text, i))
        return findings

    @staticmethod
    def filter_blocking(findings: Iterable[ScanFinding], blocked: Iterable[str]) -> List[int]:
        blocked_levels = set(blocked)
        return sorted({finding.idx for finding in findings if finding.severity in blocked_levels})

