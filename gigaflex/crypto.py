import os
from pathlib import Path
from typing import Optional

from cryptography.fernet import Fernet


class CryptoBox:
    """
    Thin Fernet wrapper to encrypt artifacts before handing them off.
    """

    def __init__(self, key_env_var: str = "GIGAFLEX_SECRET_KEY", key_path: Optional[Path] = None) -> None:
        self.key_env_var = key_env_var
        self.key_path = key_path
        self._key = self._load_or_create_key()
        self._fernet = Fernet(self._key)

    def _load_or_create_key(self) -> bytes:
        env_val = os.environ.get(self.key_env_var)
        if env_val:
            return env_val.encode()

        if self.key_path and self.key_path.exists():
            return self.key_path.read_bytes()

        key = Fernet.generate_key()
        if self.key_path:
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            self.key_path.write_bytes(key)
        return key

    @property
    def key(self) -> bytes:
        return self._key

    def encrypt_file(self, input_path: Path, suffix: str = ".enc") -> Path:
        data = input_path.read_bytes()
        encrypted = self._fernet.encrypt(data)
        target = input_path.with_suffix(input_path.suffix + suffix)
        target.write_bytes(encrypted)
        return target

