import os
from pathlib import Path
from typing import Callable, Optional

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def download_model(model_id: str, cache_dir: Optional[Path] = None, revision: Optional[str] = None) -> Path:
    """
    Simple snapshot download without UI progress.
    """
    local_path = snapshot_download(repo_id=model_id, revision=revision, cache_dir=str(cache_dir) if cache_dir else None)
    return Path(local_path)


def download_model_with_progress(
    model_id: str,
    cache_dir: Optional[Path] = None,
    revision: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Path:
    """
    Download model file-by-file to surface progress to UI.
    progress_cb(done, total, filename) is invoked after each file.
    Returns local snapshot directory.
    """
    api = HfApi()
    files = api.list_repo_files(repo_id=model_id, revision=revision, repo_type="model")
    total = len(files)
    downloaded_paths = []
    for idx, file in enumerate(files, start=1):
        path = hf_hub_download(
            repo_id=model_id,
            filename=file,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir else None,
            repo_type="model",
        )
        downloaded_paths.append(path)
        if progress_cb:
            progress_cb(idx, total, file)
    if not downloaded_paths:
        raise RuntimeError("No files downloaded from Hugging Face.")
    # All files share the same snapshot dir; derive from first file path.
    snapshot_dir = Path(downloaded_paths[0]).parent
    return snapshot_dir

