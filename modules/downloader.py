import logging
from pathlib import Path

import folder_paths
from huggingface_hub import snapshot_download


MODEL_FOLDER = "kandinsky_sr"
MODEL_NAME = "Kandinsky-ImageSR-2.0"
REPO_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
TRANSFORMER_FILE = "transformer/diffusion_pytorch_model.safetensors"
VAE_FILE = "vae/diffusion_pytorch_model.safetensors"
REQUIRED_FILES = (TRANSFORMER_FILE, VAE_FILE)

VSR_MODEL_NAME = "Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
VSR_REPO_ID = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
VSR_REQUIRED_FILES = (
    "transformer/diffusion_pytorch_model.safetensors",
    "transformer/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "latent_upscaler/diffusion_pytorch_model.safetensors",
    "latent_upscaler/config.json",
    "scheduler/scheduler_config.json",
    "model_index.json",
)


def _complete(path, required_files=REQUIRED_FILES):
    return all((path / name).is_file() for name in required_files)


def ensure_model_dir(download_if_missing):
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        path = Path(root) / MODEL_NAME
        if _complete(path):
            return path
    target = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0]) / MODEL_NAME
    if not download_if_missing:
        raise FileNotFoundError(
            f"Kandinsky ImageSR 2.0 not found in {target}. "
            f"Enable download_if_missing or download https://huggingface.co/{REPO_ID} there."
        )
    logging.info("Downloading Kandinsky ImageSR 2.0 (8.1 GB) from %s to %s", REPO_ID, target)
    snapshot_download(
        REPO_ID,
        allow_patterns=list(REQUIRED_FILES),
        local_dir=target,
    )
    return target


def ensure_vsr_model_dir(download_if_missing):
    for root in folder_paths.get_folder_paths(MODEL_FOLDER):
        path = Path(root) / VSR_MODEL_NAME
        if _complete(path, VSR_REQUIRED_FILES):
            return path
    target = Path(folder_paths.get_folder_paths(MODEL_FOLDER)[0]) / VSR_MODEL_NAME
    if not download_if_missing:
        raise FileNotFoundError(
            f"Kandinsky 6.0 VSR 2.0 not found in {target}. "
            f"Enable download_if_missing or download https://huggingface.co/{VSR_REPO_ID} there."
        )
    logging.info("Downloading Kandinsky 6.0 VSR 2.0 (17.4 GB) from %s to %s", VSR_REPO_ID, target)
    snapshot_download(
        VSR_REPO_ID,
        allow_patterns=list(VSR_REQUIRED_FILES),
        local_dir=target,
    )
    return target
