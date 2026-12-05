import re
from pathlib import Path

from huggingface_hub import snapshot_download

from memo.models.audio_proj import AudioProjModel
from memo.models.image_proj import ImageProjModel
from memo.models.unet_2d_condition import UNet2DConditionModel
from memo.models.unet_3d import UNet3DConditionModel


def training_checkpoint_step(path):
    checkpoint = Path(path).expanduser()
    match = re.fullmatch(r"checkpoint-(\d+)", checkpoint.name)
    if match is None:
        raise ValueError(f"Expected a training checkpoint named checkpoint-<step>, got {checkpoint}")

    for filename in ("optimizer.bin", "scheduler.bin"):
        if not (checkpoint / filename).is_file():
            raise FileNotFoundError(f"Training resume requires {checkpoint / filename}")

    return int(match[1])


def load_training_models(model_name_or_path, projection_name, projection_class, resume_from_checkpoint=None):
    if resume_from_checkpoint:
        # Load the checkpoint weights before constructing the optimizer.
        source = Path(resume_from_checkpoint).expanduser()
    else:
        source = Path(model_name_or_path).expanduser()
        if not source.is_dir():
            components = ("reference_net", "diffusion_net", "image_proj", "audio_proj", projection_name)
            patterns = [f"{name}/*.{extension}" for name in components for extension in ("json", "safetensors")]
            source = Path(snapshot_download(model_name_or_path, allow_patterns=patterns))

    pretrained_projection = (source / projection_name).is_dir()
    diffusion_options = {}
    if not pretrained_projection:
        diffusion_config = UNet3DConditionModel.load_config(source, subfolder="diffusion_net")
        if resume_from_checkpoint or diffusion_config.get("au_attention_dim") is not None:
            raise FileNotFoundError(f"The AU checkpoint {source} requires a {projection_name}/ subdirectory")
        # Base MEMO weights leave the new AU blocks initialized by the constructor.
        diffusion_options = {"au_attention_dim": 768, "low_cpu_mem_usage": False}

    reference_net = UNet2DConditionModel.from_pretrained(source, subfolder="reference_net", use_safetensors=True)
    diffusion_net = UNet3DConditionModel.from_pretrained(
        source, subfolder="diffusion_net", use_safetensors=True, **diffusion_options
    )
    image_proj = ImageProjModel.from_pretrained(source, subfolder="image_proj", use_safetensors=True)
    audio_proj = AudioProjModel.from_pretrained(source, subfolder="audio_proj", use_safetensors=True)
    projection = (
        projection_class.from_pretrained(source, subfolder=projection_name, use_safetensors=True)
        if pretrained_projection
        else projection_class()
    )
    return reference_net, diffusion_net, image_proj, audio_proj, projection
