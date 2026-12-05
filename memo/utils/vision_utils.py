import logging

import cv2
import numpy as np
import torch
import os
from insightface.app import FaceAnalysis
from moviepy.editor import AudioFileClip, VideoClip
from PIL import Image
from torchvision import transforms


logger = logging.getLogger(__name__)


def tensor_to_video(tensor, output_video_path, input_audio_path, fps=30):
    """
    Converts a Tensor with shape [c, f, h, w] into a video and adds an audio track from the specified audio file.

    Args:
        tensor (Tensor): The Tensor to be converted, shaped [c, f, h, w].
        output_video_path (str): The file path where the output video will be saved.
        input_audio_path (str): The path to the audio file (WAV file) that contains the audio track to be added.
        fps (int): The frame rate of the output video. Default is 30 fps.
    """
    tensor = tensor.permute(1, 2, 3, 0).cpu().numpy()  # convert to [f, h, w, c]
    tensor = np.clip(tensor * 255, 0, 255).astype(np.uint8)  # to [0, 255]

    def make_frame(t):
        frame_index = min(int(t * fps), tensor.shape[0] - 1)
        return tensor[frame_index]

    video_duration = tensor.shape[0] / fps
    audio_clip = AudioFileClip(input_audio_path)
    audio_duration = audio_clip.duration
    final_duration = min(video_duration, audio_duration)
    audio_clip = audio_clip.subclip(0, final_duration)
    new_video_clip = VideoClip(make_frame, duration=final_duration)
    new_video_clip = new_video_clip.set_audio(audio_clip)
    new_video_clip.write_videofile(output_video_path, fps=fps, audio_codec="aac")


@torch.no_grad()
def preprocess_image(face_analysis_model: str, image_path: str, image_size: int = 512):
    """
    Preprocess the image and extract face embedding.

    Args:
        face_analysis_model (str): Path to the FaceAnalysis model directory.
        image_path (str): Path to the image file.
        image_size (int, optional): Target size for resizing the image. Default is 512.

    Returns:
        tuple: A tuple containing:
            - pixel_values (torch.Tensor): Tensor of the preprocessed image.
            - face_emb (torch.Tensor): Tensor of the face embedding.
    """
    # Define the image transformation
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    # Initialize the FaceAnalysis model
    face_analysis = FaceAnalysis(
        name="",
        root=face_analysis_model,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    face_analysis.prepare(ctx_id=0, det_size=(640, 640))

    # Load and preprocess the image
    image = Image.open(image_path).convert("RGB")
    pixel_values = transform(image)
    pixel_values = pixel_values.unsqueeze(0)

    # Detect faces and extract the face embedding
    image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    faces = face_analysis.get(image_bgr)
    if not faces:
        logger.warning("No faces detected in the image. Using a zero vector as the face embedding.")
        face_emb = np.zeros(512)
    else:
        # Sort faces by size and select the largest one
        faces_sorted = sorted(
            faces,
            key=lambda x: (x["bbox"][2] - x["bbox"][0]) * (x["bbox"][3] - x["bbox"][1]),
            reverse=True,
        )
        face_emb = faces_sorted[0]["embedding"]

    # Convert face embedding to a PyTorch tensor
    face_emb = face_emb.reshape(1, -1)
    face_emb = torch.tensor(face_emb)

    del face_analysis

    return pixel_values, face_emb


# memo/utils/vision_utils.py

import torchvision.transforms as T
from torchvision.io import read_image
from PIL import Image

_lmk_transforms = T.Compose([
    T.Resize((512, 512)),
    T.ToTensor(),                          # (C, H, W) in [0,1]
])

def preprocess_lmk_aligned_to_audio(
    lmk_root: str,
    total_audio_frames: int,
    num_generated_frames_per_clip: int,
    audio_margin: int = 2,
    device: torch.device = torch.device("cpu"),
):
    """
    返回与 audio_emb 保持一致分片的 lmk_tensor 列表。
    每个输出为 (1, F, 2M+1, 3, 512, 512)
    """
    F = num_generated_frames_per_clip
    M = audio_margin
    num_clips = total_audio_frames // F

    frame_files = sorted([f for f in os.listdir(lmk_root) if f.endswith(".jpg")])
    max_frame_index = len(frame_files)

    def load_frame_or_dummy(frame_num: int):
        if frame_num < 1:
            frame_num = 1
        elif frame_num > max_frame_index:
            frame_num = max_frame_index

        frame_str = f"{frame_num:04d}"  # e.g. "0032"
        
        # 🔍 在所有文件中查找以 0032.jpg 结尾的文件
        matched = [f for f in frame_files if f.endswith(f"{frame_str}.jpg")]

        if matched:
            path = os.path.join(lmk_root, matched[0])
            img = Image.open(path).convert("RGB")
            return _lmk_transforms(img)
        else:
            logger.warning(f"Missing frame {frame_str}, using black image")
            return torch.zeros(3, 512, 512)


    all_lmk_clips = []

    for clip_idx in range(num_clips):
        lmk_frames = []
        for f in range(F):  # 0~15
            center = clip_idx * F + f + 1  # 注意 +1 变成 1-based 帧号
            for offset in range(-M, M + 1):  # -2 ~ 2
                frame_num = center + offset
                img = load_frame_or_dummy(frame_num)
                lmk_frames.append(img)

        lmk_tensor = torch.stack(lmk_frames)  # (F*(2M+1), C, H, W)
        C, H, W = lmk_tensor.shape[1:]
        lmk_tensor = lmk_tensor.view(F, 2 * M + 1, C, H, W)  # (F, 2M+1, C, H, W)
        lmk_tensor = lmk_tensor.unsqueeze(0).to(device)  # (1, F, 2M+1, C, H, W)
        all_lmk_clips.append(lmk_tensor)

    return all_lmk_clips


