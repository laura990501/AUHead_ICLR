import json
import random
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader
from torch.utils.data import Dataset
from torchvision import transforms
import os
import torchvision
from PIL import Image

class VideoDataset(Dataset):
    def __init__(
        self,
        num_past_frames,
        n_sample_frames,
        img_size=(512, 512),
        audio_margin=2,
        metadata_paths=None,
    ):
        super().__init__()
        self.num_past_frames = num_past_frames
        self.n_sample_frames = n_sample_frames
        self.img_size = img_size
        self.audio_margin = audio_margin

        self.metadata = []
        for metadata_path in metadata_paths:
            for line in Path(metadata_path).read_text().splitlines():
                self.metadata.append(json.loads(line))
        self.length = len(self.metadata)

        self.pixel_transforms = transforms.Compose(
            [
                transforms.Resize(self.img_size[0], antialias=True),
                transforms.CenterCrop(self.img_size),
                transforms.Normalize([0.5], [0.5], inplace=True),
            ]
        )
        self.lmk_transforms = transforms.Compose(
            [
                transforms.Resize(self.img_size[0], antialias=True),
                transforms.CenterCrop(self.img_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
    def _stack_lmk_imgs(self, img_paths, transform):
        """
        Args:
            img_paths (List[str])
            transform (torchvision.transforms.Compose)
        Returns:
            torch.Tensor  shape = (N, 3, H, W)
        """
        imgs = [transform(Image.open(p).convert("RGB"))   # 用 PIL 打开
            for p in img_paths]
        return torch.stack(imgs, dim=0)

    def get_batch(self, idx, drop_rate=0.05):
        video_info = self.metadata[idx]
        video_path = video_info["video"]
        face_emb_path = video_info["face_emb"]
        audio_emb_path = video_info["audio_emb"]
        audio_emotion_path = video_info["audio_emotion"]
        lmk_root = video_info["lmk"]  
        # assert lmk_root is not None, f"lmk path not found in meta: {video_info}"

        video_reader = VideoReader(video_path)
        video_length = len(video_reader)

        assert video_length > self.n_sample_frames + self.num_past_frames + 2 * self.audio_margin

        start_idx = random.randint(
            self.num_past_frames,
            video_length - self.n_sample_frames - self.audio_margin - 1,
        )

        batch_idx = np.arange(start_idx, start_idx + self.n_sample_frames)
        pixel_values = torch.from_numpy(video_reader.get_batch(batch_idx).asnumpy()).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values / 255.0  # (f, c, h, w)

        ref_img_idx = random.randint(
            self.num_past_frames,
            video_length - self.n_sample_frames - self.audio_margin - 1,
        )

        pixel_values_ref_img = (
            torch.from_numpy(video_reader[ref_img_idx].asnumpy()).unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        )
        pixel_values_ref_img = pixel_values_ref_img / 255.0

        face_emb = torch.load(face_emb_path)  # (512)
        full_audio_emb = torch.load(audio_emb_path)  # (n, 12, 768)
        assert (
            full_audio_emb.shape[0] == video_length
        ), f"Audio embedding shape {full_audio_emb.shape[0]} != video length {video_length}"
        indices = torch.arange(2 * self.audio_margin + 1) - self.audio_margin  # [-2, -1, 0, 1, 2]

        center_indices = torch.arange(
            start_idx,
            start_idx + self.n_sample_frames,
        ).unsqueeze(
            1
        ) + indices.unsqueeze(0)
        audio_emb = full_audio_emb[center_indices]  # (f, 5, 12, 768)

        if torch.rand(1).item() < drop_rate:
            for i in range(self.audio_margin):
                audio_emb[i, : self.audio_margin - i] = audio_emb[i, self.audio_margin - i]

        full_audio_emotion = torch.load(audio_emotion_path)
        assert (
            full_audio_emotion.shape[0] == video_length
        ), f"Audio embedding shape {full_audio_emotion.shape[0]} != video length {video_length}"
        audio_emotion = full_audio_emotion[start_idx : start_idx + self.n_sample_frames]
        audio_emotion = torch.mode(audio_emotion).values.item()

        # lmk_img_paths: list[str] = [] 
        # for frame_idx in center_indices.flatten():
        #     # lmk frame indices are 1‑based with 4‑digit zero‑padding, e.g. 0001.jpg
        #     file_name = f"{int(frame_idx) + 1:04d}.jpg"
        #     img_path = os.path.join(lmk_root, file_name)
        #     assert os.path.exists(img_path), f"lmk image not found: {img_path}"
        #     lmk_img_paths.append(img_path)

        # # stack landmark images into (F * (2M+1), C, H, W)
        # lmk_tensor = self._stack_lmk_imgs(lmk_img_paths, self.lmk_transforms)
        # # reshape to (F, 2M+1, C, H, W)
        # C, H, W = lmk_tensor.shape[1:]
        # lmk_tensor = lmk_tensor.view(self.n_sample_frames, 2 * self.audio_margin + 1, C, H, W)

        lmk_img_paths: list[str] = []  

        # 先建立 frame_str -> full filename 的索引（只做一次）
        filename_map = {}
        for fname in os.listdir(lmk_root):
            if fname.endswith(".jpg") and len(fname) >= 8:
                frame_str = fname[-8:-4]  # 获取倒数第8到第4位，即帧号，如 0008
                filename_map[frame_str] = fname

        # 再根据 frame_idx 取对应的文件名
        for frame_idx in center_indices.flatten():
            frame_str = f"{int(frame_idx) + 1:04d}"  # 1-based, 4-digit
            file_name = filename_map.get(frame_str)
            assert file_name is not None, f"lmk image not found for frame {frame_str} in {lmk_root}"
            img_path = os.path.join(lmk_root, file_name)
            lmk_img_paths.append(img_path)

        # stack landmark images into (F * (2M+1), C, H, W)
        lmk_tensor = self._stack_lmk_imgs(lmk_img_paths, self.lmk_transforms)
        # reshape to (F, 2M+1, C, H, W)
        C, H, W = lmk_tensor.shape[1:]
        lmk_tensor = lmk_tensor.view(self.n_sample_frames, 2 * self.audio_margin + 1, C, H, W)


        if self.num_past_frames > 0:
            batch_idx = np.arange(start_idx - self.num_past_frames, start_idx)
            pixel_values_motion = (
                torch.from_numpy(video_reader.get_batch(batch_idx).asnumpy()).permute(0, 3, 1, 2).contiguous()
            )
            pixel_values_motion = pixel_values_motion / 255.0  # (num_past_frames, c, h, w)

            if torch.rand(1).item() < drop_rate:
                pixel_values_motion = pixel_values[0].unsqueeze(0).repeat(self.num_past_frames, 1, 1, 1)

            pixel_values_ref_img = torch.cat([pixel_values_ref_img, pixel_values_motion], dim=0)

        del video_reader

        return pixel_values, pixel_values_ref_img, face_emb, audio_emb, audio_emotion, lmk_tensor

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        while True:
            try:
                pixel_values, pixel_values_ref_img, face_emb, audio_emb, audio_emotion,lmk_tensor = self.get_batch(idx)
                break
            except Exception as e:
                print(e)
                idx = random.randint(0, self.length - 1)

        pixel_values = self.pixel_transforms(pixel_values)
        pixel_values_ref_img = self.pixel_transforms(pixel_values_ref_img)

        sample = {
            "pixel_values": pixel_values,
            "pixel_values_ref_img": pixel_values_ref_img,
            "face_emb": face_emb,
            "audio_emb": audio_emb,
            "audio_emotion": audio_emotion,
            "lmk_tensor": lmk_tensor,
        }

        return sample
