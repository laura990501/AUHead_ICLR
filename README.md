# AUHead

**AUHead: Realistic Emotional Talking Head Generation via Action Units Control**

Jiayi Lyu, Leigang Qu, Wenjing Zhang, Hanyu Jiang, Kai Liu, Zhenglin Zhou, Xiaobo Xia, Jian Xue, Tat-Seng Chua

[ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6e1e1d2e58afe1007da0bb76fac722a0-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2602.09534)

[![AUHead pipeline from audio-derived Action Units to AU-conditioned talking-head video](assets/pipeline_v14_crop.png)](assets/pipeline_v14_crop.pdf)

Realistic talking-head video generation is critical for virtual avatars, film production, and interactive systems. Current methods struggle with nuanced emotional expressions due to the lack of fine-grained emotion control. To address this issue, we introduce a novel two-stage method (AUHead) to disentangle fine-grained emotion control, i.e., Action Units (AUs), from audio and achieve controllable generation. In the first stage, we explore the AU generation abilities of large audio-language models (ALMs), by spatial-temporal AU tokenization and an "emotion-then-AU" chain-of-thought mechanism. It aims to disentangle AUs from raw speech, effectively capturing subtle emotional cues. In the second stage, we propose an AU-driven controllable diffusion model that synthesizes realistic talking-head videos conditioned on AU sequences. Specifically, we first map the AU sequences into the structured 2D facial representation to enhance spatial fidelity, and then model the AU-vision interaction within cross-attention modules. To achieve flexible AU-quality trade-off control, we introduce an AU disentanglement guidance strategy during inference, further refining the emotional expressiveness and identity consistency of the generated videos. Results on benchmark datasets demonstrate that our approach achieves competitive performance in emotional realism, accurate lip synchronization, and visual coherence, significantly surpassing existing techniques.

## Installation

AUHead uses Python 3.10. The default configurations require an NVIDIA GPU with a CUDA 12-compatible driver, BF16 support, and xFormers. Run the installation, inference, and training commands from the repository root.

```bash
conda create -n auhead python=3.10 -y
conda activate auhead
conda install -c conda-forge ffmpeg wget -y
python -m pip install -e .
```

### Model weights and example data

| Checkpoint | Hugging Face repository |
| --- | --- |
| Landmark | [jiayi990501/AUHead-landmark](https://huggingface.co/jiayi990501/AUHead-landmark) |
| Mesh | [jiayi990501/AUHead-mesh](https://huggingface.co/jiayi990501/AUHead-mesh) |
| AU JSON | [jiayi990501/AUHead-aujson](https://huggingface.co/jiayi990501/AUHead-aujson) |

Set `model_name_or_path` to the Hugging Face repository ID for your input format, as shown below. The weights are downloaded on first use. To use a local copy, set it to the checkpoint directory that directly contains `reference_net/`, `diffusion_net/`, `image_proj/`, `audio_proj/`, and the matching AU projection folder. Relative paths are resolved from the repository root when you run the commands below.

On the first run, allow network access for the auxiliary models. The scripts fetch face analysis and vocal separation weights into `misc_model_dir` and resolve the VAE, Wav2Vec2, and emotion models separately.


## Inference

These commands run Stage 2, the AU-conditioned video generator. Supply a prepared AU sequence along with the reference portrait and driving audio.

Use `configs/inference_aujson.yaml` for AU JSON and `configs/inference.yaml` for landmark or mesh frames. The configs point to the AU JSON and landmark checkpoints by default. Select the mesh checkpoint in `configs/inference.yaml` when supplying mesh frames. Both scripts take the AU input path through `--lmk_path`.

The M003 examples use the portrait, audio, AU JSON, and landmark frames included in `test_data/`.

| AU input | Inference script | Config | `model_name_or_path` | `--lmk_path` |
| --- | --- | --- | --- | --- |
| AU JSON | `inference_aujson.py` | `configs/inference_aujson.yaml` | `jiayi990501/AUHead-aujson` | AU JSON file |
| Landmark frames | `inference.py` | `configs/inference.yaml` | `jiayi990501/AUHead-landmark` | Landmark frame directory |
| Mesh frames | `inference.py` | `configs/inference.yaml` | `jiayi990501/AUHead-mesh` | Mesh frame directory |

The AU JSON checkpoint contains `au_proj/`. Landmark and mesh checkpoints contain `lmk_proj/`. Each released component directory contains `config.json` and `diffusion_pytorch_model.safetensors`. The commands below use `cfg_scale: 3.5` and `fps: 25`.

### AU JSON input

Place your reference portrait, driving WAV, and AU sequence at the example paths below, or pass your own paths. The AU JSON is an array of frame records. Each record has a `file_name` ending in a four-digit frame number and `.jpg`, and an `au` array of 24 values. Follow the FEAFA+ channel order in Table 5 of the paper, from AU1 to AU24, with intensities from 0 to 1. [AUHead paper](https://openreview.net/pdf?id=dmzlAUkulz)

The snippet shows the schema for one frame.

```json
[
  {
    "file_name": "0001.jpg",
    "au": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  }
]
```

```bash
python inference_aujson.py \
  --config configs/inference_aujson.yaml \
  --input_image examples/reference.png \
  --input_audio examples/driving.wav \
  --lmk_path examples/au.json \
  --output_dir outputs
```

For example, run AU JSON inference with the M003 inputs under `test_data/`.

```bash
python inference_aujson.py --config configs/inference_aujson.yaml --input_image test_data/M003.png --input_audio test_data/M003_ang_3_001.wav --lmk_path test_data/M003_ang_3_001.json --output_dir outputs/aujson
```

The output is saved to `outputs/aujson/M003_M003_ang_3_001.mp4`.

### Landmark or mesh input

Provide the directory that directly contains the rendered landmark or mesh frames, named `0001.jpg`, `0002.jpg`, and so on. To switch from landmarks to mesh, set `model_name_or_path` to the mesh checkpoint and `--lmk_path` to the rendered mesh frame directory.

```bash
python inference.py \
  --config configs/inference.yaml \
  --input_image examples/reference.png \
  --input_audio examples/driving.wav \
  --lmk_path examples/mesh \
  --output_dir outputs/mesh
```

For example, run landmark inference with the M003 frame directory under `test_data/`.

```bash
python inference.py --config configs/inference.yaml --input_image test_data/M003.png --input_audio test_data/M003_ang_3_001.wav --lmk_path test_data/M003_ang_3_001/M003_ang_3_001 --output_dir outputs/lmk
```

The output is saved to `outputs/lmk/M003_M003_ang_3_001.mp4`.

For all modes, provide one AU record or rendered image per video frame in chronological order. Start numbering at `0001` and align the sequence with the driving audio at the configured frame rate. For repeat runs, choose a new output directory or remove the existing output video. The scripts skip generation if the output filename already exists.

## Data Preparation

### Shared video and audio preprocessing

AUHead uses the same preprocessing as MEMO for audio embeddings, face embeddings, and audio emotion labels. [MEMO data preparation](https://github.com/memoavatar/memo#step-1-data-preparation)

Install `decord` with `python -m pip install decord` and place your training clips with audio under `data/video/`. Use unique video filenames because the preprocessing script names the generated files after each video's filename stem. With the default training settings, each clip must contain at least 21 frames.

```text
data/
└── video/
    ├── clip_001.mp4
    └── clip_002.mp4
```

The duration script reports the total length of the training clips.

```bash
python scripts/calculate_durations.py data/video
```

The preprocessing script loads Wav2Vec2 from local files. Download it once, then run preprocessing on one GPU.

```bash
huggingface-cli download facebook/wav2vec2-base-960h \
  config.json preprocessor_config.json model.safetensors \
  --local-dir checkpoints/wav2vec2-base-960h

CUDA_VISIBLE_DEVICES=0 python scripts/prepare_data.py \
  --input_dir data/video \
  --output_dir data/embedding \
  --misc_model_dir checkpoints \
  --wav2vec checkpoints/wav2vec2-base-960h
```

The script writes the features and a JSONL manifest under `data/embedding/`. Check that the manifest contains an entry for each clip you intend to use before adding the AU inputs.

```text
data/
├── video/
└── embedding/
    ├── audio_emb/
    ├── audio_emotion/
    ├── face_emb/
    ├── vocals/
    └── metadata.jsonl
```

### AU preprocessing

1. **Extract per-frame AU values.** Use a face-image AU predictor and keep each prediction aligned with its original video frame. Save one JSON file per clip in the [AU JSON format](#au-json-input). Store the records in frame order and use the same 24 channels, order, and value scale as your checkpoint. [ResNet for AU prediction](https://github.com/jamesjg/resnet-for-au-master)
2. **Render AU sequences as landmark or mesh frames.** For landmark or mesh conditioning, prepare a directory of JPEGs for each clip, with one rendered image per video frame starting at `0001.jpg`. The linked repository provides a rendering demo and lists the required FLAME files. Batch conversion of AUHead's 24-channel JSON requires a channel mapping and a per-clip exporter. [AUHead-au2flame converter](https://github.com/laura990501/AUHead-au2flame)
3. **Complete the training manifest.** Start with the JSONL from `scripts/prepare_data.py`. Keep `video`, `face_emb`, `audio_emb`, and `audio_emotion` on each line. Add `au` for AU JSON training or `lmk` for landmark or mesh training. Use one JSON object per clip. Use absolute paths or paths relative to where you launch training, which is the repository root for the commands below.

Landmark example for `data/metadata_lmk.jsonl`.

```jsonl
{"video":"data/video/clip_001.mp4","face_emb":"data/embedding/face_emb/clip_001.pt","audio_emb":"data/embedding/audio_emb/clip_001.pt","audio_emotion":"data/embedding/audio_emotion/clip_001.pt","lmk":"data/lmk/clip_001"}
```

AU JSON example for `data/metadata_aujson.jsonl`.

```jsonl
{"video":"data/video/clip_001.mp4","face_emb":"data/embedding/face_emb/clip_001.pt","audio_emb":"data/embedding/audio_emb/clip_001.pt","audio_emotion":"data/embedding/audio_emotion/clip_001.pt","au":"data/au/clip_001.json"}
```

For mesh training, the field is also `lmk`. If your mesh frames are already rendered under `data/mesh/` with the same clip subdirectories as `data/lmk/`, generate a mesh manifest by replacing the `lmk` directory component in each path.

```bash
python make_mesh_train_data.py data/metadata_lmk.jsonl data/metadata_mesh.jsonl
```

### Prepared datasets

Download links and extraction instructions will be posted on the dataset pages.

| Dataset | Contents | Hugging Face dataset page |
| --- | --- | --- |
| MEAD | Preprocessed AU data only. Run the shared preprocessing above on your MEAD clips to obtain the remaining training inputs. EAT provides links to its processed MEAD data. [EAT MEAD downloads](https://github.com/yuangan/EAT_code#emotional-adaptation-training) | [AUHead-MEAD](https://huggingface.co/datasets/jiayi990501/AUHead-MEAD) |
| CREMA-D | A complete preprocessed training package that can be used directly for fine-tuning. | [AUHead-CREMA](https://huggingface.co/datasets/jiayi990501/AUHead-CREMA) |


## Fine-tuning

AUHead uses the Accelerate training workflow. [MEMO fine-tuning](https://github.com/memoavatar/memo#finetuning-our-model)

Install the training dependencies with `python -m pip install decord wandb`. To fine-tune from existing AUHead weights, edit `configs/finetune.yaml` for landmark or mesh, or `configs/finetune_aujson.yaml` for AU JSON. For example, set these values for landmark training and keep the remaining YAML settings.

```yaml
model_name_or_path: jiayi990501/AUHead-landmark
resume_from_checkpoint: null
data:
  metadata_paths:
    - data/metadata_lmk.jsonl
```

For mesh or AU JSON training, use the corresponding checkpoint and manifest. The commands below use four GPUs via `configs/accelerate.yaml`. Use `WANDB_MODE=offline` if you want W&B to keep logs locally.

```bash
# Landmark or mesh conditioning
accelerate launch --config_file configs/accelerate.yaml finetune.py --config configs/finetune.yaml --exp_name auhead_lmk

# AU JSON conditioning
accelerate launch --config_file configs/accelerate.yaml finetune_aujson.py --config configs/finetune_aujson.yaml --exp_name auhead_aujson
```

On a single GPU, run the training script directly with the same options. For example, run `CUDA_VISIBLE_DEVICES=0 python finetune.py --config configs/finetune.yaml --exp_name auhead_lmk`.

After fine-tuning, set `model_name_or_path` in the matching inference YAML to `<output_dir>/<exp_name>/checkpoint-<step>` and run the corresponding [inference command](#inference).


## Stage 1: Audio-to-AU prediction

We fine-tune Qwen-Audio-Chat on MEAD to infer the emotion expressed in speech and use that prediction to guide AU generation. Our MEAD ablation shows that predicting emotion first improves AU prediction. Generalization beyond MEAD remains a challenge. [Method](https://arxiv.org/html/2602.09534v2#S3.SS2) · [Ablation study](https://arxiv.org/html/2602.09534v2#S4.SS2) · [Appendix C: Training prompt](https://arxiv.org/html/2602.09534v2#A3)




## Evaluation

For AUHead's video-generation results, we follow the EAT evaluation protocol for PSNR, SSIM, FID, SyncNet scores, mouth and facial landmark distances (M-LMD and F-LMD), and emotion classification accuracy. [EAT evaluation toolkit](https://github.com/yuangan/evaluation_eat)

Before running the evaluator, pair the generated videos with their ground-truth clips for the selected test split. Arrange the files and sample names as expected by the corresponding EAT script, and apply its face alignment and cropping steps where required.

### Benchmark results

Audio-driven talking-head generation results on MEAD and CREMA-D. The best scores are **bold** and the second-best distinct scores are <ins>underlined</ins> among the methods shown. M-LMD and F-LMD are mouth and facial landmark distances. ∗ indicates a baseline reproduced with the same training data and settings. [AUHead paper, Table 3](https://arxiv.org/html/2602.09534v2#S4.T3)

#### MEAD

| Method | Sync ↑ | PSNR ↑ | SSIM ↑ | FID ↓ | M-LMD ↓ | F-LMD ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wav2Lip (2020) | **8.7778** | 23.0296 | **0.7395** | 32.8043 | 2.6386 | 2.3885 |
| Audio2Head (2021) | 6.7809 | 19.6335 | 0.6056 | 35.1387 | 3.3227 | 3.5371 |
| SadTalker (2023) | 7.0015 | 20.9015 | 0.6660 | 28.7729 | 2.8840 | 2.8841 |
| V-Express (2024) | <ins>7.2952</ins> | 15.9265 | 0.6023 | 32.2410 | 2.5586 | 2.5226 |
| AniPortrait (2024) | 3.0734 | 20.2589 | 0.6429 | 21.5914 | 3.2615 | 3.3014 |
| EchoMimic (2025) | 5.3461 | 21.6390 | 0.6978 | 13.9435 | 2.4156 | 2.7941 |
| HalloV2 (2025) | 6.3832 | 21.4575 | 0.6779 | 15.6245 | 2.3489 | 2.5880 |
| HalloV1<sup>∗</sup> (2024) | 4.9512 | 22.0258 | 0.7101 | 13.0673 | 2.5016 | 2.5885 |
| **AUHead (HalloV1)** | 6.0201 | 22.0132 | 0.7113 | 12.8421 | 2.3836 | 2.4595 |
| MEMO<sup>∗</sup> (2025) | 6.9885 | <ins>23.1910</ins> | <ins>0.7345</ins> | <ins>11.1237</ins> | <ins>2.0684</ins> | <ins>2.2473</ins> |
| **AUHead (MEMO)** | 6.6311 | **23.3466** | **0.7395** | **10.9671** | **1.8608** | **2.1604** |

#### CREMA-D

| Method | Sync ↑ | PSNR ↑ | SSIM ↑ | FID ↓ | M-LMD ↓ | F-LMD ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wav2Lip (2020) | **6.7109** | 24.2081 | **0.7533** | 25.6218 | 2.3794 | 2.4439 |
| Audio2Head (2021) | 5.7673 | 21.1881 | 0.6533 | 25.0426 | 2.4033 | 3.2905 |
| SadTalker (2023) | 5.3062 | 22.0340 | 0.6814 | 23.6910 | 2.3035 | 2.8571 |
| V-Express (2024) | 6.0578 | 21.2292 | 0.6952 | 18.1609 | 2.2274 | 2.4991 |
| AniPortrait (2024) | 2.6863 | 22.4807 | 0.6968 | 12.2362 | 2.2683 | 2.7352 |
| EchoMimic (2025) | 4.5033 | 22.3503 | 0.6952 | 11.9544 | 2.2285 | 2.8633 |
| HalloV2 (2025) | 5.0140 | 23.2052 | 0.7129 | 10.7165 | 2.2149 | 2.5266 |
| HalloV1<sup>∗</sup> (2024) | 4.5161 | 23.2809 | 0.7074 | 10.0336 | 2.1814 | 2.6313 |
| **AUHead (HalloV1)** | 4.7100 | 23.0818 | 0.7201 | 9.7086 | 2.2964 | 2.5337 |
| MEMO<sup>∗</sup> (2025) | 6.0922 | <ins>24.2808</ins> | 0.7410 | <ins>8.3881</ins> | <ins>1.9678</ins> | <ins>2.4296</ins> |
| **AUHead (MEMO)** | <ins>6.2050</ins> | **24.2912** | <ins>0.7413</ins> | **8.2361** | **1.9313** | **2.3991** |

## Acknowledgements

We thank the MEMO authors for sharing their talking-head generation and fine-tuning code, and the EAT authors for sharing their evaluation toolkit. [MEMO](https://github.com/memoavatar/memo) · [EAT evaluation](https://github.com/yuangan/evaluation_eat)

## Citation

```bibtex
@inproceedings{ICLR2026_6e1e1d2e,
 author = {Lyu, Jiayi and Qu, Leigang and Zhang, Wenjing and Jiang, Hanyu and Liu, Kai and Zhou, Zhenglin and Xia, Xiaobo and Xue, Jian and Chua, Tat-Seng},
 booktitle = {International Conference on Learning Representations},
 editor = {C. Vondrick and B. Hariharan and C. Raffel and L. Pinto and D. Yang and A. Faust},
 pages = {67459--67481},
 title = {AUHead: Realistic Emotional Talking Head Generation via Action Units Control},
 url = {https://proceedings.iclr.cc/paper_files/paper/2026/file/6e1e1d2e58afe1007da0bb76fac722a0-Paper-Conference.pdf},
 volume = {2026},
 year = {2026}
}

```
