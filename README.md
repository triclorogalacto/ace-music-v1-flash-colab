# ACE Music & ACE-Step 1.5 — Google Colab

[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-ACE--Music--V1--Flash-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
[![Upstream GitHub](https://img.shields.io/badge/GitHub-ACE--Music%2FACE--Music--V1--Flash-181717?logo=github)](https://github.com/ACE-Music/ACE-Music-V1-Flash)

Repository này cung cấp **7 notebook** cho Google Colab & Kaggle (không dùng Google Drive):

| Notebook | Mục đích | Cách hoạt động |
| --- | --- | --- |
| [**ACE_Music_V1_Flash_Colab.ipynb**](./ACE_Music_V1_Flash_Colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Colab.ipynb) | **Hướng 1:** Tạo nhạc & Cover bằng **ACE-Music-V1-Flash** (đã bỏ warm-up) | **Demucs** (`MIT`) tách vocal + nhạc nền → **Basic Pitch ONNX** (`Apache-2.0`) bắt giai điệu vocal → **librosa** đo BPM & suy luận hợp âm theo ô nhịp → **music21** (`BSD-3-Clause`) + **converter21** (`MIT`) xuất ABC → `acemusic run --score` |
| [**ACE_Step_1_5_Cover_Colab.ipynb**](./ACE_Step_1_5_Cover_Colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Step_1_5_Cover_Colab.ipynb) | **Hướng 2:** Cover trực tiếp bằng **ACE-Step 1.5** (`sft`, HTTP API + `language`) | `ACE-Step 1.5` mã hóa trực tiếp audio gốc thành *5 Hz music codes* → `POST /api/sessions` kèm `bpm`/`keyscale`/`timesignature`/`language` |
| [**ComfyUI_ACE_Step_1_5_XL_Turbo_Colab.ipynb**](./ComfyUI_ACE_Step_1_5_XL_Turbo_Colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ComfyUI_ACE_Step_1_5_XL_Turbo_Colab.ipynb) | **Hướng 3:** **ACE-Step 1.5 XL-Turbo** trên **ComfyUI** + **FastAPI Mobile UI** (tối ưu **iPhone**) | Chạy ComfyUI nền (`--lowvram`) + tách vocal **Demucs (GPU)** + mở giao diện **FastAPI** siêu nhẹ qua Cloudflare Tunnel |
| [**MuLaCover_Colab.ipynb**](./MuLaCover_Colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/MuLaCover_Colab.ipynb) | **Hướng 4:** **HeartMuLa / MuLaCover** + **FastAPI Mobile UI** (tối ưu **iPhone**) | Tách giai điệu/hợp âm symbolic (YourMT3 + ChordNet) rồi cover/remix từ audio gốc + lời mới *(weights & outputs phi thương mại theo `MODEL_LICENSE`)* |
| [**HeartMuLa_Kaggle.ipynb**](./HeartMuLa_Kaggle.ipynb) [![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/HeartMuLa_Kaggle.ipynb) | **Hướng 5 (Kaggle):** **HeartMuLa-oss-3B** tối ưu cho **`GPU T4 x2` / `P100`** | Tự tách `HeartMuLa` (`cuda:0`, `fp16`) & `HeartCodec` (`cuda:1`, `fp32`), cache `/tmp` tránh đầy `/kaggle/working` *(Apache 2.0)* |
| [**YuE2_ComfyUI_Colab.ipynb**](./YuE2_ComfyUI_Colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/YuE2_ComfyUI_Colab.ipynb) | **Hướng 6 (Colab):** **YuE2** trên **ComfyUI** + **FastAPI Mobile UI** (T2M & Cover, tối ưu **iPhone**) | T2M (`YuE2GenerateABC` → `YuE2GenerateMusic`) & Cover (`SheetSage2AudioToABC` hoặc dán sẵn ABC → `YuE2GenerateMusic`), chạy nền `--lowvram` qua Cloudflare Tunnel |
| [**YuE2_ComfyUI_Kaggle.ipynb**](./YuE2_ComfyUI_Kaggle.ipynb) [![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/YuE2_ComfyUI_Kaggle.ipynb) | **Hướng 6 (Kaggle):** **YuE2** trên **ComfyUI** + **FastAPI Mobile UI** (tối ưu **T4 x2 / P100**) | Cài ComfyUI & model trong `/tmp` tránh đầy `/kaggle/working`, xuất audio thẳng vào `/kaggle/working/outputs` |

## Yêu cầu GPU trên Google Colab

| Notebook | T4 (15 GB) | L4 (24 GB) / A100 (40–80 GB) |
| --- | --- | --- |
| **Hướng 1 — ACE-Music-V1-Flash** | `lm-int8` (~9.3 GB model) | `lm` BF16 (~10.6 GB model) |
| **Hướng 2 — ACE-Step 1.5 (CLI)** | `STEP_LM=0.6B`, `STEP_DIT=turbo`, `USE_STAGED=True` | `STEP_LM=4B`, `STEP_DIT=xl-sft` hoặc `xl-turbo` (~18.6 GiB) |
| **Hướng 3 — ComfyUI XL-Turbo** | `xl_turbo_bf16` + `qwen_0.6b` + `--lowvram` (batch 1) | `xl_turbo_bf16` / `xl_sft_bf16` + `qwen_1.7b` / `qwen_4b` |
| **Hướng 6 — ComfyUI YuE2** | `yue2_3b_int8_convrot` (3.69 GB) + `sheetsage2_bf16` (1.29 GB) + `--lowvram` | Tương tự (12 GB+ VRAM) |

> **Lưu ý về `duration`:** Tất cả các trường thời lượng (`DURATION`, `COVER_DURATION`) đều điền theo **giây** (`0` = tự động, tối đa `600`).

## Chạy chuyển đổi Audio → ABC (Hướng 1) qua CLI

```bash
pip install "demucs>=4.0" "librosa>=0.8.0" "mir_eval>=0.6.0" "pretty_midi>=0.2.9" "resampy>=0.2.2,<0.4.3" scikit-learn "scipy>=1.4.1" soundfile typing_extensions onnxruntime music21 converter21
pip install --no-deps basic-pitch==0.4.0

python scripts/audio_to_abc.py original.mp3 -o score.abc
acemusic run "Acoustic folk, fingerpicked guitar, soft male vocal" \
  --score score.abc --lyrics-file lyrics.txt -o cover.mp3
```

## Sử dụng helper script (HTTP API)

```bash
python scripts/generate_song.py \
  --caption "Warm jazz piano, brushed drums, 95 BPM" \
  --duration 60 \
  --seed 42 \
  --output jazz.flac
```

## Cấu trúc repository

```text
.
├── ACE_Music_V1_Flash_Colab.ipynb          # Hướng 1: ACE-Music-V1-Flash + Demucs + Basic Pitch -> ABC
├── ACE_Step_1_5_Cover_Colab.ipynb          # Hướng 2: ACE-Step 1.5 cover trực tiếp từ audio (CLI)
├── ComfyUI_ACE_Step_1_5_XL_Turbo_Colab.ipynb # Hướng 3: ComfyUI + ACE-Step 1.5 XL-Turbo (--lowvram)
├── MuLaCover_Colab.ipynb                   # Hướng 4: HeartMuLa / MuLaCover + FastAPI Mobile UI
├── HeartMuLa_Kaggle.ipynb                  # Hướng 5: HeartMuLa-oss-3B tối ưu Kaggle (T4 x2 / P100)
├── YuE2_ComfyUI_Colab.ipynb                # Hướng 6: YuE2 + ComfyUI (--lowvram) + FastAPI Mobile UI
├── YuE2_ComfyUI_Kaggle.ipynb               # Hướng 6 (Kaggle): YuE2 + ComfyUI tối ưu /tmp (T4 x2 / P100)
├── webapp/
│   ├── comfy_acestep_webui.py              # FastAPI Mobile Web UI nối với ComfyUI API
│   ├── mulacover_webui.py                  # FastAPI Mobile Web UI cho MuLaCover
│   └── yue2_webui.py                       # FastAPI Mobile Web UI cho YuE2 (T2M & Cover)
├── scripts/
│   ├── audio_to_abc.py              # Demucs -> Basic Pitch ONNX -> music21/converter21 + chords -> ABC
│   ├── disable_warmup.py            # Vá acemusic/engine.py để bỏ qua warm-up (Flash)
│   └── generate_song.py             # Helper gọi HTTP API của acemusic
├── README.md
├── LICENSE
└── .gitignore
```

## Giấy phép

- **Mã nguồn repository này & code upstream:** [Apache License 2.0](./LICENSE).
- **Model weights:** xem điều khoản tương ứng trên trang chính thức của [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash), ACE-Step 1.5, và [Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2).
- **YuE2 & SheetSage2 (Hướng 6):**
  - `yue2_3b_int8_convrot.safetensors`: `CC BY-NC 4.0` + điều khoản bổ sung cho phép **cá nhân** kiếm tiền từ sản phẩm đầu ra (doanh nghiệp cần giấy phép thương mại riêng).
  - `sheetsage2_bf16.safetensors`: `CC BY-NC 4.0` (phi thương mại).
- **Công cụ cover Hướng 1:** `demucs` (**MIT**), `basic-pitch` (**Apache-2.0**), `music21` (**BSD-3-Clause**), `converter21` (**MIT**), `librosa` (**ISC**).
