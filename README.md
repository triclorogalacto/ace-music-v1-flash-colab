# ACE-Music V1 Flash (Official) — Kaggle & Google Colab

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Official_Kaggle.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Official_Colab.ipynb)
[![Upstream GitHub](https://img.shields.io/badge/GitHub-ACE--Music%2FACE--Music--V1--Flash-181717?logo=github)](https://github.com/ACE-Music/ACE-Music-V1-Flash)

Repository này chạy **bản chính thức** [`ACE-Music/ACE-Music-V1-Flash`](https://github.com/ACE-Music/ACE-Music-V1-Flash) trên **Kaggle** và **Google Colab** (không dùng Google Drive), mở giao diện web chính thức qua **Pinggy Tunnel** cho iPhone Safari.

## Notebooks

| Notebook | Môi trường | Tối ưu nổi bật |
| --- | --- | --- |
| [**ACE_Music_V1_Flash_Official_Kaggle.ipynb**](./ACE_Music_V1_Flash_Official_Kaggle.ipynb) [![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Official_Kaggle.ipynb) | **Kaggle (`GPU T4 x2` / `P100`)** | Tự chia **2 GPU**: `vLLM LM` trên `cuda:0` + `DiT` & `Audio Decoder` cùng nằm trên `cuda:1` (`--audio-device cuda:1`, tắt `take_turns`); mặc định **`DIT_PRECISION="bf16"`** (rõ lời/ổn định nhất; có tuỳ chọn `amp_fp16`); `SheetSage2` trên **CPU** tránh OOM |
| [**ACE_Music_V1_Flash_Official_Colab.ipynb**](./ACE_Music_V1_Flash_Official_Colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Official_Colab.ipynb) | **Google Colab (`T4` / `L4` / `A100`)** | Tự chỉnh theo VRAM: **T4 (15 GB)** → `int8`, `LOW_VRAM=1`, `SheetSage2` trên **CPU**; **L4/A100 (24 GB+)** → `bf16`, `LOW_VRAM=0`, `SheetSage2` trên **GPU**. Có form `# @param` chọn `DIT_PRECISION` (**`bf16`** / `amp_fp16` / `raw_fp16`) |
| [**ACE_Music_V1_Flash_ComfyUI_Colab.ipynb**](./ACE_Music_V1_Flash_ComfyUI_Colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_ComfyUI_Colab.ipynb) | **Google Colab (`ACE Studio` → `ComfyUI`)** | Giao diện & quy trình đầy đủ như bản chính thức trên backend ComfyUI (`AMP_MODE="amp_fp16"`, ~5.5 phút/bài 5 phút trên T4): Thư viện lưu phiên, chép `SheetSage2` 1 lần dùng mãi, sửa **ABC/Plan**, đổi tông/quãng tám/BPM, **Batch 1–4 bài**, **Retake từ giây X** và **Rerender (~1.5 phút)** |

## Tính năng chung

- **Bỏ qua warm-up (`ACEMUSIC_SKIP_WARMUP=1`)** để không treo khi khởi động.
- **Giữ `vLLM` tắt `enforce_eager` (`CUDA graphs`)** để tăng tốc sinh token.
- **Proxy [`scripts/acemusic_proxy.py`](./scripts/acemusic_proxy.py):**
  - Chèn ô **`Tên bài hát`** ngay phía trên **`Description`** (tự đánh số `Tên (1)`, `Tên (2)`… cho `batch` / tạo đồng thời).
  - Sửa triệt để lỗi `{"error":"Host not allowed"}` khi mở qua tunnel.
- **Pinggy Tunnel (SSH):** ổn định trên 4G iPhone Safari (tránh lỗi DNS `trycloudflare.com`).
- **Tùy chọn `SheetSage2`** (`acemusic setup --sheetsage2`) cho tính năng Cover/Remix.

## Cấu trúc repository

```text
.
├── ACE_Music_V1_Flash_Official_Kaggle.ipynb   # Notebook tối ưu Kaggle (GPU T4 x2 / P100)
├── ACE_Music_V1_Flash_Official_Colab.ipynb    # Notebook tối ưu Google Colab (T4 / L4 / A100)
├── ACE_Music_V1_Flash_ComfyUI_Colab.ipynb     # ACE Studio (luồng bản chính thức trên backend ComfyUI + AMP)
├── scripts/
│   ├── acemusic_proxy.py                      # Reverse proxy thêm ô Tên bài hát + sửa Host header
│   ├── ace_studio_bridge.py                   # ComfyUI custom node (AMP FP16, Plan/ABC, Retake, Rerender)
│   ├── ace_transpose.py                       # Công cụ đổi tông / quãng tám / BPM / bỏ hợp âm ABC chính thức
│   └── comfy_webui.py                         # FastAPI ACE Studio Web UI nối thẳng ComfyUI server
├── README.md
├── LICENSE
└── .gitignore
```

## Giấy phép

- **Mã nguồn repository này & code upstream:** [Apache License 2.0](./LICENSE).
- **Model weights:** xem điều khoản trên trang chính thức [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
- **`SheetSage2` (tùy chọn cho Cover/Remix):** `CC BY-NC 4.0` (phi thương mại).
