# HeartMuLa + MuLaCover — ComfyUI on Kaggle

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/HeartMuLa_ComfyUI_Kaggle.ipynb)

Repository này tập trung duy nhất vào **HeartMuLa (T2M)** và **MuLaCover (Cover)** chạy trên **ComfyUI nền** tối ưu cho **Kaggle (`GPU T4 x2` / `GPU P100`)**, kèm giao diện **FastAPI Mobile UI** siêu nhẹ cho **iPhone Safari**.

## Notebook

| Notebook | Mục đích | Cách hoạt động |
| --- | --- | --- |
| [**HeartMuLa_ComfyUI_Kaggle.ipynb**](./HeartMuLa_ComfyUI_Kaggle.ipynb) [![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/HeartMuLa_ComfyUI_Kaggle.ipynb) | **T2M + Cover** trên **ComfyUI** (`--lowvram`) + **FastAPI Mobile UI** | **T2M:** `BobRandomNumber/ComfyUI-HeartMuLa` (`HeartMuLa-oss-3B`)<br>**Cover:** `T8mars/Comfyui-Mulacover-T8` (`HeartMuLa/MuLaCover` + `YourMT3` + `ChordNet`)<br>Dùng chung `HeartCodec-oss-20260123` qua symlink trong `/tmp`, xuất nhạc vào `/kaggle/working/outputs`, mở qua Cloudflare Tunnel |

## Tối ưu cho Kaggle

- Toàn bộ **ComfyUI**, custom nodes, cache Hugging Face (`HF_HOME=/tmp/hf_cache`) và model nằm trong `/tmp` để tránh đầy giới hạn 20 GB của `/kaggle/working`.
- **Dùng chung `HeartCodec-oss-20260123`** cho cả T2M và Cover bằng symlink (tiết kiệm ~5 GB dung lượng).
- Tự động dùng **`fp16`** (thay vì `fp32`) cho GPU compute capability `< 8.0` (**T4 / P100**) kèm `--lowvram` và `lazy_load=True`.
- Ghim `huggingface-hub>=0.34.0,<1.0`, `transformers==4.57.6`, `tokenizers==0.22.1` để tránh xung đột phiên bản trên Kaggle.

> **Trước khi chạy:** bật **Internet: On** và chọn **Accelerator: GPU T4 x2** (hoặc **GPU P100**) trong **Settings** của Kaggle.

## Cấu trúc repository

```text
.
├── HeartMuLa_ComfyUI_Kaggle.ipynb     # Notebook chạy HeartMuLa + MuLaCover trên ComfyUI (Kaggle)
├── webapp/
│   └── heartmula_comfy_webui.py       # FastAPI Mobile Web UI (T2M & Cover) cho iPhone Safari
├── README.md
├── LICENSE
└── .gitignore
```

## Giấy phép

- **Mã nguồn repository này:** [Apache License 2.0](./LICENSE).
- **T2M (`HeartMuLa-oss-3B` & `HeartCodec-oss-20260123`):** `Apache-2.0`.
- **Cover (`HeartMuLa/MuLaCover`):** `MODEL_LICENSE` (phi thương mại). Nếu chỉ muốn tạo nhạc thương mại, đặt `DOWNLOAD_MULACOVER = False` ở Bước 3 trong notebook.
