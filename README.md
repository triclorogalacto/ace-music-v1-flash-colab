# ACE-Music V1 Flash (Official) — Kaggle

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Official_Kaggle.ipynb)
[![Upstream GitHub](https://img.shields.io/badge/GitHub-ACE--Music%2FACE--Music--V1--Flash-181717?logo=github)](https://github.com/ACE-Music/ACE-Music-V1-Flash)

Repository này chạy **bản chính thức** [`ACE-Music/ACE-Music-V1-Flash`](https://github.com/ACE-Music/ACE-Music-V1-Flash) trên **Kaggle (`GPU T4 x2` / `GPU P100`)**, mở trực tiếp **giao diện web chính thức** (`http://127.0.0.1:23765`) qua **Pinggy Tunnel** cho iPhone Safari (không dùng Google Drive).

## Notebook

| Notebook | Mục đích | Cách hoạt động |
| --- | --- | --- |
| [**ACE_Music_V1_Flash_Official_Kaggle.ipynb**](./ACE_Music_V1_Flash_Official_Kaggle.ipynb) [![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Official_Kaggle.ipynb) | **ACE-Music V1 Flash chính thức** (T2M, ABC Score, Cover, Plan · JSON, Stems) | Cài qua `install.sh` chính thức vào `/tmp`, tải model vào `/tmp/acemusic_models` (`int8` mặc định cho T4/P100), chạy `acemusic service start --model flash --port 23765`, xuất nhạc vào `/kaggle/working/outputs`, mở qua **Pinggy Tunnel** |

## Tối ưu cho Kaggle

- Toàn bộ binary (`ACEMUSIC_INSTALL_DIR`), runtime Python (`ACEMUSIC_RUNTIME_DIR`), cache `uv`/`hf`, và model đều nằm trong `/tmp` để tránh đầy giới hạn 20 GB của `/kaggle/working`.
- Chỉ các bài nhạc đã xuất nằm trong `/kaggle/working/outputs`.
- Dùng **Pinggy Tunnel** (SSH) thay cho `cloudflared` để tránh lỗi DNS trên 4G iPhone.

> **Trước khi chạy:** bật **Internet: On** và chọn **Accelerator: GPU T4 x2** (hoặc **GPU P100**) trong **Settings** của Kaggle.

## Cấu trúc repository

```text
.
├── ACE_Music_V1_Flash_Official_Kaggle.ipynb   # Notebook cài & chạy ACE-Music V1 Flash bản chính thức (Kaggle)
├── README.md
├── LICENSE
└── .gitignore
```

## Giấy phép

- **Mã nguồn repository này & code upstream:** [Apache License 2.0](./LICENSE).
- **Model weights:** xem điều khoản trên trang chính thức [ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
