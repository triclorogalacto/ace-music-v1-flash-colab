# ACE-Music-V1-Flash — Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Colab.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-ACE--Music--V1--Flash-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
[![Upstream GitHub](https://img.shields.io/badge/GitHub-ACE--Music%2FACE--Music--V1--Flash-181717?logo=github)](https://github.com/ACE-Music/ACE-Music-V1-Flash)

Repository này cung cấp **Google Colab notebook** và script tiện ích để cài đặt, chạy và tạo nhạc bằng model **[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)**.

## Giới thiệu nhanh

**ACE Music V1 Flash** là model tạo nhạc mã nguồn mở (open-weight) xây dựng trên **Qwen3.5 2B** dạng *looped transformer*, kết hợp với **DiT 2B** và audio decoder:

- Tạo bài hát hoàn chỉnh **lên đến 10 phút**, chất lượng **48 kHz stereo**.
- Hỗ trợ hát bằng **30 ngôn ngữ** hoặc nhạc không lời (*instrumental*).
- Hỗ trợ xuất/chỉnh sửa **score (ABC notation)**, cover bài hát và nhiều định dạng (`flac`, `mp3`, `wav`, `m4a`, `opus`, `ogg`).
- Có sẵn **CLI (`acemusic`)**, **Web UI** và **HTTP API** (`http://127.0.0.1:23765`).

## Yêu cầu GPU trên Google Colab

| GPU Colab | VRAM | Cấu hình LM khuyến nghị | Dung lượng tải (approx.) |
| --- | --- | --- | --- |
| **T4** (Free) | 15 GB | `lm-int8` | ~9.3 GB (`lm-int8` + `dit` + `decoder`) |
| **L4** (Pro) | 24 GB | `lm` (BF16) | ~10.6 GB (`lm` + `dit` + `decoder`) |
| **A100** (Pro+) | 40 / 80 GB | `lm` (BF16) | ~10.6 GB (`lm` + `dit` + `decoder`) |

> **Lưu ý:** Cần khoảng **15–20 GB dung lượng đĩa trống** trên máy Colab (mặc định thường đủ). Nếu bạn muốn tái sử dụng model giữa các phiên, có thể bật tùy chọn **Mount Google Drive** trong notebook.

## Cách sử dụng

1. Bấm nút **Open In Colab** ở đầu trang.
2. Vào menu **Runtime → Change runtime type**, chọn **GPU** (**T4**, **L4**, hoặc **A100**).
3. Chạy lần lượt các cell trong notebook [ACE_Music_V1_Flash_Colab.ipynb](./ACE_Music_V1_Flash_Colab.ipynb):
   - **Bước 1:** Kiểm tra GPU, RAM và dung lượng đĩa.
   - **Bước 2:** (Tùy chọn) Kết nối Google Drive để lưu model và bài hát.
   - **Bước 3:** Cài đặt `acemusic` CLI và môi trường Python chính thức.
   - **Bước 4:** Kiểm tra cấu hình phần cứng & tải weights từ Hugging Face (nếu dùng Drive cache).
   - **Bước 5:** Khởi động dịch vụ nền (`acemusic service start`).
   - **Bước 6:** Tạo nhạc từ mô tả (caption) và lời bài hát (lyrics tùy chọn), nghe trực tiếp và tải về máy.
   - **Bước 7:** (Tùy chọn) Chạy ví dụ có sẵn (`--example`).
   - **Bước 8:** (Tùy chọn) Gọi HTTP API bằng Python script [`scripts/generate_song.py`](./scripts/generate_song.py).
   - **Bước 9:** (Tùy chọn) Mở Web UI qua Cloudflare Tunnel.
   - **Bước 10:** Dừng service để giải phóng GPU/VRAM.

## Mẹo viết prompt & lyrics

- Mô tả ngắn gọn bằng tiếng Anh hoặc ngôn ngữ mong muốn: thể loại, nhạc cụ, tâm trạng, giọng hát, BPM.
  - Ví dụ: `warm indie folk, fingerpicked acoustic guitar, soft female vocal, 92 BPM`
- Nếu muốn **nhạc không lời**, để trống ô `lyrics`.
- Với bài hát có lời, dùng các tag phân đoạn trên dòng riêng:
  ```text
  [Verse]
  Morning light on the kitchen floor
  Coffee steam and an open door

  [Chorus]
  Stay a little longer
  ```

## Sử dụng helper script (HTTP API)

Sau khi `acemusic service start` đã chạy ở `http://127.0.0.1:23765`:

```bash
python scripts/generate_song.py \
  --caption "Warm jazz piano, brushed drums, 95 BPM" \
  --duration 60 \
  --seed 42 \
  --output jazz.flac
```

Hoặc kèm file lời bài hát:

```bash
python scripts/generate_song.py \
  --caption "Synth pop, bright female vocal, 118 BPM" \
  --lyrics-file lyrics.txt \
  --duration 120 \
  --abc \
  --output pop.flac
```

## Cấu trúc repository

```text
.
├── ACE_Music_V1_Flash_Colab.ipynb   # Notebook Google Colab chính
├── scripts/
│   └── generate_song.py             # Helper gọi HTTP API của acemusic
├── README.md
├── LICENSE
└── .gitignore
```

## Giấy phép

- **Mã nguồn repository này & code upstream:** [Apache License 2.0](./LICENSE).
- **Model weights (`ACE-Music/ACE-Music-V1-Flash`):** Phát hành theo [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash). Vui lòng xem điều khoản trên trang model trước khi sử dụng thương mại.
