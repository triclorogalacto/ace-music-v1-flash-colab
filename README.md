# ACE-Music-V1-Flash — Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Colab.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-ACE--Music--V1--Flash-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
[![Upstream GitHub](https://img.shields.io/badge/GitHub-ACE--Music%2FACE--Music--V1--Flash-181717?logo=github)](https://github.com/ACE-Music/ACE-Music-V1-Flash)

Repository này cung cấp **Google Colab notebook** và script tiện ích để cài đặt, chạy, tạo nhạc và **cover bài hát** bằng model **[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)**. Không cần kết nối Google Drive.

## Giới thiệu nhanh

**ACE Music V1 Flash** là model tạo nhạc mã nguồn mở (open-weight) xây dựng trên **Qwen3.5 2B** dạng *looped transformer*, kết hợp với **DiT 2B** và audio decoder:

- Tạo bài hát hoàn chỉnh **lên đến 10 phút**, chất lượng **48 kHz stereo**.
- Hỗ trợ hát bằng **30 ngôn ngữ** hoặc nhạc không lời (*instrumental*).
- **Cover bài hát** từ file âm thanh (thông qua **SheetSage2**) hoặc từ bản nhạc **ABC notation**.
- Hỗ trợ nhiều định dạng (`flac`, `mp3`, `wav`, `m4a`, `opus`, `ogg`).
- Có sẵn **CLI (`acemusic`)**, **Web UI** và **HTTP API** (`http://127.0.0.1:23765`).

## Yêu cầu GPU trên Google Colab

| GPU Colab | VRAM | Cấu hình LM khuyến nghị | Dung lượng tải (approx.) |
| --- | --- | --- | --- |
| **T4** (Free) | 15 GB | `lm-int8` | ~9.3 GB (`lm-int8` + `dit` + `decoder`) |
| **L4** (Pro) | 24 GB | `lm` (BF16) | ~10.6 GB (`lm` + `dit` + `decoder`) |
| **A100** (Pro+) | 40 / 80 GB | `lm` (BF16) | ~10.6 GB (`lm` + `dit` + `decoder`) |

> **Lưu ý khi dùng Cover từ file âm thanh (SheetSage2):** Cần tải thêm ~2.7 GB (weights `SheetSage2` + `MERT-v2-FullSong`) và khoảng ~6 GB VRAM trong lúc tách giai điệu. Model weights của SheetSage2 phát hành theo giấy phép **CC BY-NC 4.0** (phi thương mại).

## Cách sử dụng

1. Bấm nút **Open In Colab** ở đầu trang.
2. Vào menu **Runtime → Change runtime type**, chọn **GPU** (**T4**, **L4**, hoặc **A100**).
3. Chạy lần lượt các cell trong notebook [ACE_Music_V1_Flash_Colab.ipynb](./ACE_Music_V1_Flash_Colab.ipynb):
   - **Bước 1:** Kiểm tra GPU, RAM và dung lượng đĩa.
   - **Bước 2:** Cài đặt `acemusic` CLI và môi trường Python chính thức (lưu trực tiếp trên đĩa cục bộ Colab).
   - **Bước 3:** (Tùy chọn) Tải bản lượng tử hóa chỉ định từ Hugging Face (`lm`, `lm-int8`, `lm-int4`).
   - **Bước 4:** Bỏ qua **warm-up** model và khởi động dịch vụ nền (`acemusic service start`) gần như tức thì.
   - **Bước 5:** Tạo bài hát mới từ mô tả (caption) và lời bài hát (lyrics tùy chọn), nghe trực tiếp và tải về máy.
   - **Bước 6:** **Cover bài hát**:
     - **6.1:** Cài đặt `SheetSage2` (nếu cover từ file âm thanh `.mp3`/`.wav`/`.flac`/`.m4a`).
     - **6.2:** Upload file âm thanh gốc, nhập đường dẫn file, hoặc dán bản nhạc **ABC notation** để phối lại theo phong cách mới.
   - **Bước 7:** (Tùy chọn) Chạy ví dụ có sẵn (`--example`).
   - **Bước 8:** (Tùy chọn) Gọi HTTP API bằng Python.
   - **Bước 9:** (Tùy chọn) Mở Web UI qua Cloudflare Tunnel.
   - **Bước 10:** Dừng service để giải phóng GPU/VRAM.

## Mẹo viết prompt, lyrics & cover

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
- Khi **cover bằng CLI**:
  ```bash
  # Cover từ file âm thanh (cần đã cài SheetSage2)
  acemusic run "Acoustic folk, fingerpicked guitar, soft female vocal" \
    --cover original.mp3 --lyrics-file lyrics.txt -o cover.flac

  # Cover trực tiếp từ file ABC score (không cần SheetSage2)
  acemusic run "Jazz trio, brushed drums, warm upright bass" \
    --score score.abc -o jazz_cover.flac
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

## Cấu trúc repository

```text
.
├── ACE_Music_V1_Flash_Colab.ipynb   # Notebook Google Colab chính (tạo nhạc + cover)
├── scripts/
│   ├── disable_warmup.py            # Vá acemusic/engine.py để bỏ qua warm-up khi khởi động
│   └── generate_song.py             # Helper gọi HTTP API của acemusic
├── README.md
├── LICENSE
└── .gitignore
```

## Giấy phép

- **Mã nguồn repository này & code upstream:** [Apache License 2.0](./LICENSE).
- **Model weights (`ACE-Music/ACE-Music-V1-Flash`):** Phát hành theo [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
- **SheetSage2 (tùy chọn cho cover từ audio):** [CC BY-NC 4.0](https://huggingface.co/m-a-p/SheetSage2) (phi thương mại).
