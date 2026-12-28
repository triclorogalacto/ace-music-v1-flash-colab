# ACE-Music-V1-Flash — Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/triclorogalacto/ace-music-v1-flash-colab/blob/main/ACE_Music_V1_Flash_Colab.ipynb)
[![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-ACE--Music--V1--Flash-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)
[![Upstream GitHub](https://img.shields.io/badge/GitHub-ACE--Music%2FACE--Music--V1--Flash-181717?logo=github)](https://github.com/ACE-Music/ACE-Music-V1-Flash)

Repository này cung cấp **Google Colab notebook** và script tiện ích để cài đặt, chạy, tạo nhạc và **cover bài hát** bằng model **[ACE-Music/ACE-Music-V1-Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)**. Không cần kết nối Google Drive, không dùng SheetSage2 (CC BY-NC 4.0) và đã bỏ bước warm-up khi khởi động.

## Giới thiệu nhanh

**ACE Music V1 Flash** là model tạo nhạc mã nguồn mở (open-weight) xây dựng trên **Qwen3.5 2B** dạng *looped transformer*, kết hợp với **DiT 2B** và audio decoder:

- Tạo bài hát hoàn chỉnh **lên đến 10 phút**, chất lượng **48 kHz stereo**.
- Hỗ trợ hát bằng **30 ngôn ngữ** hoặc nhạc không lời (*instrumental*).
- **Cover bài hát** với pipeline giấy phép mở (thương mại được): **Basic Pitch** (`Apache-2.0`) chuyển audio → MIDI, sau đó **music21** (`BSD-3-Clause`) + **converter21** (`MIT`) chuyển MIDI → ABC notation.
- Hỗ trợ nhiều định dạng (`flac`, `mp3`, `wav`, `m4a`, `opus`, `ogg`).
- Có sẵn **CLI (`acemusic`)**, **Web UI** và **HTTP API** (`http://127.0.0.1:23765`).

## Yêu cầu GPU trên Google Colab

| GPU Colab | VRAM | Cấu hình LM khuyến nghị | Dung lượng tải (approx.) |
| --- | --- | --- | --- |
| **T4** (Free) | 15 GB | `lm-int8` | ~9.3 GB (`lm-int8` + `dit` + `decoder`) |
| **L4** (Pro) | 24 GB | `lm` (BF16) | ~10.6 GB (`lm` + `dit` + `decoder`) |
| **A100** (Pro+) | 40 / 80 GB | `lm` (BF16) | ~10.6 GB (`lm` + `dit` + `decoder`) |

## Cách sử dụng

1. Bấm nút **Open In Colab** ở đầu trang.
2. Vào menu **Runtime → Change runtime type**, chọn **GPU** (**T4**, **L4**, hoặc **A100**).
3. Chạy lần lượt các cell trong notebook [ACE_Music_V1_Flash_Colab.ipynb](./ACE_Music_V1_Flash_Colab.ipynb):
   - **Bước 1:** Kiểm tra GPU, RAM và dung lượng đĩa.
   - **Bước 2:** Cài đặt `acemusic` CLI và môi trường Python chính thức (lưu trực tiếp trên đĩa cục bộ Colab).
   - **Bước 3:** (Tùy chọn) Tải bản lượng tử hóa chỉ định từ Hugging Face (`lm`, `lm-int8`, `lm-int4`).
   - **Bước 4:** Bỏ qua **warm-up** model và khởi động dịch vụ nền (`acemusic service start`) gần như tức thì.
   - **Bước 5:** Tạo bài hát mới từ mô tả (caption) và lời bài hát (lyrics tùy chọn), nghe trực tiếp và tải về máy.
   - **Bước 6:** **Cover bài hát** (không dùng SheetSage2):
     - **6.1:** Cài đặt `basic-pitch`, `onnxruntime`, `music21`, `converter21`.
     - **6.2:** Upload file âm thanh gốc (`.mp3`/`.wav`/`.flac`/`.m4a`), nhập đường dẫn file, hoặc dán bản nhạc **ABC notation** → tự chuyển `Audio → MIDI → ABC` rồi gọi `acemusic run --score`.
   - **Bước 7:** (Tùy chọn) Chạy ví dụ có sẵn (`--example`).
   - **Bước 8:** (Tùy chọn) Gọi HTTP API bằng Python.
   - **Bước 9:** (Tùy chọn) Mở Web UI qua Cloudflare Tunnel.
   - **Bước 10:** Dừng service để giải phóng GPU/VRAM.

> **Lưu ý về `music21`:** `music21` gốc chỉ hỗ trợ **import** (đọc) file ABC chứ chưa hỗ trợ export ABC gốc. Vì vậy repository dùng thêm gói **`converter21`** (MIT) và gọi `converter21.register()` để mở rộng `score.write("abc", fp=...)` cho `music21`.

## Chạy cover bằng CLI

```bash
# 1. Chuyển audio -> MIDI -> ABC (Basic Pitch ONNX + music21 + converter21)
pip install "librosa>=0.8.0" "mir_eval>=0.6.0" "pretty_midi>=0.2.9" "resampy>=0.2.2,<0.4.3" scikit-learn "scipy>=1.4.1" soundfile typing_extensions onnxruntime music21 converter21
pip install --no-deps basic-pitch==0.4.0
python scripts/audio_to_abc.py original.mp3 -o score.abc

# 2. Tạo bản cover từ file ABC
acemusic run "Acoustic folk, fingerpicked guitar, soft female vocal" \
  --score score.abc --lyrics-file lyrics.txt -o cover.flac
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
│   ├── audio_to_abc.py              # Chuyển audio -> MIDI (Basic Pitch) -> ABC (music21 + converter21)
│   ├── disable_warmup.py            # Vá acemusic/engine.py để bỏ qua warm-up khi khởi động
│   └── generate_song.py             # Helper gọi HTTP API của acemusic
├── README.md
├── LICENSE
└── .gitignore
```

## Giấy phép

- **Mã nguồn repository này & code upstream:** [Apache License 2.0](./LICENSE).
- **Model weights (`ACE-Music/ACE-Music-V1-Flash`):** Phát hành theo [ACE Music v1 Flash Community License Agreement](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
- **Công cụ cover (audio → ABC):**
  - `basic-pitch`: **Apache-2.0**
  - `music21`: **BSD-3-Clause**
  - `converter21`: **MIT**
