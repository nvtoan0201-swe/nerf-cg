# Tàng Bản

Phòng trưng bày web với bảy hiện vật từ British Museum, dựng lại bằng NeRF (Instant-NGP). Chọn hiện vật trong bộ sưu tập, rồi kéo chuột, vuốt hoặc dùng các phím mũi tên trong khung xem. Thanh góc và nút **Đặt lại** cũng dùng được bằng bàn phím.

## Video demo

Không cài được thì xem video thao tác: chọn hiện vật, kéo chuột để xoay, dùng phím mũi tên, nút **+**, thanh góc và nút **Đặt lại**.

[![Video demo Tàng Bản](media/demo.gif)](media/demo.mp4)

Bấm vào ảnh động để mở [bản MP4 nét hơn](media/demo.mp4).

## Cấu trúc thư mục

```text
nerf-cg/
├── media/                 # Video demo (demo.mp4, demo.gif)
├── dist/                  # Trang web tĩnh đã build sẵn (HTML, CSS, JS, ảnh WebP)
│   └── assets/<hiện vật>/ # 72 khung hình render + orbit.json + thumbnail.webp
├── data/
│   ├── masks/boat/        # Mặt nạ tiền cảnh ảnh thuyền (tạo bằng SAM 2) — có trong repo
│   ├── raw/               # Ảnh gốc + mặt nạ tải từ British Museum   (tạo bởi fetch_data.py)
│   ├── work/              # Ảnh thu nhỏ, camera COLMAP, transforms.json (tạo bởi prepare.py / export_scene.py)
│   └── models/            # Checkpoint Instant-NGP *.ingp              (tạo bởi render.py)
├── scripts/
│   ├── fetch_data.py      # Tải ảnh và mặt nạ gốc
│   ├── prepare.py         # Thu nhỏ ảnh, ước lượng camera bằng COLMAP
│   ├── export_scene.py    # Xuất ảnh RGBA, transforms.json, quỹ đạo camera ảo
│   ├── render.py          # Huấn luyện NeRF và render khung hình cho web
│   └── build_ngp.sh       # Tải và biên dịch Instant-NGP (module Python pyngp)
└── requirements.txt
```

`data/raw/`, `data/work/` và `data/models/` có tổng dung lượng khoảng 12 GB nên không đưa lên GitHub (xem `.gitignore`). Có thể tạo lại toàn bộ bằng các bước ở mục [Tạo lại dữ liệu](#2-tạo-lại-dữ-liệu-và-khung-hình). Riêng `data/masks/boat/` được giữ trong repo vì bộ ảnh thuyền gốc không có mặt nạ.

## 1. Chạy bản demo (chỉ cần trình duyệt)

Yêu cầu: Git và Python 3. Chạy được trên Linux, macOS và Windows, không cần GPU.

```sh
git clone https://github.com/nvtoan0201-swe/nerf-cg.git
cd nerf-cg
python3 -m http.server 4173 --bind 127.0.0.1 --directory dist
```

Trên Windows, dùng `python` hoặc `py` thay cho `python3`. Mở <http://127.0.0.1:4173>. Thư mục `dist/` đã chứa sẵn ảnh render, không cần tải thêm dữ liệu.

Phải mở qua máy chủ HTTP như trên. Mở thẳng `dist/index.html` bằng `file://` thì trình duyệt sẽ chặn việc đọc `orbit.json`.

## 2. Tạo lại dữ liệu và khung hình

Phần này huấn luyện lại NeRF từ ảnh gốc. Cần GPU NVIDIA.

### 2.1. Yêu cầu hệ thống

| Thành phần | Phiên bản đã kiểm tra | Ghi chú |
|---|---|---|
| Hệ điều hành | Linux x86_64 | |
| GPU | NVIDIA RTX 4050 Laptop (6 GB VRAM) | Kiến trúc CUDA 8.9 |
| Driver NVIDIA | 595 | `nvidia-smi` phải chạy được |
| CUDA Toolkit | 13.2 | Cần `nvcc`; tương thích với driver |
| Python | 3.12 | |
| CMake, Ninja | CMake ≥ 3.21 | |
| Trình biên dịch C++ | GCC 15 | |
| Git, [uv](https://docs.astral.sh/uv/) | | |
| Dung lượng đĩa trống | ~15 GB | Ảnh gốc 8,8 GB, dữ liệu trung gian 2,1 GB, checkpoint 170 MB, bản build Instant-NGP |

Trên Ubuntu/Debian, cài các gói cơ bản:

```sh
sudo apt install build-essential cmake ninja-build git python3 curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Cài CUDA Toolkit theo [hướng dẫn của NVIDIA](https://developer.nvidia.com/cuda-downloads). Nếu Toolkit nằm ở thư mục riêng (ví dụ `/usr/local/cuda-13.2`), thêm vào môi trường:

```sh
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
nvcc --version   # kiểm tra
```

### 2.2. Tạo môi trường Python

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Các gói: `numpy`, `Pillow`, `pycolmap` (ước lượng camera), `scipy`.

### 2.3. Biên dịch Instant-NGP

```sh
./scripts/build_ngp.sh
```

Script tải Instant-NGP ở commit `abe236e` vào `.cache/instant-ngp`, vá hai lỗi biên dịch với CUDA 13.2 + GCC 15, rồi build module `pyngp` vào `.cache/ngp-build` (không có GUI, OptiX, Vulkan). Quá trình build mất khoảng 10–30 phút.

Biến môi trường tùy chọn:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `TCNN_CUDA_ARCHITECTURES` | tự nhận từ `nvidia-smi` | Kiến trúc GPU, ví dụ `89` cho RTX 40xx, `86` cho RTX 30xx, `75` cho RTX 20xx/T4, `120` cho RTX 50xx |
| `NGP_BUILD_JOBS` | `5` | Số luồng biên dịch; giảm nếu thiếu RAM |
| `CUDA_HOME` | suy ra từ `nvcc` | Thư mục CUDA Toolkit |
| `NGP_SOURCE`, `NGP_BUILD_DIR` | `.cache/instant-ngp`, `.cache/ngp-build` | Nơi đặt mã nguồn và bản build |
| `NGP_PYTHON` | `.venv/bin/python` | Python dùng để build `pyngp` |

Kiểm tra:

```sh
PYTHONPATH="$PWD/.cache/ngp-build" .venv/bin/python -c "import pyngp; print('ok')"
```

### 2.4. Tải dữ liệu gốc

```sh
.venv/bin/python scripts/fetch_data.py            # cả 7 hiện vật
.venv/bin/python scripts/fetch_data.py boat amun  # hoặc chỉ một số hiện vật
```

Ảnh và mặt nạ được tải từ các repo BritishMuseumDH ở commit cố định vào `data/raw/<repo>-master/`. Chạy lại lệnh sẽ bỏ qua phần đã tải.

Tên hiện vật hợp lệ: `alexander`, `vespasian`, `amaravati`, `ramesses`, `amun`, `virgin`, `boat`.

### 2.5. Dựng lại từng hiện vật

```sh
for artifact in alexander vespasian amaravati ramesses amun virgin boat; do
    .venv/bin/python scripts/prepare.py "$artifact"
    .venv/bin/python scripts/export_scene.py "$artifact"
    PYTHONPATH="$PWD/.cache/ngp-build" .venv/bin/python scripts/render.py "$artifact"
done
```

Ý nghĩa từng bước:

1. **`prepare.py`** — chọn và thu nhỏ ảnh vào `data/work/<hiện vật>/images`, chạy COLMAP (qua `pycolmap`) để ước lượng tư thế camera. Tùy chọn `--threads N` (mặc định 6). Nếu đã có `images.bin` thì bỏ qua.
2. **`export_scene.py`** — ghép ảnh với mặt nạ thành ảnh RGBA, ghi `transforms.json` cho Instant-NGP và `camera-path.json` cho quỹ đạo camera ảo.
3. **`render.py`** — huấn luyện NeRF (mặc định 4200 bước), lưu checkpoint vào `data/models/<hiện vật>.ingp`, rồi render 72 khung hình WebP vào `dist/assets/<hiện vật>/`.

Tùy chọn của `render.py`:

| Tùy chọn | Ý nghĩa |
|---|---|
| `--reuse` | Dùng checkpoint đã lưu, không huấn luyện lại |
| `--steps N` | Số bước huấn luyện (mặc định 4200) |
| `--width`, `--height` | Kích thước khung hình (mặc định 736×640, thuyền 960×600) |
| `--spp N` | Số mẫu mỗi điểm ảnh khi render (mặc định 4) |
| `--sample` | Render vài khung thử vào `data/work/<hiện vật>/sample` thay vì `dist/` |

Sau khi xong, chạy lại bản demo ở mục 1 để xem kết quả.

### 2.6. Dùng checkpoint có sẵn (bỏ qua huấn luyện)

Checkpoint của cả 7 hiện vật nằm ở [release `models-v1`](https://github.com/nvtoan0201-swe/nerf-cg/releases/tag/models-v1), mỗi tệp khoảng 25 MB:

```sh
mkdir -p data/models
gh release download models-v1 --repo nvtoan0201-swe/nerf-cg --dir data/models
(cd data/models && sha256sum -c SHA256SUMS)
```

Không có `gh` thì tải thủ công từ trang release vào `data/models/`. Vẫn cần chạy `fetch_data.py`, `prepare.py` và `export_scene.py` để có quỹ đạo camera, sau đó:

```sh
PYTHONPATH="$PWD/.cache/ngp-build" .venv/bin/python scripts/render.py <hiện vật> --reuse
```

Checkpoint được tạo bằng Instant-NGP commit `abe236e`. Hãy giữ nguyên commit này trong `build_ngp.sh` để nạp được checkpoint.

### 2.7. Lỗi thường gặp

- **`nvcc: command not found`** khi build: chưa thêm `$CUDA_HOME/bin` vào `PATH`.
- **`ImportError: libcudart.so...`** khi chạy `render.py`: thêm `$CUDA_HOME/lib64` vào `LD_LIBRARY_PATH`.
- **`ModuleNotFoundError: pyngp`**: thiếu `PYTHONPATH="$PWD/.cache/ngp-build"` hoặc build chưa thành công.
- **Hết bộ nhớ GPU**: giảm `--width/--height` hoặc đóng ứng dụng khác dùng GPU.
- **Build lỗi với GPU khác**: đặt `TCNN_CUDA_ARCHITECTURES` đúng kiến trúc, xóa `.cache/ngp-build` rồi build lại.
- **Build lỗi với CUDA/GCC khác phiên bản**: hai bản vá trong `build_ngp.sh` dành cho CUDA 13.2 + GCC 15. Với CUDA 12.x, có thể cần GCC ≤ 13 (`export CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13`).

## Nguồn

Ảnh và mặt nạ gốc của Daniel Pett, Lloyd de Beer và các cộng tác viên MicroPasts. © Trustees of the British Museum. Dữ liệu, mặt nạ trong `data/masks/` và các ảnh kết xuất từ dữ liệu được ghi nguồn theo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (xem `dist/assets/LICENSE-BRITISH-MUSEUM.txt`).

- [Alexander Đại đế](https://github.com/BritishMuseumDH/alexanderTheGreat)
- [Hoàng đế Vespasian](https://github.com/BritishMuseumDH/vespasian)
- [Sư tử đá Amaravati](https://github.com/BritishMuseumDH/amaravatiGuardianLion)
- [Tượng Ramesses IV](https://github.com/BritishMuseumDH/ramesesIV)
- [Tượng cừu thần Amun](https://github.com/BritishMuseumDH/amunRam)
- [Tượng Đức Mẹ và Hài Nhi](https://github.com/BritishMuseumDH/virginAndChild)
- [Thuyền Ai Cập cổ](https://github.com/BritishMuseumDH/egyptianBoat)
- [Instant-NGP](https://github.com/NVlabs/instant-ngp)
- [SAM 2](https://github.com/facebookresearch/sam2) (tạo mặt nạ ảnh thuyền)
