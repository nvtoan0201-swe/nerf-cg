# Tàng Bản

Phòng trưng bày web với ba hiện vật từ British Museum. Chọn hiện vật trong bộ sưu tập, rồi kéo chuột, vuốt hoặc dùng các phím mũi tên trong khung xem. Thanh góc và nút **Đặt lại** cũng dùng được bằng bàn phím.

## Chạy bản demo

Từ thư mục dự án, chạy `python3 -m http.server 4173 --bind 127.0.0.1 --directory dist` rồi mở [phòng trưng bày](http://127.0.0.1:4173). Thư mục `dist/` gồm các tệp web tĩnh và ảnh WebP kết xuất từ NeRF. Máy xem chỉ cần trình duyệt.

## Tạo lại dữ liệu và khung nhìn

Trên Linux, chuẩn bị Python 3.12, CUDA Toolkit tương thích driver NVIDIA, CMake, Ninja, trình biên dịch C++ và Git. Cấu hình GPU mặc định dùng kiến trúc CUDA 8.9 của RTX 4050. Đặt biến `TCNN_CUDA_ARCHITECTURES` nếu cần kiến trúc khác.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/fetch_data.py alexander vespasian amaravati
./scripts/build_ngp.sh

for artifact in alexander vespasian amaravati; do
    .venv/bin/python scripts/prepare.py "$artifact"
    .venv/bin/python scripts/export_scene.py "$artifact"
    PYTHONPATH="$PWD/.cache/ngp-build" .venv/bin/python scripts/render.py "$artifact"
done
```

Thêm thư mục thư viện CUDA vào `LD_LIBRARY_PATH` nếu Toolkit được cài ở vị trí riêng. Có thể thêm `--reuse` khi chạy `render.py` để render lại từ mô hình đã huấn luyện.

- `data/raw/` chứa ảnh chụp, mặt nạ và giấy phép gốc.
- `data/work/` chứa bản ảnh giảm kích thước, camera COLMAP, ảnh RGBA huấn luyện, `transforms.json` và quỹ đạo camera.
- `data/models/` chứa các checkpoint Instant-NGP.
- `dist/assets/` chứa các khung hình render từ camera ảo và tệp chỉ mục góc nhìn cho trình duyệt.

## Nguồn

Ảnh và mặt nạ của Daniel Pett, British Museum. © Trustees of the British Museum. Dữ liệu và các ảnh kết xuất từ dữ liệu được ghi nguồn theo [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

- [Alexander Đại đế](https://github.com/BritishMuseumDH/alexanderTheGreat)
- [Hoàng đế Vespasian](https://github.com/BritishMuseumDH/vespasian)
- [Sư tử đá Amaravati](https://github.com/BritishMuseumDH/amaravatiGuardianLion)
- [Instant-NGP](https://github.com/NVlabs/instant-ngp)
