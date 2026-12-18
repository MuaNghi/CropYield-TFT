# Hướng dẫn dành cho thành viên nhóm

## 1. Yêu cầu

- Windows
- Git
- Python 3.12
- VS Code

## 2. Clone dự án

Clone repository về đúng thư mục:

D:\CropYield-TFT

Một số mã nguồn và báo cáo đang sử dụng đường dẫn tuyệt đối.
Không tự sửa các file JSON đã đóng băng vì có thể làm thay đổi SHA256.

## 3. Tạo môi trường Deep Learning

Mở PowerShell tại thư mục dự án:

    py -3.12 -m venv .venv-dl

    .\.venv-dl\Scripts\python.exe -m pip install --upgrade pip

    .\.venv-dl\Scripts\python.exe -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu

    .\.venv-dl\Scripts\python.exe -m pip install -r requirements-dl.txt

    .\.venv-dl\Scripts\python.exe -m pip check

## 4. Chạy website

    .\.venv-dl\Scripts\python.exe app/server.py --port 8765

Mở trình duyệt tại:

http://127.0.0.1:8765

Giữ terminal hoạt động trong khi sử dụng website.

## 5. Môi trường Machine Learning nếu cần

    py -3.12 -m venv .venv

    .\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt

## 6. Quy tắc làm việc nhóm

- Không ghi đè checkpoint đã đóng băng.
- Không thay đổi nhãn của tập Test.
- Tạo nhánh riêng cho nhiệm vụ của từng thành viên.
- Sử dụng Pull Request khi tích hợp mã nguồn.
- Không commit thư mục venv, dữ liệu thô hoặc API key.

## 7. Dữ liệu và giới hạn

Repository phục vụ tái lập kết quả và chạy demo từ dữ liệu đã xử lý.
Các bước thu thập lại dữ liệu có thể yêu cầu tải lại nguồn gốc.

Demo hiện chỉ hỗ trợ dự báo hồi cứu 2020-2024.
