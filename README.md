# CropYield TFT

## Đề tài

Nghiên cứu mô hình Temporal Fusion Transformer trong dự báo năng suất cây trồng dựa trên dữ liệu môi trường và điều kiện canh tác.

## Giới thiệu

Đồ án môn Học máy - ICTU.

Đối tượng nghiên cứu: năng suất lúa tại 11 tỉnh, thành phố trong giai đoạn 2010-2024.

## Mô hình

- Linear Regression
- Ridge Regression
- Random Forest
- XGBoost
- LSTM
- GRU
- Temporal Fusion Transformer

## Kết quả TFT Full trên Test

| Chỉ số | Giá trị |
|---|---:|
| MAE | 0.242242 tấn/ha |
| RMSE | 0.478546 tấn/ha |
| R2 | 0.672585 |
| MAPE | 5.127337% |
| Coverage P10-P90 | 71.212121% |

Đánh giá hồi cứu trên 66 mẫu thuộc giai đoạn 2022-2024.

TFT Full là mô hình nghiên cứu chính, nhưng Ridge Current Matched có MAE Test thấp hơn.

## Sản phẩm

Website demo dự báo năng suất lúa:

http://127.0.0.1:8765

## Hướng dẫn chạy

Xem TEAM_SETUP.md.

## Nguồn dữ liệu

- NSO Việt Nam: số liệu năng suất và diện tích.
- NASA POWER: dữ liệu khí tượng.
- RiceAtlas: lịch mùa vụ tham chiếu.
- ISRIC SoilGrids: đặc tính đất.

Dữ liệu thô và môi trường Python không được lưu trong repository.

Việc sử dụng lại và phân phối dữ liệu phải tuân thủ điều khoản của từng nguồn.

## Phạm vi

Sản phẩm demo dự báo hồi cứu, không phải hệ thống dự báo mùa vụ thương mại.
