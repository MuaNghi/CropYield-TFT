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

---

## CropYield-TFT V2

### Research scope

- Red River Delta: 11 historical provinces.
- Mekong Delta: 13 historical provinces.
- Integrated dataset: 1,110 records.
- Available yield labels: 1,079.
- Experimental configurations: 20.
- TFT ensemble seeds: 42, 43, 44.
- Retrospective prediction cases: 236.

### V2 test results (142 matched samples)

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| GRU | 0.238978 | 0.416951 | 0.785853 |
| LSTM | 0.253447 | 0.438149 | 0.763525 |
| TFT Compact | 0.286149 | 0.404297 | 0.798654 |
| TFT Full | 0.294161 | 0.441870 | 0.759492 |
| Ridge History | 0.329041 | 0.462882 | 0.736074 |

TFT Full remains the predefined primary research model.
GRU achieved the lowest test MAE.

### Run the dual-version dashboard

```powershell
& .\.venv-dl\Scripts\python.exe -u .\app\server_dashboard.py --port 8766
```

- V1: http://127.0.0.1:8766/
- V2: http://127.0.0.1:8766/v2
- V2 API: http://127.0.0.1:8766/api/v2/health

### Data sources

- NSO Vietnam
- Vietnamese Mekong Delta Rice Yield Dataset (Kaggle)
- NASA POWER
- RiceAtlas
- ISRIC SoilGrids

### Research limitations

- Retrospective replay for 2020-2024 only.
- Historical administrative boundaries.
- Historical publication vintage is not fully verified.
- Mekong cultivation area unit metadata remains unverified.
- Combined-season forecast uses the final harvest reference.
- Can Tho soil quality remains conditional.
- TFT Full test P10-P90 coverage: 60.56%.
- V2 XAI integration and full system testing remain pending.

