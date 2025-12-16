# Thuật Toán Phân Cụm (Clustering Algorithms)

Dự án triển khai hai thuật toán phân cụm phổ biến: K-Means và DBSCAN với tài liệu chi tiết bằng tiếng Việt.

## Mục Lục
- [Tổng Quan](#tổng-quan)
- [Cài Đặt](#cài-đặt)
- [Sử Dụng](#sử-dụng)
- [Thuật Toán](#thuật-toán)
- [Dataset](#dataset)
- [Kết Quả](#kết-quả)

## Tổng Quan

Dự án này triển khai và so sánh hai thuật toán phân cụm:
1. **K-Means**: Thuật toán phân cụm dựa trên centroid
2. **DBSCAN**: Thuật toán phân cụm dựa trên mật độ

## Cài Đặt

```bash
pip install -r requirements.txt
```

## Sử Dụng

```bash
python main.py
```

## Cấu Trúc Dự Án

```
clustering-algorithms/
├── README.md
├── requirements.txt
├── main.py
├── data/
│   └── dataset.csv
├── algorithms/
│   ├── __init__.py
│   ├── kmeans.py
│   └── dbscan.py
├── utils/
│   ├── __init__.py
│   ├── data_loader.py
│   └── visualizer.py
└── docs/
    └── documentation.md
```
