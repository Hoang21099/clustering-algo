"""
Chương trình chính để chạy và so sánh thuật toán K-Means và DBSCAN
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from algorithms.kmeans import KMeansClusterer
from algorithms.dbscan import DBSCANClusterer
from utils.data_loader import DataLoader
from utils.visualizer import ClusteringVisualizer

def main():
    """
    Hàm chính để chạy demo thuật toán phân cụm
    """
    print("=" * 60)
    print("DEMO THUẬT TOÁN PHÂN CỤM: K-MEANS VÀ DBSCAN")
    print("=" * 60)
    
    # Khởi tạo các đối tượng
    data_loader = DataLoader()
    visualizer = ClusteringVisualizer()
    
    # 1. Tải và chuẩn bị dữ liệu
    print("\n1. CHUẨN BỊ DỮ LIỆU")
    print("-" * 30)
    
    # Sử dụng dữ liệu Mall Customer (mô phỏng)
    print("Đang tải dữ liệu Mall Customer Segmentation...")
    X, df_original = data_loader.prepare_mall_customer_data()
    print(f"Kích thước dữ liệu: {X.shape}")
    print(f"Đặc trưng: Annual Income, Spending Score")
    
    # Chuẩn hóa dữ liệu
    X_normalized = data_loader.normalize_data(X)
    print("Đã chuẩn hóa dữ liệu.")
    
    # 2. Triển khai K-Means
    print("\n2. THUẬT TOÁN K-MEANS")
    print("-" * 30)
    
    # Tìm k tối ưu
    kmeans = KMeansClusterer()
    print("Đang tìm số cụm tối ưu bằng phương pháp Elbow...")
    optimal_k, _ = kmeans.find_optimal_k(X_normalized, range(2, 9))
    print(f"Số cụm tối ưu được đề xuất: {optimal_k}")
    
    # Huấn luyện K-Means với k tối ưu
    kmeans = KMeansClusterer(n_clusters=optimal_k)
    kmeans_labels = kmeans.fit_predict(X_normalized)
    
    # Đánh giá K-Means
    kmeans_metrics = kmeans.evaluate_clustering(X_normalized)
    print(f"Kết quả K-Means:")
    print(f"  - Số cụm: {optimal_k}")
    print(f"  - Inertia: {kmeans_metrics['inertia']:.3f}")
    print(f"  - Silhouette Score: {kmeans_metrics['silhouette_score']:.3f}")
    
    # 3. Triển khai DBSCAN
    print("\n3. THUẬT TOÁN DBSCAN")
    print("-" * 30)
    
    # Tìm eps tối ưu
    dbscan = DBSCANClusterer(min_samples=5)
    print("Đang tìm eps tối ưu bằng k-distance graph...")
    optimal_eps, _ = dbscan.find_optimal_eps(X_normalized)
    print(f"Eps tối ưu được đề xuất: {optimal_eps:.3f}")
    
    # Tìm tham số tối ưu
    print("Đang tối ưu hóa tham số...")
    best_params, _ = dbscan.parameter_tuning(X_normalized)
    if best_params:
        print(f"Tham số tối ưu: eps={best_params['eps']:.3f}, min_samples={best_params['min_samples']}")
        dbscan = DBSCANClusterer(eps=best_params['eps'], min_samples=best_params['min_samples'])
    else:
        print(f"Sử dụng tham số mặc định: eps={optimal_eps:.3f}, min_samples=5")
        dbscan = DBSCANClusterer(eps=optimal_eps, min_samples=5)
    
    # Huấn luyện DBSCAN
    dbscan_labels = dbscan.fit_predict(X_normalized)
    
    # Đánh giá DBSCAN
    dbscan_metrics = dbscan.evaluate_clustering(X_normalized)
    print(f"Kết quả DBSCAN:")
    print(f"  - Số cụm: {dbscan_metrics['n_clusters']}")
    print(f"  - Số điểm noise: {dbscan_metrics['n_noise']}")
    print(f"  - Tỷ lệ noise: {dbscan_metrics['noise_ratio']:.3f}")
    print(f"  - Silhouette Score: {dbscan_metrics['silhouette_score']:.3f}")
    
    # 4. Trực quan hóa kết quả
    print("\n4. TRỰC QUAN HÓA KẾT QUẢ")
    print("-" * 30)
    
    feature_names = ['Annual Income (Normalized)', 'Spending Score (Normalized)']
    
    # So sánh hai thuật toán
    print("Đang tạo biểu đồ so sánh...")
    fig_comparison = visualizer.plot_comparison(
        X_normalized, kmeans_labels, dbscan_labels,
        feature_names=feature_names,
        title="So Sánh K-Means và DBSCAN"
    )
    plt.show()
    
    # Biểu đồ Elbow cho K-Means
    print("Đang tạo biểu đồ Elbow...")
    fig_elbow = kmeans.plot_elbow_curve(X_normalized, range(2, 9))
    plt.show()
    
    # K-distance graph cho DBSCAN
    print("Đang tạo k-distance graph...")
    fig_kdist = dbscan.plot_k_distance_graph(X_normalized)
    plt.show()
    
    # So sánh metrics
    print("Đang tạo biểu đồ so sánh metrics...")
    fig_metrics = visualizer.plot_metrics_comparison(kmeans_metrics, dbscan_metrics)
    plt.show()
    
    # Đặc trưng các cụm
    print("Đang tạo biểu đồ đặc trưng cụm...")
    fig_kmeans_char = visualizer.plot_cluster_characteristics(
        X_normalized, kmeans_labels, "K-Means"
    )
    plt.show()
    
    fig_dbscan_char = visualizer.plot_cluster_characteristics(
        X_normalized, dbscan_labels, "DBSCAN"
    )
    plt.show()
    
    # 5. Kết luận
    print("\n5. KẾT LUẬN")
    print("-" * 30)
    print("So sánh tổng quan:")
    print(f"K-Means:")
    print(f"  ✓ Tạo ra {optimal_k} cụm rõ ràng")
    print(f"  ✓ Silhouette Score: {kmeans_metrics['silhouette_score']:.3f}")
    print(f"  ✓ Phù hợp với dữ liệu có cụm hình cầu")
    
    print(f"\nDBSCAN:")
    print(f"  ✓ Tìm thấy {dbscan_metrics['n_clusters']} cụm")
    print(f"  ✓ Phát hiện {dbscan_metrics['n_noise']} điểm noise ({dbscan_metrics['noise_ratio']:.1%})")
    print(f"  ✓ Silhouette Score: {dbscan_metrics['silhouette_score']:.3f}")
    print(f"  ✓ Phù hợp với dữ liệu có cụm bất kỳ hình dạng")
    
    # Khuyến nghị
    if kmeans_metrics['silhouette_score'] > dbscan_metrics['silhouette_score']:
        print(f"\n🏆 Khuyến nghị: K-Means cho dataset này (Silhouette Score cao hơn)")
    else:
        print(f"\n🏆 Khuyến nghị: DBSCAN cho dataset này (Silhouette Score cao hơn)")
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH DEMO!")
    print("Kiểm tra thư mục 'docs/documentation.md' để xem tài liệu chi tiết.")
    print("=" * 60)

def demo_with_iris():
    """
    Demo với dữ liệu Iris
    """
    print("\n" + "=" * 60)
    print("DEMO VỚI DỮ LIỆU IRIS")
    print("=" * 60)
    
    data_loader = DataLoader()
    visualizer = ClusteringVisualizer()
    
    # Tải dữ liệu Iris
    X, y_true, feature_names = data_loader.load_iris_data()
    X_normalized = data_loader.normalize_data(X)
    
    print(f"Dữ liệu Iris: {X.shape}")
    print(f"Đặc trưng: {feature_names}")
    print(f"Số lớp thực tế: {len(set(y_true))}")
    
    # K-Means
    kmeans = KMeansClusterer(n_clusters=3)
    kmeans_labels = kmeans.fit_predict(X_normalized)
    kmeans_metrics = kmeans.evaluate_clustering(X_normalized, y_true)
    
    # DBSCAN
    dbscan = DBSCANClusterer()
    optimal_eps, _ = dbscan.find_optimal_eps(X_normalized)
    dbscan = DBSCANClusterer(eps=optimal_eps, min_samples=3)
    dbscan_labels = dbscan.fit_predict(X_normalized)
    dbscan_metrics = dbscan.evaluate_clustering(X_normalized, y_true)
    
    # Trực quan hóa
    fig_comparison = visualizer.plot_comparison(
        X_normalized, kmeans_labels, dbscan_labels, y_true,
        feature_names=feature_names[:2],
        title="So Sánh Thuật Toán với Dữ Liệu Iris"
    )
    plt.show()
    
    # In kết quả
    print(f"\nKết quả với dữ liệu Iris:")
    print(f"K-Means - ARI: {kmeans_metrics['adjusted_rand_score']:.3f}, "
          f"NMI: {kmeans_metrics['normalized_mutual_info']:.3f}")
    print(f"DBSCAN - ARI: {dbscan_metrics['adjusted_rand_score']:.3f}, "
          f"NMI: {dbscan_metrics['normalized_mutual_info']:.3f}")

if __name__ == "__main__":
    # Chạy demo chính
    main()
    
    # Chạy demo với Iris (tùy chọn)
    run_iris_demo = input("\nBạn có muốn chạy demo với dữ liệu Iris không? (y/n): ")
    if run_iris_demo.lower() == 'y':
        demo_with_iris()
