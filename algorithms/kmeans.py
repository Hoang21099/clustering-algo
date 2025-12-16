"""
Triển khai thuật toán K-Means Clustering
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
import seaborn as sns

class KMeansClusterer:
    """
    Lớp triển khai thuật toán K-Means với các phương pháp đánh giá và trực quan hóa
    """
    
    def __init__(self, n_clusters=3, random_state=42, max_iter=300):
        """
        Khởi tạo K-Means clusterer
        
        Args:
            n_clusters: Số lượng cụm
            random_state: Seed cho random
            max_iter: Số lần lặp tối đa
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.max_iter = max_iter
        self.model = None
        self.labels_ = None
        self.cluster_centers_ = None
        self.inertia_ = None
        
    def fit(self, X):
        """
        Huấn luyện mô hình K-Means
        
        Args:
            X: Ma trận đặc trưng
            
        Returns:
            self: Đối tượng đã được huấn luyện
        """
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            max_iter=self.max_iter,
            n_init=10
        )
        
        self.model.fit(X)
        self.labels_ = self.model.labels_
        self.cluster_centers_ = self.model.cluster_centers_
        self.inertia_ = self.model.inertia_
        
        return self
    
    def predict(self, X):
        """
        Dự đoán nhãn cụm cho dữ liệu mới
        
        Args:
            X: Ma trận đặc trưng mới
            
        Returns:
            labels: Nhãn cụm được dự đoán
        """
        if self.model is None:
            raise ValueError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        
        return self.model.predict(X)
    
    def fit_predict(self, X):
        """
        Huấn luyện và dự đoán trong một bước
        
        Args:
            X: Ma trận đặc trưng
            
        Returns:
            labels: Nhãn cụm
        """
        return self.fit(X).labels_
    
    def find_optimal_k(self, X, k_range=range(2, 11), method='elbow'):
        """
        Tìm số cụm tối ưu bằng phương pháp Elbow hoặc Silhouette
        
        Args:
            X: Ma trận đặc trưng
            k_range: Phạm vi số cụm để thử
            method: 'elbow' hoặc 'silhouette'
            
        Returns:
            optimal_k: Số cụm tối ưu
            scores: Điểm số cho mỗi k
        """
        scores = []
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = kmeans.fit_predict(X)
            
            if method == 'elbow':
                scores.append(kmeans.inertia_)
            elif method == 'silhouette':
                if k > 1:  # Silhouette score cần ít nhất 2 cụm
                    score = silhouette_score(X, labels)
                    scores.append(score)
                else:
                    scores.append(0)
        
        if method == 'elbow':
            # Tìm điểm "khuỷu tay" bằng cách tính độ dốc
            optimal_k = self._find_elbow_point(list(k_range), scores)
        else:  # silhouette
            optimal_k = k_range[np.argmax(scores)]
            
        return optimal_k, scores
    
    def _find_elbow_point(self, k_values, inertias):
        """
        Tìm điểm elbow trong biểu đồ inertia
        """
        # Tính độ dốc giữa các điểm liên tiếp
        slopes = []
        for i in range(1, len(inertias)):
            slope = (inertias[i] - inertias[i-1]) / (k_values[i] - k_values[i-1])
            slopes.append(abs(slope))
        
        # Tìm điểm có sự thay đổi độ dốc lớn nhất
        if len(slopes) > 1:
            slope_changes = []
            for i in range(1, len(slopes)):
                change = abs(slopes[i] - slopes[i-1])
                slope_changes.append(change)
            
            if slope_changes:
                elbow_idx = np.argmax(slope_changes) + 2  # +2 vì bắt đầu từ k=2
                return k_values[elbow_idx]
        
        # Fallback: trả về k=3 nếu không tìm được elbow rõ ràng
        return 3
    
    def evaluate_clustering(self, X, y_true=None):
        """
        Đánh giá chất lượng phân cụm
        
        Args:
            X: Ma trận đặc trưng
            y_true: Nhãn thực tế (nếu có)
            
        Returns:
            metrics: Dictionary chứa các chỉ số đánh giá
        """
        if self.labels_ is None:
            raise ValueError("Mô hình chưa được huấn luyện.")
        
        metrics = {
            'inertia': self.inertia_,
            'silhouette_score': silhouette_score(X, self.labels_) if len(np.unique(self.labels_)) > 1 else 0
        }
        
        if y_true is not None:
            metrics['adjusted_rand_score'] = adjusted_rand_score(y_true, self.labels_)
            metrics['normalized_mutual_info'] = normalized_mutual_info_score(y_true, self.labels_)
        
        return metrics
    
    def plot_clusters(self, X, y_true=None, feature_names=None, figsize=(15, 5)):
        """
        Vẽ biểu đồ phân cụm
        
        Args:
            X: Ma trận đặc trưng
            y_true: Nhãn thực tế (nếu có)
            feature_names: Tên các đặc trưng
            figsize: Kích thước figure
        """
        if self.labels_ is None:
            raise ValueError("Mô hình chưa được huấn luyện.")
        
        # Chỉ vẽ 2D nếu có 2 đặc trưng, ngược lại vẽ 2 đặc trưng đầu tiên
        if X.shape[1] >= 2:
            X_plot = X[:, :2]
            centers_plot = self.cluster_centers_[:, :2] if self.cluster_centers_.shape[1] >= 2 else self.cluster_centers_
        else:
            raise ValueError("Cần ít nhất 2 đặc trưng để vẽ biểu đồ 2D")
        
        n_plots = 2 if y_true is not None else 1
        fig, axes = plt.subplots(1, n_plots, figsize=figsize)
        
        if n_plots == 1:
            axes = [axes]
        
        # Vẽ kết quả K-Means
        scatter = axes[0].scatter(X_plot[:, 0], X_plot[:, 1], c=self.labels_, cmap='viridis', alpha=0.7)
        axes[0].scatter(centers_plot[:, 0], centers_plot[:, 1], 
                       c='red', marker='x', s=200, linewidths=3, label='Centroids')
        axes[0].set_title(f'K-Means Clustering (k={self.n_clusters})')
        axes[0].set_xlabel(feature_names[0] if feature_names else 'Feature 1')
        axes[0].set_ylabel(feature_names[1] if feature_names else 'Feature 2')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Vẽ nhãn thực tế nếu có
        if y_true is not None:
            axes[1].scatter(X_plot[:, 0], X_plot[:, 1], c=y_true, cmap='Set1', alpha=0.7)
            axes[1].set_title('Nhãn Thực Tế')
            axes[1].set_xlabel(feature_names[0] if feature_names else 'Feature 1')
            axes[1].set_ylabel(feature_names[1] if feature_names else 'Feature 2')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_elbow_curve(self, X, k_range=range(2, 11)):
        """
        Vẽ biểu đồ Elbow để tìm k tối ưu
        
        Args:
            X: Ma trận đặc trưng
            k_range: Phạm vi k để thử
        """
        optimal_k, inertias = self.find_optimal_k(X, k_range, method='elbow')
        
        plt.figure(figsize=(10, 6))
        plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
        plt.axvline(x=optimal_k, color='red', linestyle='--', 
                   label=f'K tối ưu = {optimal_k}')
        plt.xlabel('Số Cụm (k)')
        plt.ylabel('Inertia (WCSS)')
        plt.title('Phương Pháp Elbow để Tìm K Tối Ưu')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Thêm annotation cho điểm tối ưu
        plt.annotate(f'K = {optimal_k}', 
                    xy=(optimal_k, inertias[list(k_range).index(optimal_k)]),
                    xytext=(optimal_k + 0.5, inertias[list(k_range).index(optimal_k)]),
                    arrowprops=dict(arrowstyle='->', color='red'))
        
        plt.tight_layout()
        return plt.gcf()
    
    def plot_silhouette_analysis(self, X, k_range=range(2, 11)):
        """
        Vẽ biểu đồ phân tích Silhouette
        
        Args:
            X: Ma trận đặc trưng
            k_range: Phạm vi k để thử
        """
        optimal_k, silhouette_scores = self.find_optimal_k(X, k_range, method='silhouette')
        
        plt.figure(figsize=(10, 6))
        plt.plot(k_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
        plt.axvline(x=optimal_k, color='red', linestyle='--', 
                   label=f'K tối ưu = {optimal_k}')
        plt.xlabel('Số Cụm (k)')
        plt.ylabel('Silhouette Score')
        plt.title('Phân Tích Silhouette để Tìm K Tối Ưu')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Thêm annotation cho điểm tối ưu
        plt.annotate(f'K = {optimal_k}', 
                    xy=(optimal_k, silhouette_scores[list(k_range).index(optimal_k)]),
                    xytext=(optimal_k + 0.5, silhouette_scores[list(k_range).index(optimal_k)]),
                    arrowprops=dict(arrowstyle='->', color='red'))
        
        plt.tight_layout()
        return plt.gcf()
