"""
Triển khai thuật toán DBSCAN Clustering
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
import seaborn as sns

class DBSCANClusterer:
    """
    Lớp triển khai thuật toán DBSCAN với các phương pháp đánh giá và trực quan hóa
    """
    
    def __init__(self, eps=0.5, min_samples=5):
        """
        Khởi tạo DBSCAN clusterer
        
        Args:
            eps: Bán kính epsilon - khoảng cách tối đa giữa hai điểm để được coi là neighbors
            min_samples: Số điểm tối thiểu trong một neighborhood để tạo thành core point
        """
        self.eps = eps
        self.min_samples = min_samples
        self.model = None
        self.labels_ = None
        self.core_sample_indices_ = None
        self.n_clusters_ = None
        self.n_noise_ = None
        
    def fit(self, X):
        """
        Huấn luyện mô hình DBSCAN
        
        Args:
            X: Ma trận đặc trưng
            
        Returns:
            self: Đối tượng đã được huấn luyện
        """
        self.model = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        self.model.fit(X)
        
        self.labels_ = self.model.labels_
        self.core_sample_indices_ = self.model.core_sample_indices_
        
        # Tính số cụm (không bao gồm noise)
        self.n_clusters_ = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        self.n_noise_ = list(self.labels_).count(-1)
        
        return self
    
    def fit_predict(self, X):
        """
        Huấn luyện và dự đoán trong một bước
        
        Args:
            X: Ma trận đặc trưng
            
        Returns:
            labels: Nhãn cụm (-1 cho noise)
        """
        return self.fit(X).labels_
    
    def find_optimal_eps(self, X, k=None):
        """
        Tìm giá trị eps tối ưu bằng k-distance graph
        
        Args:
            X: Ma trận đặc trưng
            k: Số neighbors (mặc định là min_samples - 1)
            
        Returns:
            optimal_eps: Giá trị eps được đề xuất
            distances: Mảng khoảng cách đã sắp xếp
        """
        if k is None:
            k = self.min_samples - 1
        
        # Tính k-distance cho mỗi điểm
        neighbors = NearestNeighbors(n_neighbors=k + 1)
        neighbors.fit(X)
        distances, indices = neighbors.kneighbors(X)
        
        # Lấy khoảng cách đến neighbor thứ k (bỏ qua chính nó)
        k_distances = distances[:, k]
        k_distances = np.sort(k_distances, axis=0)[::-1]
        
        # Tìm điểm "knee" trong k-distance graph
        optimal_eps = self._find_knee_point(k_distances)
        
        return optimal_eps, k_distances
    
    def _find_knee_point(self, distances):
        """
        Tìm điểm knee trong k-distance graph bằng phương pháp gradient
        """
        # Tính gradient
        gradients = np.gradient(distances)
        
        # Tìm điểm có gradient thay đổi mạnh nhất
        gradient_changes = np.gradient(gradients)
        
        # Tìm điểm có sự thay đổi gradient lớn nhất (knee point)
        knee_idx = np.argmax(np.abs(gradient_changes))
        
        return distances[knee_idx]
    
    def parameter_tuning(self, X, eps_range=None, min_samples_range=None):
        """
        Tìm tham số tối ưu cho DBSCAN
        
        Args:
            X: Ma trận đặc trưng
            eps_range: Phạm vi eps để thử
            min_samples_range: Phạm vi min_samples để thử
            
        Returns:
            best_params: Tham số tốt nhất
            results: Kết quả cho tất cả tổ hợp tham số
        """
        if eps_range is None:
            # Tự động tạo phạm vi eps dựa trên k-distance
            optimal_eps, _ = self.find_optimal_eps(X)
            eps_range = np.linspace(optimal_eps * 0.5, optimal_eps * 2, 10)
        
        if min_samples_range is None:
            min_samples_range = range(3, 11)
        
        best_score = -1
        best_params = None
        results = []
        
        for eps in eps_range:
            for min_samples in min_samples_range:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                labels = dbscan.fit_predict(X)
                
                # Bỏ qua nếu tất cả điểm đều là noise hoặc chỉ có 1 cụm
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                if n_clusters < 2:
                    continue
                
                # Tính silhouette score (chỉ cho các điểm không phải noise)
                non_noise_mask = labels != -1
                if np.sum(non_noise_mask) < 2:
                    continue
                
                try:
                    score = silhouette_score(X[non_noise_mask], labels[non_noise_mask])
                    
                    results.append({
                        'eps': eps,
                        'min_samples': min_samples,
                        'n_clusters': n_clusters,
                        'n_noise': list(labels).count(-1),
                        'silhouette_score': score
                    })
                    
                    if score > best_score:
                        best_score = score
                        best_params = {'eps': eps, 'min_samples': min_samples}
                        
                except ValueError:
                    # Silhouette score không thể tính được
                    continue
        
        return best_params, results
    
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
            'n_clusters': self.n_clusters_,
            'n_noise': self.n_noise_,
            'noise_ratio': self.n_noise_ / len(self.labels_)
        }
        
        # Tính silhouette score chỉ cho các điểm không phải noise
        non_noise_mask = self.labels_ != -1
        if np.sum(non_noise_mask) > 1 and self.n_clusters_ > 1:
            metrics['silhouette_score'] = silhouette_score(
                X[non_noise_mask], 
                self.labels_[non_noise_mask]
            )
        else:
            metrics['silhouette_score'] = 0
        
        if y_true is not None:
            metrics['adjusted_rand_score'] = adjusted_rand_score(y_true, self.labels_)
            metrics['normalized_mutual_info'] = normalized_mutual_info_score(y_true, self.labels_)
        
        return metrics
    
    def plot_clusters(self, X, y_true=None, feature_names=None, figsize=(15, 5)):
        """
        Vẽ biểu đồ phân cụm DBSCAN
        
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
        else:
            raise ValueError("Cần ít nhất 2 đặc trưng để vẽ biểu đồ 2D")
        
        n_plots = 2 if y_true is not None else 1
        fig, axes = plt.subplots(1, n_plots, figsize=figsize)
        
        if n_plots == 1:
            axes = [axes]
        
        # Tạo colormap cho DBSCAN (bao gồm màu đen cho noise)
        unique_labels = set(self.labels_)
        colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
        
        # Vẽ kết quả DBSCAN
        for k, col in zip(unique_labels, colors):
            if k == -1:
                # Noise points - màu đen
                col = 'black'
                marker = 'x'
                alpha = 0.5
                label = 'Noise'
            else:
                marker = 'o'
                alpha = 0.8
                label = f'Cụm {k}'
            
            class_member_mask = (self.labels_ == k)
            xy = X_plot[class_member_mask]
            axes[0].scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker, 
                          alpha=alpha, s=50, label=label)
        
        # Đánh dấu core samples
        if len(self.core_sample_indices_) > 0:
            axes[0].scatter(X_plot[self.core_sample_indices_, 0], 
                          X_plot[self.core_sample_indices_, 1],
                          s=100, facecolors='none', edgecolors='red', 
                          linewidth=2, label='Core Points')
        
        axes[0].set_title(f'DBSCAN (eps={self.eps}, min_samples={self.min_samples})\n'
                         f'Cụm: {self.n_clusters_}, Noise: {self.n_noise_}')
        axes[0].set_xlabel(feature_names[0] if feature_names else 'Feature 1')
        axes[0].set_ylabel(feature_names[1] if feature_names else 'Feature 2')
        axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0].grid(True, alpha=0.3)
        
        # Vẽ nhãn thực tế nếu có
        if y_true is not None:
            scatter = axes[1].scatter(X_plot[:, 0], X_plot[:, 1], c=y_true, cmap='Set1', alpha=0.7)
            axes[1].set_title('Nhãn Thực Tế')
            axes[1].set_xlabel(feature_names[0] if feature_names else 'Feature 1')
            axes[1].set_ylabel(feature_names[1] if feature_names else 'Feature 2')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_k_distance_graph(self, X, k=None):
        """
        Vẽ k-distance graph để tìm eps tối ưu
        
        Args:
            X: Ma trận đặc trưng
            k: Số neighbors (mặc định là min_samples - 1)
        """
        optimal_eps, k_distances = self.find_optimal_eps(X, k)
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(k_distances)), k_distances, 'b-', linewidth=2)
        plt.axhline(y=optimal_eps, color='red', linestyle='--', 
                   label=f'Eps đề xuất = {optimal_eps:.3f}')
        
        plt.xlabel('Điểm dữ liệu (sắp xếp theo k-distance)')
        plt.ylabel(f'{k if k else self.min_samples - 1}-distance')
        plt.title('K-Distance Graph để Tìm Eps Tối Ưu')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Đánh dấu điểm knee
        knee_idx = np.where(k_distances >= optimal_eps)[0]
        if len(knee_idx) > 0:
            knee_idx = knee_idx[0]
            plt.scatter(knee_idx, optimal_eps, color='red', s=100, zorder=5)
            plt.annotate(f'Knee Point\nEps = {optimal_eps:.3f}', 
                        xy=(knee_idx, optimal_eps),
                        xytext=(knee_idx + len(k_distances) * 0.1, optimal_eps),
                        arrowprops=dict(arrowstyle='->', color='red'))
        
        plt.tight_layout()
        return plt.gcf()
    
    def plot_parameter_analysis(self, X, eps_range=None, min_samples_range=None):
        """
        Vẽ biểu đồ phân tích tham số
        
        Args:
            X: Ma trận đặc trưng
            eps_range: Phạm vi eps để thử
            min_samples_range: Phạm vi min_samples để thử
        """
        best_params, results = self.parameter_tuning(X, eps_range, min_samples_range)
        
        if not results:
            print("Không tìm được tham số hợp lệ.")
            return
        
        # Chuyển đổi kết quả thành DataFrame để dễ xử lý
        import pandas as pd
        df_results = pd.DataFrame(results)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Heatmap của silhouette score
        pivot_silhouette = df_results.pivot_table(
            values='silhouette_score', 
            index='min_samples', 
            columns='eps', 
            aggfunc='mean'
        )
        
        sns.heatmap(pivot_silhouette, annot=True, fmt='.3f', cmap='viridis', 
                   ax=axes[0, 0], cbar_kws={'label': 'Silhouette Score'})
        axes[0, 0].set_title('Silhouette Score theo Eps và Min_samples')
        
        # 2. Heatmap của số cụm
        pivot_clusters = df_results.pivot_table(
            values='n_clusters', 
            index='min_samples', 
            columns='eps', 
            aggfunc='mean'
        )
        
        sns.heatmap(pivot_clusters, annot=True, fmt='.0f', cmap='plasma', 
                   ax=axes[0, 1], cbar_kws={'label': 'Số Cụm'})
        axes[0, 1].set_title('Số Cụm theo Eps và Min_samples')
        
        # 3. Scatter plot: Silhouette score vs Số cụm
        scatter = axes[1, 0].scatter(df_results['n_clusters'], df_results['silhouette_score'], 
                                   c=df_results['eps'], cmap='coolwarm', alpha=0.7)
        axes[1, 0].set_xlabel('Số Cụm')
        axes[1, 0].set_ylabel('Silhouette Score')
        axes[1, 0].set_title('Silhouette Score vs Số Cụm')
        plt.colorbar(scatter, ax=axes[1, 0], label='Eps')
        
        # 4. Noise ratio
        pivot_noise = df_results.pivot_table(
            values='n_noise', 
            index='min_samples', 
            columns='eps', 
            aggfunc='mean'
        )
        
        sns.heatmap(pivot_noise, annot=True, fmt='.0f', cmap='Reds', 
                   ax=axes[1, 1], cbar_kws={'label': 'Số Điểm Noise'})
        axes[1, 1].set_title('Số Điểm Noise theo Eps và Min_samples')
        
        # Đánh dấu tham số tốt nhất
        if best_params:
            for ax in axes.flat:
                if hasattr(ax, 'collections') and ax.collections:  # Heatmap
                    # Tìm vị trí của tham số tốt nhất trong heatmap
                    try:
                        eps_idx = list(pivot_silhouette.columns).index(best_params['eps'])
                        min_samples_idx = list(pivot_silhouette.index).index(best_params['min_samples'])
                        ax.add_patch(plt.Rectangle((eps_idx, min_samples_idx), 1, 1, 
                                                 fill=False, edgecolor='red', lw=3))
                    except (ValueError, KeyError):
                        pass
        
        plt.suptitle(f'Phân Tích Tham số DBSCAN\nTham số tốt nhất: eps={best_params["eps"]:.3f}, min_samples={best_params["min_samples"]}' 
                    if best_params else 'Phân Tích Tham số DBSCAN', fontsize=16)
        plt.tight_layout()
        return fig
