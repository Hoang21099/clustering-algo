"""
Module để tạo các biểu đồ trực quan hóa cho thuật toán phân cụm
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class ClusteringVisualizer:
    """
    Lớp để tạo các biểu đồ trực quan hóa cho kết quả phân cụm
    """
    
    def __init__(self, figsize=(12, 8)):
        """
        Khởi tạo visualizer
        
        Args:
            figsize: Kích thước mặc định cho các biểu đồ
        """
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_comparison(self, X, kmeans_labels, dbscan_labels, y_true=None, 
                       feature_names=None, title="So Sánh Thuật Toán Phân Cụm"):
        """
        So sánh kết quả của K-Means và DBSCAN
        
        Args:
            X: Ma trận đặc trưng
            kmeans_labels: Nhãn từ K-Means
            dbscan_labels: Nhãn từ DBSCAN
            y_true: Nhãn thực tế (nếu có)
            feature_names: Tên các đặc trưng
            title: Tiêu đề biểu đồ
        """
        # Giảm chiều xuống 2D nếu cần
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X_plot = pca.fit_transform(X)
            if feature_names and len(feature_names) >= 2:
                feature_names = [f'PC1 ({pca.explained_variance_ratio_[0]:.2%})',
                               f'PC2 ({pca.explained_variance_ratio_[1]:.2%})']
            else:
                feature_names = ['PC1', 'PC2']
        else:
            X_plot = X[:, :2]
        
        n_plots = 3 if y_true is not None else 2
        fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 5))
        
        if n_plots == 2:
            axes = [axes[0], axes[1]]
        
        # K-Means
        scatter1 = axes[0].scatter(X_plot[:, 0], X_plot[:, 1], c=kmeans_labels, 
                                 cmap='viridis', alpha=0.7, s=50)
        axes[0].set_title('K-Means Clustering')
        axes[0].set_xlabel(feature_names[0] if feature_names else 'Feature 1')
        axes[0].set_ylabel(feature_names[1] if feature_names else 'Feature 2')
        axes[0].grid(True, alpha=0.3)
        
        # DBSCAN
        unique_labels = set(dbscan_labels)
        colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(unique_labels, colors):
            if k == -1:
                col = 'black'
                marker = 'x'
                alpha = 0.5
            else:
                marker = 'o'
                alpha = 0.8
            
            class_member_mask = (dbscan_labels == k)
            xy = X_plot[class_member_mask]
            axes[1].scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker, 
                          alpha=alpha, s=50)
        
        axes[1].set_title('DBSCAN Clustering')
        axes[1].set_xlabel(feature_names[0] if feature_names else 'Feature 1')
        axes[1].set_ylabel(feature_names[1] if feature_names else 'Feature 2')
        axes[1].grid(True, alpha=0.3)
        
        # Nhãn thực tế
        if y_true is not None:
            scatter3 = axes[2].scatter(X_plot[:, 0], X_plot[:, 1], c=y_true, 
                                     cmap='Set1', alpha=0.7, s=50)
            axes[2].set_title('Nhãn Thực Tế')
            axes[2].set_xlabel(feature_names[0] if feature_names else 'Feature 1')
            axes[2].set_ylabel(feature_names[1] if feature_names else 'Feature 2')
            axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16, y=1.02)
        plt.tight_layout()
        return fig
    
    def plot_metrics_comparison(self, kmeans_metrics, dbscan_metrics):
        """
        So sánh các chỉ số đánh giá giữa K-Means và DBSCAN
        
        Args:
            kmeans_metrics: Dictionary chứa metrics của K-Means
            dbscan_metrics: Dictionary chứa metrics của DBSCAN
        """
        # Chuẩn bị dữ liệu
        metrics_data = []
        
        # Metrics chung
        common_metrics = ['silhouette_score']
        for metric in common_metrics:
            if metric in kmeans_metrics and metric in dbscan_metrics:
                metrics_data.append({
                    'Metric': metric.replace('_', ' ').title(),
                    'K-Means': kmeans_metrics[metric],
                    'DBSCAN': dbscan_metrics[metric]
                })
        
        # Metrics có nhãn thực tế
        supervised_metrics = ['adjusted_rand_score', 'normalized_mutual_info']
        for metric in supervised_metrics:
            if metric in kmeans_metrics and metric in dbscan_metrics:
                metrics_data.append({
                    'Metric': metric.replace('_', ' ').title(),
                    'K-Means': kmeans_metrics[metric],
                    'DBSCAN': dbscan_metrics[metric]
                })
        
        if not metrics_data:
            print("Không có metrics chung để so sánh.")
            return
        
        df_metrics = pd.DataFrame(metrics_data)
        
        # Vẽ biểu đồ so sánh
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(df_metrics))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, df_metrics['K-Means'], width, 
                      label='K-Means', alpha=0.8, color='skyblue')
        bars2 = ax.bar(x + width/2, df_metrics['DBSCAN'], width, 
                      label='DBSCAN', alpha=0.8, color='lightcoral')
        
        ax.set_xlabel('Chỉ Số Đánh Giá')
        ax.set_ylabel('Giá Trị')
        ax.set_title('So Sánh Chỉ Số Đánh Giá Giữa K-Means và DBSCAN')
        ax.set_xticks(x)
        ax.set_xticklabels(df_metrics['Metric'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Thêm giá trị lên các cột
        def autolabel(bars):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom')
        
        autolabel(bars1)
        autolabel(bars2)
        
        plt.tight_layout()
        return fig
    
    def plot_3d_clusters(self, X, labels, algorithm_name="Clustering", 
                        feature_names=None):
        """
        Vẽ biểu đồ 3D cho kết quả phân cụm
        
        Args:
            X: Ma trận đặc trưng
            labels: Nhãn cụm
            algorithm_name: Tên thuật toán
            feature_names: Tên các đặc trưng
        """
        # Giảm chiều xuống 3D nếu cần
        if X.shape[1] > 3:
            pca = PCA(n_components=3)
            X_plot = pca.fit_transform(X)
            if feature_names and len(feature_names) >= 3:
                feature_names = [f'PC1 ({pca.explained_variance_ratio_[0]:.2%})',
                               f'PC2 ({pca.explained_variance_ratio_[1]:.2%})',
                               f'PC3 ({pca.explained_variance_ratio_[2]:.2%})']
            else:
                feature_names = ['PC1', 'PC2', 'PC3']
        elif X.shape[1] == 2:
            # Thêm chiều thứ 3 bằng 0
            X_plot = np.column_stack([X, np.zeros(X.shape[0])])
            if feature_names:
                feature_names = feature_names + ['Z']
            else:
                feature_names = ['X', 'Y', 'Z']
        else:
            X_plot = X[:, :3]
        
        fig = plt.figure(figsize=self.figsize)
        ax = fig.add_subplot(111, projection='3d')
        
        # Xử lý màu sắc cho DBSCAN (noise = đen)
        if -1 in labels:
            unique_labels = set(labels)
            colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
            
            for k, col in zip(unique_labels, colors):
                if k == -1:
                    col = 'black'
                    marker = 'x'
                    alpha = 0.5
                else:
                    marker = 'o'
                    alpha = 0.8
                
                class_member_mask = (labels == k)
                xyz = X_plot[class_member_mask]
                ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], 
                          c=[col], marker=marker, alpha=alpha, s=50)
        else:
            scatter = ax.scatter(X_plot[:, 0], X_plot[:, 1], X_plot[:, 2], 
                               c=labels, cmap='viridis', alpha=0.7, s=50)
            plt.colorbar(scatter)
        
        ax.set_xlabel(feature_names[0] if feature_names else 'Feature 1')
        ax.set_ylabel(feature_names[1] if feature_names else 'Feature 2')
        ax.set_zlabel(feature_names[2] if feature_names else 'Feature 3')
        ax.set_title(f'{algorithm_name} - Biểu Đồ 3D')
        
        return fig
    
    def plot_interactive_clusters(self, X, kmeans_labels, dbscan_labels, 
                                y_true=None, feature_names=None):
        """
        Tạo biểu đồ tương tác với Plotly
        
        Args:
            X: Ma trận đặc trưng
            kmeans_labels: Nhãn K-Means
            dbscan_labels: Nhãn DBSCAN
            y_true: Nhãn thực tế
            feature_names: Tên các đặc trưng
        """
        # Giảm chiều xuống 2D nếu cần
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X_plot = pca.fit_transform(X)
            if feature_names and len(feature_names) >= 2:
                x_label = f'PC1 ({pca.explained_variance_ratio_[0]:.2%})'
                y_label = f'PC2 ({pca.explained_variance_ratio_[1]:.2%})'
            else:
                x_label, y_label = 'PC1', 'PC2'
        else:
            X_plot = X[:, :2]
            x_label = feature_names[0] if feature_names else 'Feature 1'
            y_label = feature_names[1] if feature_names else 'Feature 2'
        
        # Tạo DataFrame
        df = pd.DataFrame({
            'x': X_plot[:, 0],
            'y': X_plot[:, 1],
            'K-Means': kmeans_labels,
            'DBSCAN': dbscan_labels
        })
        
        if y_true is not None:
            df['True Labels'] = y_true
        
        # Tạo subplots
        n_plots = 3 if y_true is not None else 2
        subplot_titles = ['K-Means', 'DBSCAN']
        if y_true is not None:
            subplot_titles.append('True Labels')
        
        fig = make_subplots(
            rows=1, cols=n_plots,
            subplot_titles=subplot_titles,
            specs=[[{"type": "scatter"}] * n_plots]
        )
        
        # K-Means
        fig.add_trace(
            go.Scatter(
                x=df['x'], y=df['y'],
                mode='markers',
                marker=dict(color=df['K-Means'], colorscale='Viridis', size=8),
                name='K-Means',
                showlegend=False
            ),
            row=1, col=1
        )
        
        # DBSCAN
        # Xử lý màu sắc cho noise points
        dbscan_colors = df['DBSCAN'].copy()
        dbscan_colors = dbscan_colors.replace(-1, max(dbscan_colors) + 1)  # Noise thành màu riêng
        
        fig.add_trace(
            go.Scatter(
                x=df['x'], y=df['y'],
                mode='markers',
                marker=dict(color=dbscan_colors, colorscale='Spectral', size=8),
                name='DBSCAN',
                showlegend=False
            ),
            row=1, col=2
        )
        
        # True labels nếu có
        if y_true is not None:
            fig.add_trace(
                go.Scatter(
                    x=df['x'], y=df['y'],
                    mode='markers',
                    marker=dict(color=df['True Labels'], colorscale='Set1', size=8),
                    name='True Labels',
                    showlegend=False
                ),
                row=1, col=3
            )
        
        # Cập nhật layout
        fig.update_layout(
            title_text="So Sánh Thuật Toán Phân Cụm (Tương Tác)",
            height=500,
            showlegend=False
        )
        
        # Cập nhật axes
        for i in range(1, n_plots + 1):
            fig.update_xaxes(title_text=x_label, row=1, col=i)
            fig.update_yaxes(title_text=y_label, row=1, col=i)
        
        return fig
    
    def plot_cluster_characteristics(self, X, labels, algorithm_name="Clustering"):
        """
        Vẽ biểu đồ đặc trưng của các cụm
        
        Args:
            X: Ma trận đặc trưng
            labels: Nhãn cụm
            algorithm_name: Tên thuật toán
        """
        # Loại bỏ noise points cho DBSCAN
        if -1 in labels:
            mask = labels != -1
            X_clean = X[mask]
            labels_clean = labels[mask]
        else:
            X_clean = X
            labels_clean = labels
        
        if len(X_clean) == 0:
            print("Không có điểm dữ liệu hợp lệ để phân tích.")
            return
        
        # Tạo DataFrame
        df = pd.DataFrame(X_clean)
        df['Cluster'] = labels_clean
        
        n_features = X_clean.shape[1]
        n_clusters = len(set(labels_clean))
        
        # Tính số hàng và cột cho subplots
        n_cols = min(3, n_features)
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        
        if n_rows == 1:
            axes = axes if n_cols > 1 else [axes]
        else:
            axes = axes.flatten()
        
        # Vẽ boxplot cho mỗi đặc trưng
        for i in range(n_features):
            ax = axes[i] if n_features > 1 else axes
            
            # Tạo dữ liệu cho boxplot
            data_for_box = []
            labels_for_box = []
            
            for cluster in sorted(set(labels_clean)):
                cluster_data = X_clean[labels_clean == cluster, i]
                data_for_box.append(cluster_data)
                labels_for_box.append(f'Cụm {cluster}')
            
            ax.boxplot(data_for_box, labels=labels_for_box)
            ax.set_title(f'Đặc trưng {i+1}')
            ax.set_ylabel('Giá trị')
            ax.grid(True, alpha=0.3)
        
        # Ẩn các subplot không sử dụng
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(f'Đặc Trưng Các Cụm - {algorithm_name}', fontsize=16)
        plt.tight_layout()
        return fig
    
    def save_all_plots(self, plots_dict, output_dir="plots"):
        """
        Lưu tất cả các biểu đồ
        
        Args:
            plots_dict: Dictionary chứa các figure
            output_dir: Thư mục lưu
        """
        import os
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        for name, fig in plots_dict.items():
            if fig is not None:
                filepath = os.path.join(output_dir, f"{name}.png")
                fig.savefig(filepath, dpi=300, bbox_inches='tight')
                print(f"Đã lưu: {filepath}")
        
        print(f"Tất cả biểu đồ đã được lưu trong thư mục: {output_dir}")
