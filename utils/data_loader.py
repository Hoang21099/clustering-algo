"""
Module để tải và xử lý dữ liệu cho thuật toán phân cụm
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import make_blobs
import os

class DataLoader:
    """
    Lớp để tải và xử lý dữ liệu cho phân cụm
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_sample_data(self, n_samples=300, n_centers=4, n_features=2, random_state=42):
        """
        Tạo dữ liệu mẫu cho phân cụm
        
        Args:
            n_samples: Số lượng mẫu
            n_centers: Số lượng cụm thực tế
            n_features: Số lượng đặc trưng
            random_state: Seed cho random
            
        Returns:
            X: Ma trận đặc trưng
            y_true: Nhãn thực tế (để đánh giá)
        """
        X, y_true = make_blobs(
            n_samples=n_samples,
            centers=n_centers,
            n_features=n_features,
            random_state=random_state,
            cluster_std=1.5
        )
        return X, y_true
    
    def load_iris_data(self):
        """
        Tải dữ liệu Iris từ sklearn
        
        Returns:
            X: Ma trận đặc trưng
            y_true: Nhãn thực tế
            feature_names: Tên các đặc trưng
        """
        from sklearn.datasets import load_iris
        iris = load_iris()
        return iris.data, iris.target, iris.feature_names
    
    def load_csv_data(self, file_path, target_column=None):
        """
        Tải dữ liệu từ file CSV
        
        Args:
            file_path: Đường dẫn đến file CSV
            target_column: Tên cột target (nếu có)
            
        Returns:
            X: Ma trận đặc trưng
            y: Nhãn (nếu có target_column)
            df: DataFrame gốc
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File không tồn tại: {file_path}")
            
        df = pd.read_csv(file_path)
        
        # Xử lý dữ liệu thiếu
        df = self._handle_missing_values(df)
        
        # Mã hóa dữ liệu categorical
        df_encoded = self._encode_categorical_features(df)
        
        if target_column and target_column in df_encoded.columns:
            X = df_encoded.drop(columns=[target_column])
            y = df_encoded[target_column]
            return X.values, y.values, df
        else:
            return df_encoded.values, None, df
    
    def _handle_missing_values(self, df):
        """
        Xử lý dữ liệu thiếu
        """
        # Điền giá trị thiếu cho cột số bằng median
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
        
        # Điền giá trị thiếu cho cột categorical bằng mode
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
            
        return df
    
    def _encode_categorical_features(self, df):
        """
        Mã hóa các đặc trưng categorical
        """
        df_encoded = df.copy()
        categorical_columns = df.select_dtypes(include=['object']).columns
        
        for col in categorical_columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
            df_encoded[col] = self.label_encoders[col].fit_transform(df[col])
            
        return df_encoded
    
    def normalize_data(self, X, fit=True):
        """
        Chuẩn hóa dữ liệu
        
        Args:
            X: Ma trận đặc trưng
            fit: Có fit scaler hay không
            
        Returns:
            X_normalized: Dữ liệu đã chuẩn hóa
        """
        if fit:
            return self.scaler.fit_transform(X)
        else:
            return self.scaler.transform(X)
    
    def prepare_mall_customer_data(self):
        """
        Chuẩn bị dữ liệu Mall Customer Segmentation (phổ biến trên Kaggle)
        Tạo dữ liệu mẫu tương tự nếu không có file thực tế
        """
        # Tạo dữ liệu mẫu tương tự Mall Customer dataset
        np.random.seed(42)
        n_customers = 200
        
        # Tạo dữ liệu khách hàng
        customer_data = {
            'CustomerID': range(1, n_customers + 1),
            'Gender': np.random.choice(['Male', 'Female'], n_customers),
            'Age': np.random.randint(18, 70, n_customers),
            'Annual_Income': np.random.randint(15, 140, n_customers),
            'Spending_Score': np.random.randint(1, 100, n_customers)
        }
        
        df = pd.DataFrame(customer_data)
        
        # Mã hóa Gender
        df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
        
        # Chọn các đặc trưng cho phân cụm
        X = df[['Annual_Income', 'Spending_Score']].values
        
        return X, df
