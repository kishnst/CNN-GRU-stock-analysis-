import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pickle
import config


class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_columns = None
        
    def calculate_technical_indicators(self, df):
        df = df.copy()
        
        # rsi
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # macd
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        
        # bollinger bands
        df['ma20'] = df['close'].rolling(window=20).mean()
        df['bb_std'] = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['ma20'] + (df['bb_std'] * 2)
        df['bb_lower'] = df['ma20'] - (df['bb_std'] * 2)
        
        # moving averages
        df['ma7'] = df['close'].rolling(window=7).mean()
        df['ma25'] = df['close'].rolling(window=25).mean()
        df['ma99'] = df['close'].rolling(window=99).mean()
        
        # volume indicators
        df['volume_ma7'] = df['volume'].rolling(window=7).mean()
        
        # momentum
        df['momentum'] = df['close'].diff(periods=4)
        
        # rate of change
        df['roc'] = ((df['close'] - df['close'].shift(12)) / df['close'].shift(12)) * 100
        
        return df
        
    def prepare_features(self, df):
        df = df.copy()
        
        if 'rsi' not in df.columns:
            df = self.calculate_technical_indicators(df)
        
        feature_cols = [
            'open', 'high', 'low', 'close', 'volume',
            'rsi', 'macd', 'macd_signal', 'bb_upper', 'bb_lower',
            'ma7', 'ma25', 'ma99', 'volume_ma7', 'momentum', 'roc'
        ]
        
        df = df[feature_cols].dropna()
        self.feature_columns = feature_cols
        
        return df
        
    def normalize_data(self, df, fit=True):
        if fit:
            scaled_data = self.scaler.fit_transform(df)
        else:
            scaled_data = self.scaler.transform(df)
            
        return scaled_data
        
    def create_sequences(self, data, sequence_length=config.SEQUENCE_LENGTH, target_column_idx=3):
        X, y = [], []
        
        for i in range(sequence_length, len(data)):
            X.append(data[i-sequence_length:i])
            y.append(data[i, target_column_idx])
            
        return np.array(X), np.array(y)
        
    def prepare_sequences(self, df, fit_scaler=True):
        df_features = self.prepare_features(df)
        normalized_data = self.normalize_data(df_features, fit=fit_scaler)
        X, y = self.create_sequences(normalized_data)
        return X, y
        
    def inverse_transform_price(self, scaled_price):
        dummy = np.zeros((1, len(self.feature_columns)))
        dummy[0, 3] = scaled_price
        actual = self.scaler.inverse_transform(dummy)
        return actual[0, 3]
        
    def save_scaler(self, path=config.SCALER_PATH):
        with open(path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
    def load_scaler(self, path=config.SCALER_PATH):
        with open(path, 'rb') as f:
            self.scaler = pickle.load(f)
        
    def split_train_test(self, X, y, train_size=config.TRAIN_TEST_SPLIT):
        split_idx = int(len(X) * train_size)
        return X[:split_idx], X[split_idx:], y[:split_idx], y[split_idx:]