import numpy as np
from datetime import datetime
import json
import config
from data_fetcher import BinanceDataFetcher
from data_preprocessor import DataPreprocessor
from model import CryptoPredictor


class Trainer:
    def __init__(self):
        self.data_fetcher = BinanceDataFetcher()
        self.preprocessor = DataPreprocessor()
        self.model = CryptoPredictor()
        
    def prepare_training_data(self, days=config.HISTORICAL_DAYS):
        df = self.data_fetcher.fetch_historical_data(days=days)
        X, y = self.preprocessor.prepare_sequences(df, fit_scaler=True)
        X_train, X_val, y_train, y_val = self.preprocessor.split_train_test(X, y)
        self.preprocessor.save_scaler()
        return X_train, X_val, y_train, y_val
    
    def train_initial_model(self, days=config.HISTORICAL_DAYS, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE):
        print(f"preparing training data ({days} days)...")
        X_train, X_val, y_train, y_val = self.prepare_training_data(days=days)
        
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model.build_model(input_shape=input_shape)
        
        print(f"training for {epochs} epochs...")
        history = self.model.train(X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
        
        metrics = self.model.evaluate(X_val, y_val)
        
        print(f"training completed - loss: {metrics['loss']:.6f}, mae: {metrics['mae']:.6f}, mape: {metrics['mape']:.2f}%")
        
        self.model.save_model()
        
        return {
            'loss': [float(x) for x in history['loss']],
            'val_loss': [float(x) for x in history['val_loss']],
            'mae': [float(x) for x in history['mae']],
            'val_mae': [float(x) for x in history['val_mae']],
            'final_metrics': metrics,
            'training_date': datetime.now().isoformat(),
            'epochs_trained': len(history['loss']),
            'training_samples': len(X_train),
            'validation_samples': len(X_val)
        }
    
    def load_trained_model(self):
        input_shape = (config.SEQUENCE_LENGTH, 16)
        self.model.build_model(input_shape=input_shape)
        self.model.load_model()
        self.preprocessor.load_scaler()
    
    def online_learning_update(self, X, y_actual):
        y_actual_array = np.array([y_actual])
        self.model.update_weights_online(X, y_actual_array)
        self.model.save_model()


if __name__ == "__main__":
    import sys
    
    trainer = Trainer()
    
    if len(sys.argv) > 1 and sys.argv[1] == '--train':
        print("starting initial model training...")
        history = trainer.train_initial_model(days=30, epochs=50)
        print("training completed!")
    else:
        print("usage: python trainer.py --train")