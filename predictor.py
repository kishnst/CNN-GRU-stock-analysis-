import numpy as np
import time
import schedule
from datetime import datetime, timedelta
import config
from data_fetcher import BinanceDataFetcher
from data_preprocessor import DataPreprocessor
from model import CryptoPredictor


class PricePredictor:
    def __init__(self):
        self.data_fetcher = BinanceDataFetcher()
        self.preprocessor = DataPreprocessor()
        self.model = CryptoPredictor()
        
        self._load_model()
        
        self.last_prediction = None
        self.last_input_sequence = None
        self.last_prediction_time = None
        
    def _load_model(self):
        input_shape = (config.SEQUENCE_LENGTH, 16)
        self.model.build_model(input_shape=input_shape)
        self.model.load_model()
        self.preprocessor.load_scaler()
    
    def get_latest_data_sequence(self):
        days_needed = max(7, int(config.SEQUENCE_LENGTH * 15 / (60 * 24)) + 1)
        df = self.data_fetcher.fetch_historical_data(days=days_needed)
        df_features = self.preprocessor.prepare_features(df)
        normalized_data = self.preprocessor.normalize_data(df_features, fit=False)
        
        if len(normalized_data) < config.SEQUENCE_LENGTH:
            raise ValueError(f"not enough data: need {config.SEQUENCE_LENGTH}, got {len(normalized_data)}")
        
        input_sequence = normalized_data[-config.SEQUENCE_LENGTH:]
        input_sequence = input_sequence.reshape(1, config.SEQUENCE_LENGTH, -1)
        
        return input_sequence, df
    
    def predict_next_price(self):
        input_sequence, df = self.get_latest_data_sequence()
        prediction_normalized = self.model.predict(input_sequence)[0]
        predicted_price = self.preprocessor.inverse_transform_price(prediction_normalized)
        
        current_price_data = self.data_fetcher.fetch_latest_price()
        current_price = current_price_data['price']
        
        self.last_prediction = prediction_normalized
        self.last_input_sequence = input_sequence
        self.last_prediction_time = datetime.now()
        
        return {
            'timestamp': self.last_prediction_time,
            'current_price': current_price,
            'predicted_price': predicted_price,
            'prediction_normalized': prediction_normalized,
            'price_change': predicted_price - current_price,
            'price_change_percent': ((predicted_price - current_price) / current_price) * 100
        }
    
    def update_model_with_actual(self):
        if self.last_prediction is None:
            return
        
        time_since_prediction = datetime.now() - self.last_prediction_time
        if time_since_prediction < timedelta(minutes=config.PREDICTION_INTERVAL_MINUTES):
            return
        
        actual_price_data = self.data_fetcher.fetch_latest_price()
        actual_price = actual_price_data['price']
        
        _, df = self.get_latest_data_sequence()
        df_features = self.preprocessor.prepare_features(df)
        normalized_data = self.preprocessor.normalize_data(df_features, fit=False)
        actual_normalized = normalized_data[-1, 3]
        
        predicted_price = self.preprocessor.inverse_transform_price(self.last_prediction)
        
        self.model.update_weights_online(self.last_input_sequence, np.array([actual_normalized]))
        
        print(f"model updated - actual: ${actual_price:,.2f}, predicted: ${predicted_price:,.2f}, error: ${abs(actual_price - predicted_price):.2f}")
        
        self.last_prediction = None
        self.last_input_sequence = None
    
    def prediction_cycle(self):
        if self.last_prediction is not None:
            self.update_model_with_actual()
        
        prediction = self.predict_next_price()
        
        print(f"\nprediction at {prediction['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"current price: ${prediction['current_price']:,.2f}")
        print(f"predicted price: ${prediction['predicted_price']:,.2f}")
        print(f"expected change: ${prediction['price_change']:+,.2f} ({prediction['price_change_percent']:+.2f}%)")
        print(f"next update in {config.PREDICTION_INTERVAL_MINUTES} minutes\n")
    
    def run_continuous(self):
        self.prediction_cycle()
        schedule.every(config.PREDICTION_INTERVAL_MINUTES).minutes.do(self.prediction_cycle)
        
        print(f"predictor running - making predictions every {config.PREDICTION_INTERVAL_MINUTES} minutes")
        print("press ctrl+c to stop\n")
        
        try:
            while True:
                schedule.run_pending()
                time.sleep(1)
        except KeyboardInterrupt:
            print("\npredictor stopped")


if __name__ == "__main__":
    import sys
    
    predictor = PricePredictor()
    
    if len(sys.argv) > 1 and sys.argv[1] == '--once':
        result = predictor.predict_next_price()
        print(f"current: ${result['current_price']:,.2f}")
        print(f"predicted: ${result['predicted_price']:,.2f}")
        print(f"change: {result['price_change_percent']:+.2f}%")
    else:
        predictor.run_continuous()