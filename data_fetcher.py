import requests
import pandas as pd
from datetime import datetime, timedelta
import time
import config


class BinanceDataFetcher:
    def __init__(self, symbol=config.SYMBOL, interval=config.INTERVAL):
        self.symbol = symbol
        self.interval = interval
        self.base_url = config.BINANCE_API_BASE_URL
        self.session = requests.Session()
        
    def fetch_klines(self, limit=1000, start_time=None, end_time=None):
        endpoint = f"{self.base_url}/klines"
        params = {
            'symbol': self.symbol,
            'interval': self.interval,
            'limit': min(limit, config.API_LIMIT)
        }
        
        if start_time:
            params['startTime'] = start_time
        if end_time:
            params['endTime'] = end_time
            
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        df = pd.DataFrame(data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
        
        numeric_columns = ['open', 'high', 'low', 'close', 'volume', 
                         'quote_volume', 'taker_buy_base', 'taker_buy_quote']
        df[numeric_columns] = df[numeric_columns].astype(float)
        df['trades'] = df['trades'].astype(int)
        
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        df.set_index('timestamp', inplace=True)
        
        return df
            
    def fetch_historical_data(self, days=config.HISTORICAL_DAYS):
        end_time = int(datetime.now().timestamp() * 1000)
        start_time = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
        
        all_data = []
        current_start = start_time
        
        while current_start < end_time:
            df = self.fetch_klines(limit=config.API_LIMIT, start_time=current_start)
            
            if df.empty:
                break
                
            all_data.append(df)
            current_start = int(df.index[-1].timestamp() * 1000) + 1
            time.sleep(0.5)
                
        if not all_data:
            raise ValueError("No data fetched from Binance")
            
        combined_df = pd.concat(all_data)
        combined_df = combined_df[~combined_df.index.duplicated(keep='first')]
        combined_df.sort_index(inplace=True)
        
        return combined_df
        
    def fetch_latest_price(self):
        endpoint = f"{self.base_url}/ticker/price"
        params = {'symbol': self.symbol}
        
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        return {
            'symbol': data['symbol'],
            'price': float(data['price']),
            'timestamp': datetime.now()
        }