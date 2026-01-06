import os

# api configuration
BINANCE_API_BASE_URL = "https://api.binance.com/api/v3"
SYMBOL = "BTCUSDT"
INTERVAL = "15m"
API_LIMIT = 1000

# data configuration
HISTORICAL_DAYS = 30
SEQUENCE_LENGTH = 60
TRAIN_TEST_SPLIT = 0.8

# model configuration
CNN_FILTERS = [64, 128, 64]
CNN_KERNEL_SIZES = [3, 3, 3]
POOL_SIZE = 2
GRU_UNITS = [128, 64]
GRU_DROPOUT = 0.2
DENSE_UNITS = [32, 16]
DENSE_DROPOUT = 0.2

# training configuration
INITIAL_LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
ONLINE_LEARNING_RATE = 0.0001

# prediction configuration
PREDICTION_INTERVAL_MINUTES = 15

# file paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, 'crypto_model.pth')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

# system configuration
RANDOM_SEED = 42