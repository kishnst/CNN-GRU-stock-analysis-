# crypto price prediction system

simplified cnn-gru model for cryptocurrency price prediction with online learning.

## features
- cnn-gru hybrid architecture
- real-time predictions
- online learning updates
- pytorch implementation
- minimal dependencies

## installation
```bash
pip install -r requirements.txt
```

## usage

### train model
```bash
python main.py train --days 30 --epochs 100
```

### make single prediction
```bash
python main.py predict --once
```

### run continuous predictions
```bash
python main.py predict
```

## architecture
- 3 cnn blocks with batch normalization and pooling
- 2 gru layers
- 2 dense layers
- dropout for regularization

## files
- `config.py` - configuration parameters
- `data_fetcher.py` - binance api data fetching
- `data_preprocessor.py` - feature engineering and normalization
- `model.py` - cnn-gru model architecture
- `trainer.py` - model training logic
- `predictor.py` - real-time predictions
- `main.py` - command-line interface