import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import config

torch.manual_seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

# I used mac so cuda was not available
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


class CNNGRUModel(nn.Module):
    def __init__(self, input_size, sequence_length):
        super(CNNGRUModel, self).__init__()
        
        self.input_size = input_size
        self.sequence_length = sequence_length
        
        # cnn layers
        self.conv1 = nn.Conv1d(input_size, config.CNN_FILTERS[0], kernel_size=config.CNN_KERNEL_SIZES[0], padding='same')
        self.bn1 = nn.BatchNorm1d(config.CNN_FILTERS[0])
        self.pool1 = nn.MaxPool1d(config.POOL_SIZE)
        self.dropout1 = nn.Dropout(0.2)
        
        self.conv2 = nn.Conv1d(config.CNN_FILTERS[0], config.CNN_FILTERS[1], kernel_size=config.CNN_KERNEL_SIZES[1], padding='same')
        self.bn2 = nn.BatchNorm1d(config.CNN_FILTERS[1])
        self.pool2 = nn.MaxPool1d(config.POOL_SIZE)
        self.dropout2 = nn.Dropout(0.2)
        
        self.conv3 = nn.Conv1d(config.CNN_FILTERS[1], config.CNN_FILTERS[2], kernel_size=config.CNN_KERNEL_SIZES[2], padding='same')
        self.bn3 = nn.BatchNorm1d(config.CNN_FILTERS[2])
        self.pool3 = nn.MaxPool1d(config.POOL_SIZE)
        self.dropout3 = nn.Dropout(0.2)
        
        # gru layers
        self.gru1 = nn.GRU(
            input_size=config.CNN_FILTERS[2],
            hidden_size=config.GRU_UNITS[0],
            num_layers=1,
            batch_first=True,
            dropout=0
        )
        self.gru_dropout1 = nn.Dropout(config.GRU_DROPOUT)
        
        self.gru2 = nn.GRU(
            input_size=config.GRU_UNITS[0],
            hidden_size=config.GRU_UNITS[1],
            num_layers=1,
            batch_first=True,
            dropout=0
        )
        self.gru_dropout2 = nn.Dropout(config.GRU_DROPOUT)
        
        # dense layers
        self.fc1 = nn.Linear(config.GRU_UNITS[1], config.DENSE_UNITS[0])
        self.fc_dropout1 = nn.Dropout(config.DENSE_DROPOUT)
        
        self.fc2 = nn.Linear(config.DENSE_UNITS[0], config.DENSE_UNITS[1])
        self.fc_dropout2 = nn.Dropout(config.DENSE_DROPOUT)
        
        self.output = nn.Linear(config.DENSE_UNITS[1], 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.transpose(1, 2)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        x = x.transpose(1, 2)
        
        x, _ = self.gru1(x)
        x = self.gru_dropout1(x)
        
        x, _ = self.gru2(x)
        x = self.gru_dropout2(x)
        
        x = x[:, -1, :]
        
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc_dropout1(x)
        
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc_dropout2(x)
        
        x = self.output(x)
        
        return x


class CryptoPredictor:
    def __init__(self):
        self.model = None
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.device = device
        self.history = {'loss': [], 'val_loss': [], 'mae': [], 'val_mae': []}
        
    def build_model(self, input_shape):
        sequence_length, num_features = input_shape
        self.model = CNNGRUModel(num_features, sequence_length).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.INITIAL_LEARNING_RATE)
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=config.EPOCHS, batch_size=config.BATCH_SIZE):
        if self.model is None:
            raise ValueError("model not built")
        
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1).to(self.device)
        
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            train_mae = 0
            
            for batch_X, batch_y in train_loader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                train_mae += torch.mean(torch.abs(outputs - batch_y)).item()
            
            train_loss /= len(train_loader)
            train_mae /= len(train_loader)
            
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor)
                val_loss = self.criterion(val_outputs, y_val_tensor).item()
                val_mae = torch.mean(torch.abs(val_outputs - y_val_tensor)).item()
            
            self.history['loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['mae'].append(train_mae)
            self.history['val_mae'].append(val_mae)
            
            if (epoch + 1) % 5 == 0:
                print(f"epoch {epoch+1}/{epochs} - loss: {train_loss:.6f}, mae: {train_mae:.6f}, val_loss: {val_loss:.6f}, val_mae: {val_mae:.6f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_model()
            else:
                patience_counter += 1
                if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                    print(f"early stopping at epoch {epoch+1}")
                    break
        
        return self.history
    
    def predict(self, X):
        if self.model is None:
            raise ValueError("model not built or loaded")
        
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            predictions = self.model(X_tensor)
            return predictions.cpu().numpy().flatten()
    
    def evaluate(self, X_test, y_test):
        predictions = self.predict(X_test)
        
        mse = np.mean((predictions - y_test) ** 2)
        mae = np.mean(np.abs(predictions - y_test))
        mape = np.mean(np.abs((predictions - y_test) / y_test)) * 100
        
        return {'loss': mse, 'mae': mae, 'mape': mape}
    
    def save_model(self, path=config.MODEL_PATH):
        if self.model is None:
            raise ValueError("no model to save")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def load_model(self, path=config.MODEL_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"model file not found: {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        if self.model is None:
            raise ValueError("model architecture not initialized")
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.model.eval()
    
    def update_weights_online(self, X, y_true, learning_rate=config.ONLINE_LEARNING_RATE):
        if self.model is None:
            raise ValueError("model not built or loaded")
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = learning_rate
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y_true).unsqueeze(1).to(self.device)
        
        self.model.train()
        self.optimizer.zero_grad()
        outputs = self.model(X_tensor)
        loss = self.criterion(outputs, y_tensor)
        loss.backward()
        self.optimizer.step()