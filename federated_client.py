import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
import os
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings("ignore")

from pytorch_model import StudentPerformanceNet

class FederatedClient(fl.client.NumPyClient):
    """Federated Learning Client for Student Performance Prediction"""
    
    def __init__(self, client_id: int, data_path: str, task_type: str = 'regression'):
        self.client_id = client_id
        self.task_type = task_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load and preprocess data
        self.data = pd.read_csv(data_path)
        self.X, self.y = self.preprocess_data(self.data)
        
        # Initialize model
        input_dim = self.X.shape[1]
        self.model = StudentPerformanceNet(input_dim, task_type).to(self.device)
        
        # Training setup
        if task_type == 'regression':
            self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.BCELoss()
            
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        print(f"Client {client_id} initialized with {len(self.data)} samples")
        
    def preprocess_data(self, data):
        """Preprocess data for training"""
        processed_data = data.copy()
        
        # Label encoding for categorical variables
        label_encoder = LabelEncoder()
        processed_data['parental_education_encoded'] = label_encoder.fit_transform(
            processed_data['parental_education']
        )
        
        # Feature selection
        feature_columns = [
            'age', 'study_hours', 'previous_grade', 'attendance_rate', 
            'assignments_submitted', 'parental_education_encoded'
        ]
        
        X = processed_data[feature_columns].values
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        if self.task_type == 'regression':
            y = processed_data['final_grade'].values
        else:
            y = processed_data['pass_fail_status'].values
            
        return X_scaled, y
    
    def get_parameters(self, config):
        """Get model parameters"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters):
        """Set model parameters"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
    
    def fit(self, parameters, config):
        """Train the model with federated parameters"""
        # Set parameters received from server
        self.set_parameters(parameters)
        
        # Training configuration
        epochs = config.get("local_epochs", 5)
        batch_size = config.get("batch_size", 32)
        
        # Create data loader
        X_tensor = torch.FloatTensor(self.X).to(self.device)
        y_tensor = torch.FloatTensor(self.y).to(self.device)
        
        if self.task_type == 'classification':
            y_tensor = y_tensor.unsqueeze(1)
        else:
            y_tensor = y_tensor.unsqueeze(1)
            
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
                num_batches += 1
            
            total_loss += epoch_loss / len(dataloader)
        
        avg_loss = total_loss / epochs
        
        print(f"Client {self.client_id} - Training complete. Avg loss: {avg_loss:.4f}")
        
        # Return updated parameters and training metrics
        return self.get_parameters(config={}), len(dataset), {"loss": avg_loss}
    
    def evaluate(self, parameters, config):
        """Evaluate the model"""
        # Set parameters received from server
        self.set_parameters(parameters)
        
        # Create data loader for evaluation
        X_tensor = torch.FloatTensor(self.X).to(self.device)
        y_tensor = torch.FloatTensor(self.y).to(self.device)
        
        if self.task_type == 'classification':
            y_tensor = y_tensor.unsqueeze(1)
        else:
            y_tensor = y_tensor.unsqueeze(1)
            
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
        
        # Evaluation
        self.model.eval()
        total_loss = 0.0
        predictions = []
        
        with torch.no_grad():
            for batch_X, batch_y in dataloader:
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                total_loss += loss.item()
                predictions.extend(outputs.cpu().numpy().flatten())
        
        avg_loss = total_loss / len(dataloader)
        predictions = np.array(predictions)
        
        # Calculate metrics
        if self.task_type == 'regression':
            mae = mean_absolute_error(self.y, predictions)
            r2 = r2_score(self.y, predictions)
            metrics = {"mae": mae, "r2": r2}
            print(f"Client {self.client_id} - Evaluation: Loss: {avg_loss:.4f}, MAE: {mae:.3f}, R²: {r2:.3f}")
        else:
            predictions_binary = (predictions > 0.5).astype(int)
            accuracy = accuracy_score(self.y, predictions_binary)
            f1 = f1_score(self.y, predictions_binary)
            metrics = {"accuracy": accuracy, "f1": f1}
            print(f"Client {self.client_id} - Evaluation: Loss: {avg_loss:.4f}, Accuracy: {accuracy:.3f}, F1: {f1:.3f}")
        
        return avg_loss, len(dataset), metrics

def create_client(client_id: int, task_type: str = 'regression'):
    """Factory function to create federated clients"""
    data_path = f"data/institution_{client_id}.csv"
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    return FederatedClient(client_id, data_path, task_type)

def run_client(client_id: int, task_type: str = 'regression', server_address: str = "localhost:8080"):
    """Run a federated learning client"""
    print(f"Starting client {client_id} for {task_type} task...")
    
    try:
        # Create client
        client = create_client(client_id, task_type)
        
        # Start client
        fl.client.start_numpy_client(
            server_address=server_address,
            client=client
        )
        
    except Exception as e:
        print(f"Error running client {client_id}: {e}")
        raise

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python federated_client.py <client_id> [task_type] [server_address]")
        print("Example: python federated_client.py 0 regression localhost:8080")
        sys.exit(1)
    
    client_id = int(sys.argv[1])
    task_type = sys.argv[2] if len(sys.argv) > 2 else 'regression'
    server_address = sys.argv[3] if len(sys.argv) > 3 else "localhost:8080"
    
    run_client(client_id, task_type, server_address)