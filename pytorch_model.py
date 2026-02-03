import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
import os

class StudentPerformanceNet(nn.Module):
    """Neural Network for Student Performance Prediction"""
    
    def __init__(self, input_dim, task_type='regression', hidden_dims=[128, 64, 32]):
        super(StudentPerformanceNet, self).__init__()
        self.task_type = task_type
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.3)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        if task_type == 'regression':
            layers.append(nn.Linear(prev_dim, 1))
        else:  # classification
            layers.extend([
                nn.Linear(prev_dim, 1),
                nn.Sigmoid()
            ])
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x)

class PyTorchTrainer:
    """Trainer class for PyTorch models"""
    
    def __init__(self, task_type='regression', device=None):
        self.task_type = task_type
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        
        print(f"Using device: {self.device}")
        
    def preprocess_data(self, data):
        """Preprocess data for PyTorch training"""
        processed_data = data.copy()
        
        # Encode categorical variables
        processed_data['parental_education_encoded'] = self.label_encoder.fit_transform(
            processed_data['parental_education']
        )
        
        # Select features
        feature_columns = [
            'age', 'study_hours', 'previous_grade', 'attendance_rate', 
            'assignments_submitted', 'parental_education_encoded'
        ]
        
        self.feature_columns = feature_columns
        
        X = processed_data[feature_columns].values
        
        if self.task_type == 'regression':
            y = processed_data['final_grade'].values
        else:  # classification
            y = processed_data['pass_fail_status'].values
            
        return X, y
    
    def create_data_loader(self, X, y, batch_size=32, shuffle=True):
        """Create PyTorch DataLoader"""
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.FloatTensor(y).to(self.device)
        
        if self.task_type == 'classification':
            y_tensor = y_tensor.unsqueeze(1)  # Add dimension for BCE loss
        else:
            y_tensor = y_tensor.unsqueeze(1)  # Add dimension for regression
        
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def train(self, data, epochs=100, batch_size=32, learning_rate=0.001):
        """Train the PyTorch model"""
        X, y = self.preprocess_data(data)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Create data loaders
        train_loader = self.create_data_loader(X_train, y_train, batch_size, shuffle=True)
        test_loader = self.create_data_loader(X_test, y_test, batch_size, shuffle=False)
        
        # Initialize model
        input_dim = X_train.shape[1]
        self.model = StudentPerformanceNet(input_dim, self.task_type).to(self.device)
        
        # Loss function and optimizer
        if self.task_type == 'regression':
            criterion = nn.MSELoss()
        else:
            criterion = nn.BCELoss()
            
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10)
        
        # Training loop
        print(f"Training {self.task_type} model for {epochs} epochs...")
        train_losses = []
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_loss)
            scheduler.step(avg_loss)
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
        
        # Evaluation
        results = self.evaluate(train_loader, test_loader, X_train, X_test, y_train, y_test)
        
        return results, train_losses
    
    def evaluate(self, train_loader, test_loader, X_train, X_test, y_train, y_test):
        """Evaluate the trained model"""
        self.model.eval()
        
        with torch.no_grad():
            # Training predictions
            train_preds = []
            for batch_X, _ in train_loader:
                outputs = self.model(batch_X)
                train_preds.extend(outputs.cpu().numpy().flatten())
            train_preds = np.array(train_preds)
            
            # Test predictions
            test_preds = []
            for batch_X, _ in test_loader:
                outputs = self.model(batch_X)
                test_preds.extend(outputs.cpu().numpy().flatten())
            test_preds = np.array(test_preds)
        
        print(f"\nEvaluation Results:")
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        
        if self.task_type == 'regression':
            train_mae = mean_absolute_error(y_train, train_preds)
            test_mae = mean_absolute_error(y_test, test_preds)
            train_r2 = r2_score(y_train, train_preds)
            test_r2 = r2_score(y_test, test_preds)
            
            print(f"Train MAE: {train_mae:.3f}")
            print(f"Test MAE: {test_mae:.3f}")
            print(f"Train R²: {train_r2:.3f}")
            print(f"Test R²: {test_r2:.3f}")
            
            results = {
                'task_type': self.task_type,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_r2': train_r2,
                'test_r2': test_r2
            }
        else:
            # Convert predictions to binary for classification
            train_preds_binary = (train_preds > 0.5).astype(int)
            test_preds_binary = (test_preds > 0.5).astype(int)
            
            train_acc = accuracy_score(y_train, train_preds_binary)
            test_acc = accuracy_score(y_test, test_preds_binary)
            train_f1 = f1_score(y_train, train_preds_binary)
            test_f1 = f1_score(y_test, test_preds_binary)
            
            print(f"Train Accuracy: {train_acc:.3f}")
            print(f"Test Accuracy: {test_acc:.3f}")
            print(f"Train F1: {train_f1:.3f}")
            print(f"Test F1: {test_f1:.3f}")
            
            results = {
                'task_type': self.task_type,
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'train_f1': train_f1,
                'test_f1': test_f1
            }
        
        return results
    
    def save_model(self, filepath):
        """Save the trained model and preprocessors"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_dim': len(self.feature_columns),
                'task_type': self.task_type
            },
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_columns': self.feature_columns
        }, filepath)
        print(f"PyTorch model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Recreate model
        config = checkpoint['model_config']
        self.model = StudentPerformanceNet(
            config['input_dim'], 
            config['task_type']
        ).to(self.device)
        
        # Load state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint['scaler']
        self.label_encoder = checkpoint['label_encoder']
        self.feature_columns = checkpoint['feature_columns']
        self.task_type = config['task_type']
        
        print(f"PyTorch model loaded from {filepath}")
    
    def predict(self, data):
        """Make predictions on new data"""
        self.model.eval()
        
        X, _ = self.preprocess_data(data)
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
            predictions = predictions.cpu().numpy().flatten()
            
        if self.task_type == 'classification':
            # Return both probabilities and binary predictions
            binary_predictions = (predictions > 0.5).astype(int)
            return predictions, binary_predictions
        else:
            return predictions

def train_pytorch_models(data_path="data/institution_0.csv", models_dir="models"):
    """Train PyTorch models for both regression and classification"""
    os.makedirs(models_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    data = pd.read_csv(data_path)
    print(f"Loaded data shape: {data.shape}")
    
    results = {}
    
    # Train regression model
    print("\n" + "="*50)
    print("PYTORCH REGRESSION MODEL")
    print("="*50)
    
    reg_trainer = PyTorchTrainer(task_type='regression')
    reg_results, reg_losses = reg_trainer.train(data, epochs=100, batch_size=64, learning_rate=0.001)
    reg_trainer.save_model(os.path.join(models_dir, "pytorch_regression.pth"))
    results['regression'] = reg_results
    
    # Train classification model
    print("\n" + "="*50)
    print("PYTORCH CLASSIFICATION MODEL")
    print("="*50)
    
    clf_trainer = PyTorchTrainer(task_type='classification')
    clf_results, clf_losses = clf_trainer.train(data, epochs=100, batch_size=64, learning_rate=0.001)
    clf_trainer.save_model(os.path.join(models_dir, "pytorch_classification.pth"))
    results['classification'] = clf_results
    
    return results

def main():
    """Main function to train PyTorch models"""
    print("Starting PyTorch Model Training...")
    
    results = train_pytorch_models()
    
    print(f"\nPyTorch Results Summary:")
    for task, metrics in results.items():
        print(f"\n{task.upper()}:")
        for metric, value in metrics.items():
            if metric != 'task_type':
                print(f"  {metric}: {value:.3f}")
    
    print("\nPyTorch model training completed!")

if __name__ == "__main__":
    main()