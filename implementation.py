import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score
import os
import json
import warnings
warnings.filterwarnings("ignore")

from pytorch_model import StudentPerformanceNet

class DPFederatedClient:
    """Federated Learning Client with Differential Privacy"""
    
    def __init__(self, client_id: int, data_path: str, task_type: str = 'regression', 
                 epsilon: float = 1.0, delta: float = 1e-5):
        """
        Initialize DP Federated Client
        
        Args:
            client_id: Client identifier
            data_path: Path to client's data
            task_type: 'regression' or 'classification'
            epsilon: Privacy budget (lower = more private)
            delta: Privacy parameter
        """
        self.client_id = client_id
        self.task_type = task_type
        self.epsilon = epsilon
        self.delta = delta
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load and preprocess data
        self.data = pd.read_csv(data_path)
        self.X, self.y = self.preprocess_data(self.data)
        
        # Initialize model
        input_dim = self.X.shape[1]
        self.model = StudentPerformanceNet(input_dim, task_type).to(self.device)
        
        # Setup privacy engine
        self.privacy_engine = None
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        print(f"DP Client {client_id} initialized with ε={epsilon}, δ={delta}")
        print(f"Dataset size: {len(self.data)} samples")
        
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
    
    def setup_privacy_engine(self, batch_size: int, epochs: int):
        """Setup Opacus privacy engine"""
        try:
            # Attach privacy engine to optimizer
            self.privacy_engine = PrivacyEngine()
            
            # Create temporary dataloader for privacy engine setup
            X_tensor = torch.FloatTensor(self.X).to(self.device)
            y_tensor = torch.FloatTensor(self.y).to(self.device)
            
            if self.task_type == 'classification':
                y_tensor = y_tensor.unsqueeze(1)
            else:
                y_tensor = y_tensor.unsqueeze(1)
                
            dataset = TensorDataset(X_tensor, y_tensor)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            # Make model and optimizer private
            self.model, self.optimizer, dataloader = self.privacy_engine.make_private_with_epsilon(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=dataloader,
                epochs=epochs,
                target_epsilon=self.epsilon,
                target_delta=self.delta,
                max_grad_norm=1.0,
            )
            
            print(f"Privacy engine setup complete. Noise multiplier: {self.optimizer.noise_multiplier:.4f}")
            return True
            
        except Exception as e:
            print(f"Error setting up privacy engine: {e}")
            return False
    
    def train_with_privacy(self, epochs: int = 5, batch_size: int = 32):
        """Train model with differential privacy"""
        # Setup privacy engine
        privacy_setup = self.setup_privacy_engine(batch_size, epochs)
        if not privacy_setup:
            print("Failed to setup privacy engine, training without DP")
            return self.train_without_privacy(epochs, batch_size)
        
        # Create data loader
        X_tensor = torch.FloatTensor(self.X).to(self.device)
        y_tensor = torch.FloatTensor(self.y).to(self.device)
        
        if self.task_type == 'classification':
            y_tensor = y_tensor.unsqueeze(1)
            criterion = nn.BCELoss()
        else:
            y_tensor = y_tensor.unsqueeze(1)
            criterion = nn.MSELoss()
            
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop with memory management
        self.model.train()
        total_loss = 0.0
        
        with BatchMemoryManager(
            data_loader=dataloader, 
            max_physical_batch_size=min(batch_size, 64),  # Limit memory usage
            optimizer=self.optimizer
        ) as memory_safe_data_loader:
            
            for epoch in range(epochs):
                epoch_loss = 0.0
                
                for batch_X, batch_y in memory_safe_data_loader:
                    self.optimizer.zero_grad()
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    self.optimizer.step()
                    epoch_loss += loss.item()
                
                total_loss += epoch_loss / len(memory_safe_data_loader)
        
        avg_loss = total_loss / epochs
        
        # Get privacy accounting
        spent_epsilon = self.privacy_engine.get_epsilon(self.delta)
        
        print(f"DP Client {self.client_id} - Training complete")
        print(f"  Average loss: {avg_loss:.4f}")
        print(f"  Privacy spent: ε = {spent_epsilon:.4f} (budget: {self.epsilon})")
        
        return avg_loss, spent_epsilon
    
    def train_without_privacy(self, epochs: int = 5, batch_size: int = 32):
        """Train model without differential privacy (baseline)"""
        # Create data loader
        X_tensor = torch.FloatTensor(self.X).to(self.device)
        y_tensor = torch.FloatTensor(self.y).to(self.device)
        
        if self.task_type == 'classification':
            y_tensor = y_tensor.unsqueeze(1)
            criterion = nn.BCELoss()
        else:
            y_tensor = y_tensor.unsqueeze(1)
            criterion = nn.MSELoss()
            
        dataset = TensorDataset(X_tensor, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop
        self.model.train()
        total_loss = 0.0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            
            total_loss += epoch_loss / len(dataloader)
        
        avg_loss = total_loss / epochs
        
        print(f"Non-DP Client {self.client_id} - Training complete. Avg loss: {avg_loss:.4f}")
        
        return avg_loss, 0.0  # No privacy cost
    
    def evaluate(self):
        """Evaluate the model"""
        self.model.eval()
        
        X_tensor = torch.FloatTensor(self.X).to(self.device)
        y_tensor = torch.FloatTensor(self.y).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
            predictions = predictions.cpu().numpy().flatten()
        
        if self.task_type == 'regression':
            mae = mean_absolute_error(self.y, predictions)
            r2 = r2_score(self.y, predictions)
            
            print(f"Client {self.client_id} Evaluation - MAE: {mae:.3f}, R²: {r2:.3f}")
            return {'mae': mae, 'r2': r2}
        else:
            predictions_binary = (predictions > 0.5).astype(int)
            accuracy = accuracy_score(self.y, predictions_binary)
            f1 = f1_score(self.y, predictions_binary)
            
            print(f"Client {self.client_id} Evaluation - Accuracy: {accuracy:.3f}, F1: {f1:.3f}")
            return {'accuracy': accuracy, 'f1': f1}
    
    def get_model_parameters(self):
        """Get model parameters for federated aggregation"""
        return [param.detach().cpu().numpy() for param in self.model.parameters()]
    
    def set_model_parameters(self, parameters):
        """Set model parameters from federated aggregation"""
        with torch.no_grad():
            for param, new_param in zip(self.model.parameters(), parameters):
                param.copy_(torch.tensor(new_param).to(self.device))

def run_privacy_experiment(epsilon_values=[0.1, 0.5, 1.0, 2.0, 5.0], 
                          task_type='regression', results_dir="privacy_results"):
    """Run differential privacy experiment with different epsilon values"""
    
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"Running Differential Privacy Experiment")
    print(f"Task: {task_type}")
    print(f"Epsilon values: {epsilon_values}")
    
    results = []
    
    for epsilon in epsilon_values:
        print(f"\n{'='*50}")
        print(f"EPSILON = {epsilon}")
        print(f"{'='*50}")
        
        # Test on multiple institutions
        institution_results = []
        
        for inst_id in range(3):  # Use first 3 institutions
            data_path = f"data/institution_{inst_id}.csv"
            
            if not os.path.exists(data_path):
                print(f"Data file not found: {data_path}")
                continue
            
            print(f"\nTesting on Institution {inst_id}...")
            
            # DP Client
            dp_client = DPFederatedClient(
                client_id=inst_id,
                data_path=data_path,
                task_type=task_type,
                epsilon=epsilon,
                delta=1e-5
            )
            
            # Train with DP
            dp_loss, privacy_spent = dp_client.train_with_privacy(epochs=10, batch_size=64)
            dp_metrics = dp_client.evaluate()
            
            # Non-DP Client (baseline)
            non_dp_client = DPFederatedClient(
                client_id=inst_id,
                data_path=data_path,
                task_type=task_type,
                epsilon=float('inf'),  # No privacy constraint
                delta=0
            )
            
            # Train without DP
            non_dp_loss, _ = non_dp_client.train_without_privacy(epochs=10, batch_size=64)
            non_dp_metrics = non_dp_client.evaluate()
            
            # Store results
            inst_result = {
                'institution_id': inst_id,
                'epsilon': epsilon,
                'dp_loss': dp_loss,
                'non_dp_loss': non_dp_loss,
                'privacy_spent': privacy_spent,
                'dp_metrics': dp_metrics,
                'non_dp_metrics': non_dp_metrics
            }
            
            institution_results.append(inst_result)
        
        # Aggregate results across institutions
        if institution_results:
            avg_dp_loss = np.mean([r['dp_loss'] for r in institution_results])
            avg_non_dp_loss = np.mean([r['non_dp_loss'] for r in institution_results])
            avg_privacy_spent = np.mean([r['privacy_spent'] for r in institution_results])
            
            if task_type == 'regression':
                avg_dp_mae = np.mean([r['dp_metrics']['mae'] for r in institution_results])
                avg_non_dp_mae = np.mean([r['non_dp_metrics']['mae'] for r in institution_results])
                
                print(f"\nEpsilon {epsilon} Summary:")
                print(f"  DP MAE: {avg_dp_mae:.3f}")
                print(f"  Non-DP MAE: {avg_non_dp_mae:.3f}")
                print(f"  Privacy cost: {avg_privacy_spent:.4f}")
                print(f"  Performance degradation: {((avg_dp_mae - avg_non_dp_mae) / avg_non_dp_mae * 100):.1f}%")
                
            else:  # classification
                avg_dp_acc = np.mean([r['dp_metrics']['accuracy'] for r in institution_results])
                avg_non_dp_acc = np.mean([r['non_dp_metrics']['accuracy'] for r in institution_results])
                
                print(f"\nEpsilon {epsilon} Summary:")
                print(f"  DP Accuracy: {avg_dp_acc:.3f}")
                print(f"  Non-DP Accuracy: {avg_non_dp_acc:.3f}")
                print(f"  Privacy cost: {avg_privacy_spent:.4f}")
                print(f"  Performance degradation: {((avg_non_dp_acc - avg_dp_acc) / avg_non_dp_acc * 100):.1f}%")
            
            # Store aggregated results
            epsilon_result = {
                'epsilon': epsilon,
                'avg_dp_loss': avg_dp_loss,
                'avg_non_dp_loss': avg_non_dp_loss,
                'avg_privacy_spent': avg_privacy_spent,
                'institution_results': institution_results,
                'task_type': task_type
            }
            
            results.append(epsilon_result)
    
    # Save results
    results_path = os.path.join(results_dir, f'privacy_experiment_{task_type}.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nPrivacy experiment results saved to {results_path}")
    
    # Create privacy-utility tradeoff plot
    create_privacy_plots(results, results_dir, task_type)
    
    return results

def create_privacy_plots(results, results_dir, task_type):
    """Create privacy-utility tradeoff visualization"""
    import matplotlib.pyplot as plt
    
    if not results:
        return
    
    epsilons = [r['epsilon'] for r in results]
    
    if task_type == 'regression':
        dp_maes = []
        non_dp_maes = []
        
        for result in results:
            dp_mae = np.mean([inst['dp_metrics']['mae'] for inst in result['institution_results']])
            non_dp_mae = np.mean([inst['non_dp_metrics']['mae'] for inst in result['institution_results']])
            dp_maes.append(dp_mae)
            non_dp_maes.append(non_dp_mae)
        
        plt.figure(figsize=(10, 6))
        plt.plot(epsilons, dp_maes, 'o-', label='With Differential Privacy', linewidth=2)
        plt.axhline(y=non_dp_maes[0], color='r', linestyle='--', label='Without Privacy (Baseline)', linewidth=2)
        plt.xlabel('Privacy Budget (ε)')
        plt.ylabel('Mean Absolute Error')
        plt.title('Privacy-Utility Tradeoff (Regression Task)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log')
        
    else:  # classification
        dp_accs = []
        non_dp_accs = []
        
        for result in results:
            dp_acc = np.mean([inst['dp_metrics']['accuracy'] for inst in result['institution_results']])
            non_dp_acc = np.mean([inst['non_dp_metrics']['accuracy'] for inst in result['institution_results']])
            dp_accs.append(dp_acc)
            non_dp_accs.append(non_dp_acc)
        
        plt.figure(figsize=(10, 6))
        plt.plot(epsilons, dp_accs, 'o-', label='With Differential Privacy', linewidth=2)
        plt.axhline(y=non_dp_accs[0], color='r', linestyle='--', label='Without Privacy (Baseline)', linewidth=2)
        plt.xlabel('Privacy Budget (ε)')
        plt.ylabel('Accuracy')
        plt.title('Privacy-Utility Tradeoff (Classification Task)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log')
    
    plot_path = os.path.join(results_dir, f'privacy_tradeoff_{task_type}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Privacy tradeoff plot saved to {plot_path}")
    
    plt.show()

def main():
    """Main function for differential privacy experiments"""
    print("DIFFERENTIAL PRIVACY EXPERIMENTS")
    print("="*50)
    
    # Run experiments for both tasks
    for task_type in ['regression', 'classification']:
        print(f"\n\nRunning {task_type} experiments...")
        
        epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
        
        results = run_privacy_experiment(
            epsilon_values=epsilon_values,
            task_type=task_type,
            results_dir="privacy_results"
        )
        
        print(f"\n{task_type.capitalize()} privacy experiment completed!")
    
    print("\nAll differential privacy experiments completed!")
    print("Check the 'privacy_results' directory for detailed results and visualizations.")

if __name__ == "__main__":
    main()