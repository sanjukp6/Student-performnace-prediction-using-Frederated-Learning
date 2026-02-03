import flwr as fl
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from flwr.common import Parameters, Scalar
from flwr.server.strategy import FedAvg, FedProx, FedAdam
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

from pytorch_model import StudentPerformanceNet

class CustomFedAvg(FedAvg):
    """Custom FedAvg strategy with enhanced logging and evaluation"""
    
    def __init__(self, task_type: str = 'regression', **kwargs):
        super().__init__(**kwargs)
        self.task_type = task_type
        self.round_metrics = []
        
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation results from all clients"""
        
        if not results:
            return None, {}
        
        # Extract metrics from each client
        client_metrics = []
        total_examples = 0
        total_loss = 0.0
        
        for _, evaluate_res in results:
            num_examples = evaluate_res.num_examples
            loss = evaluate_res.loss
            metrics = evaluate_res.metrics
            
            client_metrics.append(metrics)
            total_examples += num_examples
            total_loss += loss * num_examples
        
        # Calculate weighted average loss
        avg_loss = total_loss / total_examples if total_examples > 0 else 0.0
        
        # Aggregate metrics based on task type
        aggregated_metrics = {}
        
        if self.task_type == 'regression':
            # Aggregate MAE and R²
            mae_sum = sum(metrics.get('mae', 0) * len(results) for metrics in client_metrics)
            r2_sum = sum(metrics.get('r2', 0) * len(results) for metrics in client_metrics)
            
            aggregated_metrics['mae'] = mae_sum / len(results)
            aggregated_metrics['r2'] = r2_sum / len(results)
            
        else:  # classification
            # Aggregate accuracy and F1
            acc_sum = sum(metrics.get('accuracy', 0) * len(results) for metrics in client_metrics)
            f1_sum = sum(metrics.get('f1', 0) * len(results) for metrics in client_metrics)
            
            aggregated_metrics['accuracy'] = acc_sum / len(results)
            aggregated_metrics['f1'] = f1_sum / len(results)
        
        # Store round metrics
        round_info = {
            'round': server_round,
            'loss': avg_loss,
            'num_clients': len(results),
            'total_examples': total_examples,
            **aggregated_metrics
        }
        self.round_metrics.append(round_info)
        
        # Print round summary
        print(f"\nRound {server_round} Summary:")
        print(f"  Participating clients: {len(results)}")
        print(f"  Total examples: {total_examples}")
        print(f"  Average loss: {avg_loss:.4f}")
        
        if self.task_type == 'regression':
            print(f"  Average MAE: {aggregated_metrics['mae']:.3f}")
            print(f"  Average R²: {aggregated_metrics['r2']:.3f}")
        else:
            print(f"  Average Accuracy: {aggregated_metrics['accuracy']:.3f}")
            print(f"  Average F1: {aggregated_metrics['f1']:.3f}")
        
        return avg_loss, aggregated_metrics

class CustomFedProx(FedProx):
    """Custom FedProx strategy with enhanced logging"""
    
    def __init__(self, task_type: str = 'regression', **kwargs):
        super().__init__(**kwargs)
        self.task_type = task_type
        self.round_metrics = []
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[Union[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation results - same as CustomFedAvg"""
        
        if not results:
            return None, {}
        
        client_metrics = []
        total_examples = 0
        total_loss = 0.0
        
        for _, evaluate_res in results:
            num_examples = evaluate_res.num_examples
            loss = evaluate_res.loss
            metrics = evaluate_res.metrics
            
            client_metrics.append(metrics)
            total_examples += num_examples
            total_loss += loss * num_examples
        
        avg_loss = total_loss / total_examples if total_examples > 0 else 0.0
        
        aggregated_metrics = {}
        
        if self.task_type == 'regression':
            mae_sum = sum(metrics.get('mae', 0) * len(results) for metrics in client_metrics)
            r2_sum = sum(metrics.get('r2', 0) * len(results) for metrics in client_metrics)
            
            aggregated_metrics['mae'] = mae_sum / len(results)
            aggregated_metrics['r2'] = r2_sum / len(results)
            
        else:
            acc_sum = sum(metrics.get('accuracy', 0) * len(results) for metrics in client_metrics)
            f1_sum = sum(metrics.get('f1', 0) * len(results) for metrics in client_metrics)
            
            aggregated_metrics['accuracy'] = acc_sum / len(results)
            aggregated_metrics['f1'] = f1_sum / len(results)
        
        round_info = {
            'round': server_round,
            'loss': avg_loss,
            'num_clients': len(results),
            'total_examples': total_examples,
            **aggregated_metrics
        }
        self.round_metrics.append(round_info)
        
        print(f"\n[FedProx] Round {server_round} Summary:")
        print(f"  Participating clients: {len(results)}")
        print(f"  Average loss: {avg_loss:.4f}")
        
        if self.task_type == 'regression':
            print(f"  Average MAE: {aggregated_metrics['mae']:.3f}")
            print(f"  Average R²: {aggregated_metrics['r2']:.3f}")
        else:
            print(f"  Average Accuracy: {aggregated_metrics['accuracy']:.3f}")
            print(f"  Average F1: {aggregated_metrics['f1']:.3f}")
        
        return avg_loss, aggregated_metrics

def get_initial_parameters(task_type: str = 'regression') -> Parameters:
    """Get initial model parameters"""
    model = StudentPerformanceNet(input_dim=6, task_type=task_type)
    return fl.common.ndarrays_to_parameters([val.cpu().numpy() for _, val in model.state_dict().items()])

def save_results(strategy, strategy_name: str, task_type: str, results_dir: str = "results"):
    """Save federated learning results"""
    os.makedirs(results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"federated_{strategy_name}_{task_type}_{timestamp}.json"
    filepath = os.path.join(results_dir, filename)
    
    results = {
        "strategy": strategy_name,
        "task_type": task_type,
        "timestamp": timestamp,
        "round_metrics": strategy.round_metrics
    }
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {filepath}")
    return filepath

def run_federated_server(
    task_type: str = 'regression',
    strategy_name: str = 'fedavg',
    num_rounds: int = 10,
    min_fit_clients: int = 3,
    min_evaluate_clients: int = 3,
    min_available_clients: int = 3,
    server_address: str = "localhost:8080"
):
    """Run federated learning server"""
    
    print(f"Starting Federated Learning Server")
    print(f"Task: {task_type}")
    print(f"Strategy: {strategy_name}")
    print(f"Rounds: {num_rounds}")
    print(f"Server address: {server_address}")
    print(f"Min clients: {min_available_clients}")
    
    # Get initial parameters
    initial_parameters = get_initial_parameters(task_type)
    
    # Configure client instructions
    def fit_config(server_round: int):
        """Return training configuration dict for each round"""
        config = {
            "server_round": server_round,
            "local_epochs": 5 if server_round < 3 else 3,  # More epochs in early rounds
            "batch_size": 32,
            "learning_rate": 0.001
        }
        return config
    
    def evaluate_config(server_round: int):
        """Return evaluation configuration dict for each round"""
        return {"server_round": server_round}
    
    # Select strategy
    if strategy_name.lower() == 'fedavg':
        strategy = CustomFedAvg(
            task_type=task_type,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            evaluate_metrics_aggregation_fn=None,
            fit_metrics_aggregation_fn=None,
            initial_parameters=initial_parameters,
            on_fit_config_fn=fit_config,
            on_evaluate_config_fn=evaluate_config,
        )
    elif strategy_name.lower() == 'fedprox':
        strategy = CustomFedProx(
            task_type=task_type,
            min_fit_clients=min_fit_clients,
            min_evaluate_clients=min_evaluate_clients,
            min_available_clients=min_available_clients,
            proximal_mu=0.1,  # FedProx proximal term
            initial_parameters=initial_parameters,
            on_fit_config_fn=fit_config,
            on_evaluate_config_fn=evaluate_config,
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")
    
    # Start server
    print(f"\nStarting Flower server...")
    try:
        fl.server.start_server(
            server_address=server_address,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy
        )
        
        # Save results after training
        results_path = save_results(strategy, strategy_name, task_type)
        
        print(f"\nFederated Learning completed!")
        print(f"Final results:")
        
        if strategy.round_metrics:
            final_metrics = strategy.round_metrics[-1]
            print(f"  Final loss: {final_metrics['loss']:.4f}")
            
            if task_type == 'regression':
                print(f"  Final MAE: {final_metrics['mae']:.3f}")
                print(f"  Final R²: {final_metrics['r2']:.3f}")
            else:
                print(f"  Final Accuracy: {final_metrics['accuracy']:.3f}")
                print(f"  Final F1: {final_metrics['f1']:.3f}")
        
        return results_path
        
    except Exception as e:
        print(f"Error running server: {e}")
        raise

if __name__ == "__main__":
    import sys
    
    # Parse command line arguments
    task_type = sys.argv[1] if len(sys.argv) > 1 else 'regression'
    strategy_name = sys.argv[2] if len(sys.argv) > 2 else 'fedavg'
    num_rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    
    print(f"Command line args: task={task_type}, strategy={strategy_name}, rounds={num_rounds}")
    
    run_federated_server(
        task_type=task_type,
        strategy_name=strategy_name,
        num_rounds=num_rounds,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3
    )