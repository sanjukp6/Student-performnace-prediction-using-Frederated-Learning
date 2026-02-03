import subprocess
import threading
import time
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import signal
import sys

class FederatedExperiment:
    """Class to run complete federated learning experiments"""
    
    def __init__(self, n_clients=5, server_address="localhost:8080"):
        self.n_clients = n_clients
        self.server_address = server_address
        self.server_process = None
        self.client_processes = []
        
    def start_server(self, task_type='regression', strategy='fedavg', num_rounds=10):
        """Start the federated learning server"""
        print(f"Starting server for {task_type} task with {strategy} strategy...")
        
        server_cmd = [
            sys.executable, "federated_server.py",
            task_type, strategy, str(num_rounds)
        ]
        
        self.server_process = subprocess.Popen(
            server_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Give server time to start
        time.sleep(3)
        return self.server_process
    
    def start_clients(self, task_type='regression', delay_between_clients=2):
        """Start all federated learning clients"""
        print(f"Starting {self.n_clients} clients...")
        
        for client_id in range(self.n_clients):
            print(f"Starting client {client_id}...")
            
            client_cmd = [
                sys.executable, "federated_client.py",
                str(client_id), task_type, self.server_address
            ]
            
            client_process = subprocess.Popen(
                client_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True
            )
            
            self.client_processes.append(client_process)
            
            # Small delay between starting clients
            if delay_between_clients > 0:
                time.sleep(delay_between_clients)
        
        return self.client_processes
    
    def monitor_processes(self, max_wait_time=600):  # 10 minutes max
        """Monitor server and client processes"""
        print("Monitoring federated learning processes...")
        
        start_time = time.time()
        
        while True:
            # Check if server is done
            if self.server_process and self.server_process.poll() is not None:
                print("Server process completed")
                break
            
            # Check for timeout
            if time.time() - start_time > max_wait_time:
                print(f"Timeout reached ({max_wait_time}s), terminating processes...")
                self.cleanup()
                return False
            
            time.sleep(5)  # Check every 5 seconds
        
        # Wait a bit more for clients to finish
        time.sleep(5)
        self.cleanup()
        return True
    
    def cleanup(self):
        """Clean up all processes"""
        print("Cleaning up processes...")
        
        # Terminate clients
        for i, process in enumerate(self.client_processes):
            if process and process.poll() is None:
                print(f"Terminating client {i}")
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
        
        # Terminate server
        if self.server_process and self.server_process.poll() is None:
            print("Terminating server")
            self.server_process.terminate()
            try:
                self.server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.server_process.kill()
        
        self.client_processes = []
        self.server_process = None
    
    def run_experiment(self, task_type='regression', strategy='fedavg', num_rounds=10):
        """Run a complete federated learning experiment"""
        print(f"\n{'='*60}")
        print(f"RUNNING FEDERATED EXPERIMENT")
        print(f"Task: {task_type}")
        print(f"Strategy: {strategy}")
        print(f"Rounds: {num_rounds}")
        print(f"Clients: {self.n_clients}")
        print(f"{'='*60}")
        
        try:
            # Start server
            self.start_server(task_type, strategy, num_rounds)
            
            # Start clients
            self.start_clients(task_type)
            
            # Monitor until completion
            success = self.monitor_processes()
            
            if success:
                print("✓ Experiment completed successfully!")
                return True
            else:
                print("✗ Experiment timed out or failed")
                return False
                
        except KeyboardInterrupt:
            print("\nExperiment interrupted by user")
            self.cleanup()
            return False
        except Exception as e:
            print(f"Error during experiment: {e}")
            self.cleanup()
            return False

def analyze_results(results_dir="results"):
    """Analyze and visualize federated learning results"""
    if not os.path.exists(results_dir):
        print(f"Results directory {results_dir} not found")
        return
    
    # Find all result files
    result_files = [f for f in os.listdir(results_dir) if f.endswith('.json')]
    
    if not result_files:
        print(f"No result files found in {results_dir}")
        return
    
    print(f"Found {len(result_files)} result files")
    
    # Load and analyze results
    all_results = []
    
    for file in result_files:
        filepath = os.path.join(results_dir, file)
        with open(filepath, 'r') as f:
            data = json.load(f)
            all_results.append(data)
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Federated Learning Results Analysis', fontsize=16)
    
    # Plot 1: Loss over rounds for different experiments
    ax1 = axes[0, 0]
    for result in all_results:
        strategy = result['strategy']
        task = result['task_type']
        rounds = [r['round'] for r in result['round_metrics']]
        losses = [r['loss'] for r in result['round_metrics']]
        
        label = f"{strategy}_{task}"
        ax1.plot(rounds, losses, marker='o', label=label)
    
    ax1.set_xlabel('Round')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss vs Rounds')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: Performance metrics for regression tasks
    ax2 = axes[0, 1]
    regression_results = [r for r in all_results if r['task_type'] == 'regression']
    
    for result in regression_results:
        strategy = result['strategy']
        rounds = [r['round'] for r in result['round_metrics']]
        mae = [r.get('mae', 0) for r in result['round_metrics']]
        
        ax2.plot(rounds, mae, marker='s', label=f"{strategy}_MAE")
    
    ax2.set_xlabel('Round')
    ax2.set_ylabel('Mean Absolute Error')
    ax2.set_title('Regression Performance (MAE)')
    ax2.legend()
    ax2.grid(True)
    
    # Plot 3: Performance metrics for classification tasks
    ax3 = axes[1, 0]
    classification_results = [r for r in all_results if r['task_type'] == 'classification']
    
    for result in classification_results:
        strategy = result['strategy']
        rounds = [r['round'] for r in result['round_metrics']]
        accuracy = [r.get('accuracy', 0) for r in result['round_metrics']]
        
        ax3.plot(rounds, accuracy, marker='^', label=f"{strategy}_Accuracy")
    
    ax3.set_xlabel('Round')
    ax3.set_ylabel('Accuracy')
    ax3.set_title('Classification Performance (Accuracy)')
    ax3.legend()
    ax3.grid(True)
    
    # Plot 4: Summary comparison
    ax4 = axes[1, 1]
    
    # Create summary data
    summary_data = []
    for result in all_results:
        final_metrics = result['round_metrics'][-1] if result['round_metrics'] else {}
        summary_data.append({
            'Strategy': result['strategy'],
            'Task': result['task_type'],
            'Final_Loss': final_metrics.get('loss', 0),
            'Performance': final_metrics.get('mae' if result['task_type'] == 'regression' else 'accuracy', 0)
        })
    
    if summary_data:
        df_summary = pd.DataFrame(summary_data)
        
        # Create bar plot for final performance
        strategies = df_summary['Strategy'].unique()
        tasks = df_summary['Task'].unique()
        
        x = range(len(strategies))
        width = 0.35
        
        for i, task in enumerate(tasks):
            task_data = df_summary[df_summary['Task'] == task]
            values = [task_data[task_data['Strategy'] == s]['Performance'].iloc[0] if len(task_data[task_data['Strategy'] == s]) > 0 else 0 for s in strategies]
            ax4.bar([xi + i*width for xi in x], values, width, label=f'{task}_performance')
        
        ax4.set_xlabel('Strategy')
        ax4.set_ylabel('Final Performance')
        ax4.set_title('Final Performance Comparison')
        ax4.set_xticks([xi + width/2 for xi in x])
        ax4.set_xticklabels(strategies)
        ax4.legend()
        ax4.grid(True, axis='y')
    
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(results_dir, f'federated_analysis_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Analysis plot saved to {plot_path}")
    
    plt.show()
    
    return all_results

def compare_with_baseline(results_dir="results", models_dir="models"):
    """Compare federated learning results with baseline models"""
    print("\n" + "="*50)
    print("COMPARING FEDERATED VS BASELINE MODELS")
    print("="*50)
    
    # Load baseline results
    baseline_path = os.path.join(models_dir, "baseline_results.json")
    if not os.path.exists(baseline_path):
        print("Baseline results not found. Run baseline_model.py first.")
        return
    
    with open(baseline_path, 'r') as f:
        baseline_results = json.load(f)
    
    # Load federated results
    federated_results = analyze_results(results_dir)
    
    if not federated_results:
        print("No federated results found.")
        return
    
    print("\nComparison Summary:")
    print("-" * 40)
    
    for task_type in ['regression', 'classification']:
        print(f"\n{task_type.upper()} TASK:")
        
        # Baseline performance
        baseline_metrics = baseline_results.get(task_type, {})
        if task_type == 'regression':
            baseline_perf = baseline_metrics.get('test_mae', 0)
            metric_name = 'MAE'
        else:
            baseline_perf = baseline_metrics.get('test_accuracy', 0)
            metric_name = 'Accuracy'
        
        print(f"  Baseline {metric_name}: {baseline_perf:.3f}")
        
        # Federated performance
        for result in federated_results:
            if result['task_type'] == task_type and result['round_metrics']:
                final_metrics = result['round_metrics'][-1]
                if task_type == 'regression':
                    fed_perf = final_metrics.get('mae', 0)
                else:
                    fed_perf = final_metrics.get('accuracy', 0)
                
                strategy = result['strategy']
                print(f"  Federated ({strategy}) {metric_name}: {fed_perf:.3f}")
                
                # Calculate improvement/degradation
                if task_type == 'regression':
                    # Lower MAE is better
                    improvement = ((baseline_perf - fed_perf) / baseline_perf) * 100
                    direction = "improvement" if improvement > 0 else "degradation"
                else:
                    # Higher accuracy is better
                    improvement = ((fed_perf - baseline_perf) / baseline_perf) * 100
                    direction = "improvement" if improvement > 0 else "degradation"
                
                print(f"    -> {abs(improvement):.1f}% {direction} over baseline")

def run_comprehensive_experiment():
    """Run comprehensive federated learning experiments"""
    print("COMPREHENSIVE FEDERATED LEARNING EXPERIMENT")
    print("="*60)
    
    # Experiment configurations
    experiments = [
        {'task': 'regression', 'strategy': 'fedavg', 'rounds': 15},
        {'task': 'regression', 'strategy': 'fedprox', 'rounds': 15},
        {'task': 'classification', 'strategy': 'fedavg', 'rounds': 15},
        {'task': 'classification', 'strategy': 'fedprox', 'rounds': 15},
    ]
    
    # Create experiment runner
    experiment_runner = FederatedExperiment(n_clients=5)
    
    successful_experiments = 0
    
    for i, config in enumerate(experiments, 1):
        print(f"\n[{i}/{len(experiments)}] Running experiment...")
        print(f"Task: {config['task']}, Strategy: {config['strategy']}, Rounds: {config['rounds']}")
        
        success = experiment_runner.run_experiment(
            task_type=config['task'],
            strategy=config['strategy'],
            num_rounds=config['rounds']
        )
        
        if success:
            successful_experiments += 1
            print(f"✓ Experiment {i} completed successfully")
        else:
            print(f"✗ Experiment {i} failed")
        
        # Wait between experiments
        if i < len(experiments):
            print("Waiting 10 seconds before next experiment...")
            time.sleep(10)
    
    print(f"\n{'='*60}")
    print(f"EXPERIMENT SUMMARY")
    print(f"Completed: {successful_experiments}/{len(experiments)} experiments")
    print(f"{'='*60}")
    
    if successful_experiments > 0:
        # Analyze all results
        print("\nAnalyzing results...")
        analyze_results()
        
        # Compare with baseline
        compare_with_baseline()
        
        print("\nComprehensive experiment completed!")
        print("Check the 'results' directory for detailed results and visualizations.")
    
    return successful_experiments

def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run Federated Learning Experiments')
    parser.add_argument('--mode', choices=['single', 'comprehensive', 'analyze'], 
                       default='comprehensive', help='Experiment mode')
    parser.add_argument('--task', choices=['regression', 'classification'], 
                       default='regression', help='Task type for single experiment')
    parser.add_argument('--strategy', choices=['fedavg', 'fedprox'], 
                       default='fedavg', help='Strategy for single experiment')
    parser.add_argument('--rounds', type=int, default=10, 
                       help='Number of rounds for single experiment')
    parser.add_argument('--clients', type=int, default=5, 
                       help='Number of clients')
    
    args = parser.parse_args()
    
    if args.mode == 'single':
        # Run single experiment
        experiment = FederatedExperiment(n_clients=args.clients)
        success = experiment.run_experiment(args.task, args.strategy, args.rounds)
        
        if success:
            analyze_results()
            compare_with_baseline()
    
    elif args.mode == 'comprehensive':
        # Run comprehensive experiments
        run_comprehensive_experiment()
    
    elif args.mode == 'analyze':
        # Just analyze existing results
        analyze_results()
        compare_with_baseline()

if __name__ == "__main__":
    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        print('\nExperiment interrupted by user')
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    
    main()