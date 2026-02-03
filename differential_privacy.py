#!/usr/bin/env python3
"""
Complete Project Runner for Federated Learning Student Performance Prediction

This script runs the entire project pipeline from start to finish:
1. Setup and data generation
2. Baseline model training
3. Federated learning experiments
4. Differential privacy experiments
5. Comprehensive analysis

Usage:
    python run_all.py [--quick] [--skip-privacy] [--rounds N]
    
Arguments:
    --quick         : Run with reduced parameters for faster execution
    --skip-privacy  : Skip differential privacy experiments (time-consuming)
    --rounds N      : Number of federated learning rounds (default: 10)
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path

def print_header(title):
    """Print formatted header"""
    print("\n" + "="*60)
    print(f"{title:^60}")
    print("="*60)

def print_step(step_num, total_steps, description):
    """Print step information"""
    print(f"\n[Step {step_num}/{total_steps}] {description}")
    print("-" * 50)

def run_command(command_func, description, error_msg=None):
    """Run a command with error handling"""
    try:
        print(f"Running: {description}")
        start_time = time.time()
        result = command_func()
        end_time = time.time()
        print(f"✓ Completed in {end_time - start_time:.1f} seconds")
        return result, True
    except Exception as e:
        print(f"✗ Error: {e}")
        if error_msg:
            print(f"  {error_msg}")
        return None, False

def setup_project():
    """Setup project environment"""
    from setup import main as setup_main
    setup_main()

def generate_data():
    """Generate synthetic data"""
    from data_generator import main as generate_main
    generate_main()

def train_baseline():
    """Train baseline models"""
    from baseline_model import main as baseline_main
    baseline_main()

def train_pytorch_models():
    """Train PyTorch models"""
    from pytorch_model import main as pytorch_main
    pytorch_main()

def run_federated_experiments(num_rounds=10, quick_mode=False):
    """Run federated learning experiments"""
    from run_all import FederatedExperiment
    
    if quick_mode:
        # Quick experiments with fewer rounds
        experiments = [
            {'task': 'regression', 'strategy': 'fedavg', 'rounds': max(5, num_rounds//2)},
            {'task': 'classification', 'strategy': 'fedavg', 'rounds': max(5, num_rounds//2)},
        ]
    else:
        # Full experiments
        experiments = [
            {'task': 'regression', 'strategy': 'fedavg', 'rounds': num_rounds},
            {'task': 'regression', 'strategy': 'fedprox', 'rounds': num_rounds},
            {'task': 'classification', 'strategy': 'fedavg', 'rounds': num_rounds},
            {'task': 'classification', 'strategy': 'fedprox', 'rounds': num_rounds},
        ]
    
    experiment_runner = FederatedExperiment(n_clients=5)
    successful_experiments = 0
    
    for i, config in enumerate(experiments, 1):
        print(f"\n[Experiment {i}/{len(experiments)}] {config['task']} with {config['strategy']}")
        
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
        
        # Brief pause between experiments
        if i < len(experiments):
            time.sleep(5)
    
    return successful_experiments, len(experiments)

def run_privacy_experiments(quick_mode=False):
    """Run differential privacy experiments"""
    from differential_privacy import run_privacy_experiment
    
    if quick_mode:
        epsilon_values = [1.0, 5.0]  # Fewer epsilon values for quick run
    else:
        epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    
    results = {}
    
    for task_type in ['regression', 'classification']:
        print(f"\nRunning privacy experiments for {task_type}...")
        
        try:
            task_results = run_privacy_experiment(
                epsilon_values=epsilon_values,
                task_type=task_type,
                results_dir="privacy_results"
            )
            results[task_type] = task_results
            print(f"✓ Privacy experiments for {task_type} completed")
        except Exception as e:
            print(f"✗ Privacy experiments for {task_type} failed: {e}")
            results[task_type] = None
    
    return results

def analyze_results():
    """Analyze all results"""
    from run_all import analyze_results, compare_with_baseline
    
    print("Analyzing federated learning results...")
    federated_results = analyze_results("results")
    
    print("Comparing with baseline models...")
    compare_with_baseline("results", "models")
    
    return federated_results

def generate_final_report(start_time, federated_success, privacy_results):
    """Generate final project report"""
    end_time = time.time()
    total_time = end_time - start_time
    
    report = {
        "project_name": "Federated Learning Student Performance Prediction",
        "execution_date": datetime.now().isoformat(),
        "total_execution_time_minutes": total_time / 60,
        "results_summary": {
            "data_generated": os.path.exists("data/combined_data.csv"),
            "baseline_trained": os.path.exists("models/baseline_results.json"),
            "federated_experiments": {
                "successful": federated_success[0],
                "total": federated_success[1],
                "success_rate": federated_success[0] / federated_success[1] if federated_success[1] > 0 else 0
            },
            "privacy_experiments": {
                "regression_completed": privacy_results.get('regression') is not None,
                "classification_completed": privacy_results.get('classification') is not None
            },
            "results_available": len(list(Path("results").glob("*.json"))) if Path("results").exists() else 0,
            "privacy_results_available": len(list(Path("privacy_results").glob("*.json"))) if Path("privacy_results").exists() else 0
        }
    }
    
    # Save report
    report_path = f"project_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print_header("PROJECT EXECUTION SUMMARY")
    
    print(f"📅 Execution Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⏱️  Total Time: {total_time/60:.1f} minutes")
    print(f"📊 Data Generated: {'✓' if report['results_summary']['data_generated'] else '✗'}")
    print(f"🤖 Baseline Models: {'✓' if report['results_summary']['baseline_trained'] else '✗'}")
    print(f"🤝 Federated Experiments: {federated_success[0]}/{federated_success[1]} successful")
    print(f"🔒 Privacy Experiments: {'✓' if any(privacy_results.values()) else '✗'}")
    print(f"📈 Result Files: {report['results_summary']['results_available']} federated, {report['results_summary']['privacy_results_available']} privacy")
    
    print(f"\n📄 Full report saved to: {report_path}")
    
    return report

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Run complete federated learning project')
    parser.add_argument('--quick', action='store_true', 
                       help='Run with reduced parameters for faster execution')
    parser.add_argument('--skip-privacy', action='store_true',
                       help='Skip differential privacy experiments')
    parser.add_argument('--rounds', type=int, default=10,
                       help='Number of federated learning rounds')
    parser.add_argument('--skip-setup', action='store_true',
                       help='Skip initial setup (data generation, baseline training)')
    
    args = parser.parse_args()
    
    start_time = time.time()
    
    print_header("FEDERATED LEARNING STUDENT PERFORMANCE PREDICTION")
    print(f"🚀 Starting complete project execution")
    print(f"⚡ Quick mode: {'ON' if args.quick else 'OFF'}")
    print(f"🔒 Privacy experiments: {'SKIPPED' if args.skip_privacy else 'INCLUDED'}")
    print(f"🔄 Federated rounds: {args.rounds}")
    
    # Step 1: Project Setup
    if not args.skip_setup:
        print_step(1, 6 if not args.skip_privacy else 5, "Project Setup")
        _, setup_success = run_command(
            setup_project,
            "Setting up project environment and generating data",
            "Check Python version and dependencies"
        )
        
        if not setup_success:
            print("⚠️  Setup failed, but continuing with existing data...")
    else:
        print("\n[Skipped] Project setup")
    
    # Step 2: Baseline Models
    if not args.skip_setup:
        print_step(2, 6 if not args.skip_privacy else 5, "Baseline Model Training")
        _, baseline_success = run_command(
            train_baseline,
            "Training baseline models for comparison",
            "Ensure data is available in data/ directory"
        )
    else:
        print("\n[Skipped] Baseline training")
    
    # Step 3: PyTorch Models (Optional)
    print_step(3, 6 if not args.skip_privacy else 5, "PyTorch Model Training")
    _, pytorch_success = run_command(
        train_pytorch_models,
        "Training PyTorch neural network models",
        "This step is optional for comparison"
    )
    
    # Step 4: Federated Learning Experiments
    print_step(4, 6 if not args.skip_privacy else 5, "Federated Learning Experiments")
    federated_results, fed_success = run_command(
        lambda: run_federated_experiments(args.rounds, args.quick),
        "Running federated learning experiments",
        "Check if data files exist and server ports are available"
    )
    
    federated_success = federated_results if fed_success else (0, 1)
    
    # Step 5: Differential Privacy (Optional)
    if not args.skip_privacy:
        print_step(5, 6, "Differential Privacy Experiments")
        privacy_results, privacy_success = run_command(
            lambda: run_privacy_experiments(args.quick),
            "Running differential privacy experiments",
            "This step is time-consuming and can be skipped with --skip-privacy"
        )
        
        if not privacy_success:
            privacy_results = {}
    else:
        print("\n[Skipped] Differential privacy experiments")
        privacy_results = {}
    
    # Step 6: Analysis
    print_step(6 if not args.skip_privacy else 5, 6 if not args.skip_privacy else 5, "Results Analysis")
    _, analysis_success = run_command(
        analyze_results,
        "Analyzing and comparing all results",
        "Some analysis may fail if experiments were unsuccessful"
    )
    
    # Generate Final Report
    print_header("GENERATING FINAL REPORT")
    final_report = generate_final_report(start_time, federated_success, privacy_results)
    
    # Next Steps
    print_header("NEXT STEPS")
    print("🔍 Explore Results:")
    print("   • Check results/ directory for federated learning results")
    print("   • Check privacy_results/ directory for privacy analysis")
    print("   • Open analysis_notebook.ipynb for interactive exploration")
    
    print("\n📊 View Visualizations:")
    print("   • Look for generated .png files in results directories")
    print("   • Run the Jupyter notebook for interactive plots")
    
    print("\n🔧 Customize Experiments:")
    print("   • Edit config.json for different parameters")
    print("   • Modify data_generator.py for different data distributions")
    print("   • Extend federated_server.py for new aggregation strategies")
    
    print("\n🚀 Advanced Usage:")
    print("   • Run individual components manually")
    print("   • Experiment with different privacy budgets")
    print("   • Add custom evaluation metrics")
    
    total_time = time.time() - start_time
    print(f"\n🎉 Project execution completed in {total_time/60:.1f} minutes!")
    
    # Return status code
    if federated_success[0] > 0:  # At least some experiments succeeded
        return 0
    else:
        print("\n⚠️  Warning: No federated experiments succeeded")
        return 1

if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⏹️  Execution interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Unexpected error: {e}")
        sys.exit(1)