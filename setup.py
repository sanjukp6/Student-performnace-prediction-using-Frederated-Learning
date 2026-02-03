#!/usr/bin/env python3
"""
Setup script for the Federated Learning Student Performance Prediction Project
This script sets up the project environment and runs initial data generation
"""

import os
import sys
import subprocess
import json
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        return False
    
    print(f"✓ Python version: {sys.version}")
    return True

def create_directories():
    """Create necessary directories"""
    directories = [
        'data',
        'models', 
        'results',
        'privacy_results',
        'logs',
        'notebooks'
    ]
    
    for dir_name in directories:
        os.makedirs(dir_name, exist_ok=True)
        print(f"✓ Created directory: {dir_name}/")

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    
    try:
        # Check if requirements.txt exists
        if os.path.exists('requirements.txt'):
            subprocess.check_call([
                sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
            ])
        else:
            # Install packages individually
            packages = [
                'pandas>=1.5.0',
                'numpy>=1.21.0', 
                'scikit-learn>=1.1.0',
                'torch>=1.12.0',
                'torchvision>=0.13.0',
                'flwr>=1.4.0',
                'opacus>=1.4.0',
                'matplotlib>=3.5.0',
                'seaborn>=0.11.0',
                'joblib>=1.1.0',
                'jupyter>=1.0.0'
            ]
            
            for package in packages:
                print(f"Installing {package}...")
                subprocess.check_call([
                    sys.executable, '-m', 'pip', 'install', package
                ])
        
        print("✓ All packages installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing packages: {e}")
        return False

def generate_initial_data():
    """Generate initial dataset"""
    print("Generating initial student performance dataset...")
    
    try:
        # Import and run data generator
        from data_generator import main as generate_data
        generate_data()
        print("✓ Initial dataset generated successfully")
        return True
        
    except Exception as e:
        print(f"✗ Error generating data: {e}")
        return False

def train_baseline_models():
    """Train baseline models for comparison"""
    print("Training baseline models...")
    
    try:
        from baseline_model import main as train_baseline
        train_baseline()
        print("✓ Baseline models trained successfully")
        return True
        
    except Exception as e:
        print(f"✗ Error training baseline models: {e}")
        return False

def create_config_file():
    """Create configuration file"""
    config = {
        "project_name": "Federated Learning Student Performance Prediction",
        "version": "1.0.0",
        "created": "2024",
        "settings": {
            "n_institutions": 5,
            "students_per_institution": 1000,
            "default_task": "regression",
            "default_strategy": "fedavg",
            "default_rounds": 10,
            "server_address": "localhost:8080"
        },
        "paths": {
            "data_dir": "data",
            "models_dir": "models",
            "results_dir": "results", 
            "privacy_results_dir": "privacy_results"
        }
    }
    
    with open('config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("✓ Configuration file created")

def create_readme():
    """Create README file with instructions"""
    readme_content = """# Federated Learning for Student Performance Prediction

This project implements a federated learning system for predicting student performance using synthetic educational data.

## Project Structure

```
federated-learning-student-performance/
├── data/                          # Generated datasets
├── models/                        # Trained models
├── results/                       # Federated learning results
├── privacy_results/              # Differential privacy results
├── logs/                         # Training logs
├── notebooks/                    # Jupyter notebooks
├── data_generator.py             # Synthetic data generation
├── baseline_model.py             # Baseline model training
├── pytorch_model.py              # PyTorch neural network models
├── federated_client.py           # Federated learning client
├── federated_server.py           # Federated learning server
├── run_federated_experiment.py   # Experiment runner
├── differential_privacy.py       # Privacy experiments
├── setup.py                      # This setup script
├── requirements.txt              # Python dependencies
└── config.json                   # Configuration file
```

## Quick Start

1. **Setup Environment**:
   ```bash
   python setup.py
   ```

2. **Run Individual Components**:
   ```bash
   # Generate data (if not done by setup)
   python data_generator.py
   
   # Train baseline models
   python baseline_model.py
   
   # Train PyTorch models
   python pytorch_model.py
   ```

3. **Run Federated Learning Experiments**:
   ```bash
   # Comprehensive experiments (recommended)
   python run_federated_experiment.py --mode comprehensive
   
   # Single experiment
   python run_federated_experiment.py --mode single --task regression --strategy fedavg --rounds 10
   
   # Analyze existing results
   python run_federated_experiment.py --mode analyze
   ```

4. **Run Privacy Experiments**:
   ```bash
   python differential_privacy.py
   ```

## Manual Federated Learning

To run federated learning manually:

1. **Start Server** (in terminal 1):
   ```bash
   python federated_server.py regression fedavg 10
   ```

2. **Start Clients** (in separate terminals):
   ```bash
   python federated_client.py 0 regression
   python federated_client.py 1 regression
   python federated_client.py 2 regression
   # ... (start as many clients as needed)
   ```

## Key Features

- **Synthetic Data**: Realistic student performance data with institutional bias
- **Multiple Tasks**: Regression (grade prediction) and classification (pass/fail)
- **Federated Strategies**: FedAvg, FedProx
- **Differential Privacy**: Privacy-preserving model training
- **Comprehensive Evaluation**: Performance metrics and visualizations

## Results

- Check `results/` for federated learning experiment results
- Check `privacy_results/` for differential privacy analysis
- View generated plots for performance comparisons

## Configuration

Edit `config.json` to modify:
- Number of institutions and students
- Server address and port
- Default experiment parameters
"""
    
    with open('README.md', 'w') as f:
        f.write(readme_content)
    
    print("✓ README.md created")

def run_quick_test():
    """Run a quick test to verify everything works"""
    print("Running quick system test...")
    
    try:
        # Test data loading
        import pandas as pd
        data = pd.read_csv('data/institution_0.csv')
        print(f"✓ Data loading test passed ({len(data)} samples)")
        
        # Test model creation
        import torch
        from pytorch_model import StudentPerformanceNet
        model = StudentPerformanceNet(6, 'regression')
        print("✓ Model creation test passed")
        
        # Test basic training
        from pytorch_model import PyTorchTrainer
        trainer = PyTorchTrainer('regression')
        print("✓ Training setup test passed")
        
        return True
        
    except Exception as e:
        print(f"✗ System test failed: {e}")
        return False

def main():
    """Main setup function"""
    print("="*60)
    print("FEDERATED LEARNING STUDENT PERFORMANCE PREDICTION")
    print("PROJECT SETUP")
    print("="*60)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("Warning: Some packages failed to install. You may need to install them manually.")
    
    # Generate initial data
    if not generate_initial_data():
        print("Warning: Data generation failed. Please run data_generator.py manually.")
    
    # Train baseline models
    if not train_baseline_models():
        print("Warning: Baseline training failed. Please run baseline_model.py manually.")
    
    # Create config and documentation
    create_config_file()
    create_readme()
    
    # Run quick test
    if run_quick_test():
        print("\n" + "="*60)
        print("✓ PROJECT SETUP COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\nNext steps:")
        print("1. Review the generated README.md file")
        print("2. Run comprehensive experiments:")
        print("   python run_federated_experiment.py --mode comprehensive")
        print("3. Explore differential privacy:")
        print("   python differential_privacy.py")
        print("4. Check results in the results/ directory")
    else:
        print("\n" + "="*60)
        print("⚠  SETUP COMPLETED WITH WARNINGS")
        print("="*60)
        print("Some components may not work correctly.")
        print("Please check error messages above and install missing dependencies.")

if __name__ == "__main__":
    main()