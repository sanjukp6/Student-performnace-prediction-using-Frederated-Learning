# Federated Learning for Student Performance Prediction

A comprehensive implementation of federated learning for predicting student performance using synthetic educational data. This project demonstrates privacy-preserving collaborative machine learning across multiple educational institutions.

## 🎯 Project Overview

This project implements a complete federated learning pipeline that:
- **Generates realistic synthetic student data** with institutional bias
- **Trains baseline models** for performance comparison
- **Implements federated learning** with multiple aggregation strategies
- **Provides differential privacy** for enhanced privacy protection
- **Offers comprehensive analysis** tools and visualizations

## 📁 Project Structure

```
federated-learning-student-performance/
├── 📊 data/                          # Generated datasets
├── 🤖 models/                        # Trained models  
├── 📈 results/                       # Federated learning results
├── 🔒 privacy_results/               # Differential privacy results
├── 📝 logs/                          # Training logs
├── 📓 notebooks/                     # Jupyter notebooks
├── 📄 data_generator.py              # Synthetic data generation
├── 📄 baseline_model.py              # Baseline model training
├── 📄 pytorch_model.py               # PyTorch neural network models
├── 📄 federated_client.py            # Federated learning client
├── 📄 federated_server.py            # Federated learning server
├── 📄 run_federated_experiment.py    # Experiment runner
├── 📄 differential_privacy.py        # Privacy experiments
├── 📄 setup.py                       # Project setup script
├── 📄 requirements.txt               # Python dependencies
├── 📄 config.json                    # Configuration file
├── 📄 analysis_notebook.ipynb        # Jupyter analysis notebook
└── 📄 README.md                      # This file
```

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone or download the project files
# Navigate to the project directory
cd federated-learning-student-performance

# Run the setup script (installs dependencies and generates initial data)
python setup.py
```

### 2. Run Experiments

#### Option A: Comprehensive Experiments (Recommended)
```bash
python run_federated_experiment.py --mode comprehensive
```

#### Option B: Single Experiment
```bash
python run_federated_experiment.py --mode single --task regression --strategy fedavg --rounds 10
```

#### Option C: Privacy Experiments
```bash
python differential_privacy.py
```

### 3. Analyze Results

```bash
# Analyze existing results
python run_federated_experiment.py --mode analyze

# Or use the Jupyter notebook for interactive analysis
jupyter notebook analysis_notebook.ipynb
```

## 🛠 Manual Setup (Alternative)

If the setup script fails, you can run components manually:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data
python data_generator.py

# 3. Train baseline models
python baseline_model.py

# 4. Train PyTorch models (optional)
python pytorch_model.py
```

## 🔄 Manual Federated Learning

For manual control over the federated learning process:

### Start the Server
```bash
# Terminal 1: Start server
python federated_server.py regression fedavg 10
# Arguments: [task_type] [strategy] [num_rounds]
```

### Start Clients
```bash
# Terminal 2-6: Start clients (one per terminal)
python federated_client.py 0 regression
python federated_client.py 1 regression
python federated_client.py 2 regression
python federated_client.py 3 regression
python federated_client.py 4 regression
# Arguments: [client_id] [task_type] [server_address]
```

## 📊 Key Features

### 🎲 Synthetic Data Generation
- **5 simulated institutions** with different characteristics
- **Realistic student features**: age, study hours, attendance, previous grades, parental education
- **Non-IID data distribution** to simulate real-world heterogeneity
- **Both regression and classification tasks**

### 🤝 Federated Learning
- **Multiple strategies**: FedAvg, FedProx
- **Two task types**: Grade prediction (regression), Pass/Fail (classification)
- **Comprehensive evaluation** with round-by-round metrics
- **Automated experiment management**

### 🔐 Differential Privacy
- **Opacus integration** for formal privacy guarantees
- **Multiple epsilon values** for privacy-utility tradeoff analysis
- **Comparative analysis** with and without privacy
- **Privacy budget tracking**

### 📈 Analysis & Visualization
- **Performance comparisons** between federated and centralized approaches
- **Privacy-utility tradeoff** visualizations
- **Training progress** monitoring
- **Institution-specific** performance analysis

## 📋 Results & Metrics

### Regression Task
- **Mean Absolute Error (MAE)**
- **R² Score**
- **Training/Validation loss**

### Classification Task
- **Accuracy**
- **F1 Score**
- **Precision/Recall**

### Privacy Metrics
- **Privacy budget (ε) spent**
- **Performance degradation** due to privacy
- **Noise multiplier** tracking

## 🔧 Configuration

Edit `config.json` to customize:

```json
{
  "settings": {
    "n_institutions": 5,
    "students_per_institution": 1000,
    "default_task": "regression",
    "default_strategy": "fedavg",
    "default_rounds": 10,
    "server_address": "localhost:8080"
  }
}
```

## 📦 Dependencies

Core dependencies:
- **pandas**, **numpy**: Data manipulation
- **scikit-learn**: Machine learning utilities
- **torch**: Deep learning framework
- **flwr**: Federated learning framework
- **opacus**: Differential privacy
- **matplotlib**, **seaborn**: Visualization

See `requirements.txt` for complete list with versions.

## 🎯 Experiment Types

### 1. Baseline Experiments
Compare federated learning against centralized training on single institution data.

### 2. Federated Learning Experiments
- **FedAvg**: Standard federated averaging
- **FedProx**: Handles non-IID data better
- **Multiple rounds**: Convergence analysis

### 3. Privacy Experiments
- **Differential Privacy**: Formal privacy guarantees
- **Multiple ε values**: Privacy budget analysis
- **Performance impact**: Privacy-utility tradeoffs

### 4. Comparative Analysis
- **Cross-institutional** performance
- **Strategy comparison** (FedAvg vs FedProx)
- **Task comparison** (regression vs classification)

## 📊 Expected Results

Based on the project design, you can expect:

### Performance Hierarchy
1. **Centralized (All Data)**: Best performance, no privacy
2. **Federated Learning**: Competitive performance, privacy-preserving
3. **Differential Privacy**: Good performance with formal privacy guarantees
4. **Local Only**: Baseline performance, limited data

### Key Insights
- **FedProx** typically outperforms **FedAvg** on non-IID data
- **Classification** tasks are more robust to privacy noise than **regression**
- **ε ≥ 1.0** provides reasonable privacy-utility tradeoff
- **Institution heterogeneity** affects convergence speed

## 🚦 Troubleshooting

### Common Issues

**1. Port Already in Use**
```bash
# Change server address in config.json or use different port
python federated_server.py regression fedavg 10 --address localhost:8081
```

**2. Missing Dependencies**
```bash
pip install -r requirements.txt
# Or install individual packages as needed
```

**3. CUDA Issues**
```bash
# Force CPU usage if CUDA problems occur
export CUDA_VISIBLE_DEVICES=""
```

**4. Memory Issues**
- Reduce batch size in experiments
- Use fewer clients simultaneously
- Reduce dataset size in data_generator.py

### Performance Tips
- Use **GPU** if available for faster training
- Start with **fewer rounds** for testing
- Use **smaller datasets** during development
- Monitor **system resources** during experiments

## 🤝 Contributing

This project is designed for educational purposes. To extend it:

1. **Add new aggregation strategies** in `federated_server.py`
2. **Implement new privacy mechanisms** in `differential_privacy.py`
3. **Extend data generation** with more realistic features
4. **Add new evaluation metrics** in analysis components
5. **Create specialized visualizations** for specific use cases

## 📚 Educational Value

This project demonstrates:
- **Federated Learning** concepts and implementation
- **Privacy-preserving** machine learning techniques
- **Non-IID data** challenges in distributed learning
- **System design** for distributed ML experiments
- **Performance evaluation** methodologies
- **Real-world deployment** considerations

## 🔍 Advanced Features

### Custom Strategies
Implement new federated learning algorithms by extending the base strategy classes in `federated_server.py`.

### Custom Privacy Mechanisms
Add new privacy techniques beyond differential privacy in `differential_privacy.py`.

### Custom Datasets
Modify `data_generator.py` to create domain-specific synthetic datasets.

### Custom Analysis
Extend the Jupyter notebook with specialized analysis for your use case.

## 📞 Support

For questions or issues:
1. Check the troubleshooting section above
2. Review the generated logs in the `logs/` directory
3. Use the Jupyter notebook for interactive debugging
4. Examine the configuration in `config.json`

## 🏆 Project Achievements

This implementation showcases:
- ✅ **Complete federated learning pipeline** from data generation to analysis
- ✅ **Multiple aggregation strategies** (FedAvg, FedProx)
- ✅ **Differential privacy integration** with formal guarantees
- ✅ **Comprehensive evaluation framework** with detailed metrics
- ✅ **Production-ready code structure** with proper error handling
- ✅ **Interactive analysis tools** for result exploration
- ✅ **Extensible architecture** for future enhancements

## 🎓 Learning Outcomes

After completing this project, you will understand:
- How federated learning works in practice
- Privacy-preserving machine learning techniques
- Challenges of non-IID data in distributed systems
- Tradeoffs between privacy and utility
- System design for distributed ML applications
- Performance evaluation methodologies for federated systems

## 📈 Future Extensions

Potential improvements and extensions:
- **Secure aggregation** protocols
- **Byzantine-robust** federated learning
- **Personalized federated learning** approaches
- **Communication compression** techniques
- **Adaptive federated optimization** methods
- **Real-world deployment** considerations
- **Mobile/edge computing** integration

---

**Happy Learning! 🎉**

This project provides a solid foundation for understanding federated learning and privacy-preserving machine learning. Feel free to experiment, modify, and extend the code to explore different aspects of these exciting research areas.