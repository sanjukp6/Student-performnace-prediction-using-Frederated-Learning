import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score, classification_report
import joblib
import os
import json

class BaselineModel:
    def __init__(self, task_type='regression'):
        """
        Initialize baseline model
        task_type: 'regression' for final_grade prediction, 'classification' for pass_fail prediction
        """
        self.task_type = task_type
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.model = None
        self.feature_columns = None
        
    def preprocess_data(self, data):
        """Preprocess the data for training"""
        # Create a copy to avoid modifying original data
        processed_data = data.copy()
        
        # Encode categorical variables
        processed_data['parental_education_encoded'] = self.label_encoder.fit_transform(
            processed_data['parental_education']
        )
        
        # Select features (exclude target variables and IDs)
        feature_columns = [
            'age', 'study_hours', 'previous_grade', 'attendance_rate', 
            'assignments_submitted', 'parental_education_encoded'
        ]
        
        self.feature_columns = feature_columns
        
        X = processed_data[feature_columns]
        
        if self.task_type == 'regression':
            y = processed_data['final_grade']
        else:  # classification
            y = processed_data['pass_fail_status']
            
        return X, y
    
    def train(self, data):
        """Train the baseline model"""
        X, y = self.preprocess_data(data)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Choose model based on task type
        if self.task_type == 'regression':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            
        # Train model
        print(f"Training {self.task_type} model...")
        self.model.fit(X_train, y_train)
        
        # Evaluate
        train_pred = self.model.predict(X_train)
        test_pred = self.model.predict(X_test)
        
        print(f"\nTraining Results:")
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        
        if self.task_type == 'regression':
            train_mae = mean_absolute_error(y_train, train_pred)
            test_mae = mean_absolute_error(y_test, test_pred)
            train_r2 = r2_score(y_train, train_pred)
            test_r2 = r2_score(y_test, test_pred)
            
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
            
        else:  # classification
            train_acc = accuracy_score(y_train, train_pred)
            test_acc = accuracy_score(y_test, test_pred)
            train_f1 = f1_score(y_train, train_pred)
            test_f1 = f1_score(y_test, test_pred)
            
            print(f"Train Accuracy: {train_acc:.3f}")
            print(f"Test Accuracy: {test_acc:.3f}")
            print(f"Train F1: {train_f1:.3f}")
            print(f"Test F1: {test_f1:.3f}")
            
            print(f"\nClassification Report (Test Set):")
            print(classification_report(y_test, test_pred))
            
            results = {
                'task_type': self.task_type,
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'train_f1': train_f1,
                'test_f1': test_f1
            }
            
        return results, (X_test, y_test, test_pred)
    
    def save_model(self, filepath):
        """Save the trained model and preprocessors"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_columns': self.feature_columns,
            'task_type': self.task_type
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
        
    def load_model(self, filepath):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoder = model_data['label_encoder']
        self.feature_columns = model_data['feature_columns']
        self.task_type = model_data['task_type']
        print(f"Model loaded from {filepath}")

def train_baseline_models(data_path="data/institution_0.csv", models_dir="models"):
    """Train baseline models for both regression and classification tasks"""
    os.makedirs(models_dir, exist_ok=True)
    
    # Load data from first institution as baseline
    print("Loading data...")
    data = pd.read_csv(data_path)
    print(f"Loaded data shape: {data.shape}")
    print(f"Data from: {data_path}")
    
    results = {}
    
    # Train regression model
    print("\n" + "="*50)
    print("REGRESSION MODEL (Final Grade Prediction)")
    print("="*50)
    
    reg_model = BaselineModel(task_type='regression')
    reg_results, reg_test_data = reg_model.train(data)
    reg_model.save_model(os.path.join(models_dir, "baseline_regression.pkl"))
    results['regression'] = reg_results
    
    # Train classification model
    print("\n" + "="*50)
    print("CLASSIFICATION MODEL (Pass/Fail Prediction)")
    print("="*50)
    
    clf_model = BaselineModel(task_type='classification')
    clf_results, clf_test_data = clf_model.train(data)
    clf_model.save_model(os.path.join(models_dir, "baseline_classification.pkl"))
    results['classification'] = clf_results
    
    # Save results
    results_path = os.path.join(models_dir, "baseline_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    return results

def evaluate_on_all_institutions(models_dir="models", data_dir="data"):
    """Evaluate baseline models on all institutions"""
    print("\n" + "="*50)
    print("EVALUATING ON ALL INSTITUTIONS")
    print("="*50)
    
    # Load models
    reg_model = BaselineModel(task_type='regression')
    reg_model.load_model(os.path.join(models_dir, "baseline_regression.pkl"))
    
    clf_model = BaselineModel(task_type='classification')
    clf_model.load_model(os.path.join(models_dir, "baseline_classification.pkl"))
    
    # Evaluate on each institution
    all_results = {}
    
    for i in range(5):  # Assuming 5 institutions
        inst_path = os.path.join(data_dir, f"institution_{i}.csv")
        if not os.path.exists(inst_path):
            continue
            
        data = pd.read_csv(inst_path)
        print(f"\nInstitution {i}:")
        
        # Preprocess data
        X_reg, y_reg = reg_model.preprocess_data(data)
        X_clf, y_clf = clf_model.preprocess_data(data)
        
        X_reg_scaled = reg_model.scaler.transform(X_reg)
        X_clf_scaled = clf_model.scaler.transform(X_clf)
        
        # Regression predictions
        reg_pred = reg_model.model.predict(X_reg_scaled)
        reg_mae = mean_absolute_error(y_reg, reg_pred)
        reg_r2 = r2_score(y_reg, reg_pred)
        
        # Classification predictions
        clf_pred = clf_model.model.predict(X_clf_scaled)
        clf_acc = accuracy_score(y_clf, clf_pred)
        clf_f1 = f1_score(y_clf, clf_pred)
        
        print(f"  Regression - MAE: {reg_mae:.3f}, R²: {reg_r2:.3f}")
        print(f"  Classification - Accuracy: {clf_acc:.3f}, F1: {clf_f1:.3f}")
        
        all_results[f'institution_{i}'] = {
            'regression': {'mae': reg_mae, 'r2': reg_r2},
            'classification': {'accuracy': clf_acc, 'f1': clf_f1}
        }
    
    # Save evaluation results
    eval_results_path = os.path.join(models_dir, "baseline_evaluation_all_institutions.json")
    with open(eval_results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nEvaluation results saved to {eval_results_path}")
    
    return all_results

def main():
    """Main function to run baseline model training and evaluation"""
    print("Starting Baseline Model Training...")
    
    # Train baseline models on institution 0
    results = train_baseline_models()
    
    print(f"\nBaseline Results Summary:")
    for task, metrics in results.items():
        print(f"\n{task.upper()}:")
        for metric, value in metrics.items():
            if metric != 'task_type':
                print(f"  {metric}: {value:.3f}")
    
    # Evaluate on all institutions
    eval_results = evaluate_on_all_institutions()
    
    print("\nBaseline model training and evaluation completed!")

if __name__ == "__main__":
    main()