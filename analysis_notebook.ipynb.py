{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Federated Learning for Student Performance Prediction\n",
    "\n",
    "This notebook provides an interactive analysis of the federated learning system for predicting student performance.\n",
    "\n",
    "## Table of Contents\n",
    "1. [Data Exploration](#data-exploration)\n",
    "2. [Baseline Model Analysis](#baseline-analysis)\n",
    "3. [Federated Learning Results](#federated-results)\n",
    "4. [Privacy Analysis](#privacy-analysis)\n",
    "5. [Comparative Analysis](#comparative-analysis)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Import necessary libraries\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import json\n",
    "import os\n",
    "from pathlib import Path\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n",
    "\n",
    "# Set plotting style\n",
    "plt.style.use('seaborn-v0_8')\n",
    "sns.set_palette(\"husl\")\n",
    "\n",
    "print(\"Libraries imported successfully!\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Data Exploration {#data-exploration}"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load and explore the generated datasets\n",
    "data_dir = Path('data')\n",
    "institutions = []\n",
    "\n",
    "# Load data for each institution\n",
    "for i in range(5):\n",
    "    file_path = data_dir / f'institution_{i}.csv'\n",
    "    if file_path.exists():\n",
    "        data = pd.read_csv(file_path)\n",
    "        data['institution'] = i\n",
    "        institutions.append(data)\n",
    "        print(f\"Institution {i}: {len(data)} students\")\n",
    "\n",
    "# Combine all data\n",
    "combined_data = pd.concat(institutions, ignore_index=True)\n",
    "print(f\"\\nTotal students across all institutions: {len(combined_data)}\")\n",
    "\n",
    "# Display basic statistics\n",
    "print(\"\\nDataset Info:\")\n",
    "print(combined_data.info())\n",
    "\n",
    "print(\"\\nBasic Statistics:\")\n",
    "combined_data.describe()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize data distribution across institutions\n",
    "fig, axes = plt.subplots(2, 3, figsize=(18, 12))\n",
    "fig.suptitle('Data Distribution Across Institutions', fontsize=16)\n",
    "\n",
    "# Final grade distribution\n",
    "axes[0, 0].hist([inst_data['final_grade'] for inst_data in institutions], \n",
    "                bins=30, alpha=0.7, label=[f'Inst {i}' for i in range(5)])\n",
    "axes[0, 0].set_title('Final Grade Distribution')\n",
    "axes[0, 0].set_xlabel('Final Grade')\n",
    "axes[0, 0].legend()\n",
    "\n",
    "# Study hours by institution\n",
    "combined_data.boxplot(column='study_hours', by='institution', ax=axes[0, 1])\n",
    "axes[0, 1].set_title('Study Hours by Institution')\n",
    "axes[0, 1].set_xlabel('Institution')\n",
    "\n",
    "# Attendance rate by institution\n",
    "combined_data.boxplot(column='attendance_rate', by='institution', ax=axes[0, 2])\n",
    "axes[0, 2].set_title('Attendance Rate by Institution')\n",
    "axes[0, 2].set_xlabel('Institution')\n",
    "\n",
    "# Previous grade by institution\n",
    "combined_data.boxplot(column='previous_grade', by='institution', ax=axes[1, 0])\n",
    "axes[1, 0].set_title('Previous Grade by Institution')\n",
    "axes[1, 0].set_xlabel('Institution')\n",
    "\n",
    "# Pass rate by institution\n",
    "pass_rates = combined_data.groupby('institution')['pass_fail_status'].mean()\n",
    "axes[1, 1].bar(pass_rates.index, pass_rates.values)\n",
    "axes[1, 1].set_title('Pass Rate by Institution')\n",
    "axes[1, 1].set_xlabel('Institution')\n",
    "axes[1, 1].set_ylabel('Pass Rate')\n",
    "\n",
    "# Parental education distribution\n",
    "parental_ed_counts = pd.crosstab(combined_data['institution'], combined_data['parental_education'])\n",
    "parental_ed_counts.plot(kind='bar', ax=axes[1, 2], stacked=True)\n",
    "axes[1, 2].set_title('Parental Education by Institution')\n",
    "axes[1, 2].set_xlabel('Institution')\n",
    "axes[1, 2].legend(title='Parental Education')\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Correlation analysis\n",
    "# Prepare numerical data for correlation\n",
    "corr_data = combined_data.copy()\n",
    "corr_data['parental_education_encoded'] = corr_data['parental_education'].astype('category').cat.codes\n",
    "\n",
    "# Select numerical columns\n",
    "numerical_cols = ['age', 'study_hours', 'previous_grade', 'attendance_rate', \n",
    "                  'assignments_submitted', 'parental_education_encoded', 'final_grade', 'pass_fail_status']\n",
    "\n",
    "correlation_matrix = corr_data[numerical_cols].corr()\n",
    "\n",
    "# Plot correlation heatmap\n",
    "plt.figure(figsize=(10, 8))\n",
    "sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, \n",
    "            square=True, linewidths=0.1)\n",
    "plt.title('Feature Correlation Matrix')\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "# Print strongest correlations with final grade\n",
    "final_grade_corr = correlation_matrix['final_grade'].abs().sort_values(ascending=False)\n",
    "print(\"Strongest correlations with final grade:\")\n",
    "for feature, corr in final_grade_corr.items():\n",
    "    if feature != 'final_grade':\n",
    "        print(f\"{feature}: {corr:.3f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Baseline Model Analysis {#baseline-analysis}"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load baseline results\n",
    "baseline_results_path = Path('models/baseline_results.json')\n",
    "\n",
    "if baseline_results_path.exists():\n",
    "    with open(baseline_results_path, 'r') as f:\n",
    "        baseline_results = json.load(f)\n",
    "    \n",
    "    print(\"Baseline Model Results:\")\n",
    "    print(\"=\" * 40)\n",
    "    \n",
    "    for task, metrics in baseline_results.items():\n",
    "        print(f\"\\n{task.upper()} TASK:\")\n",
    "        for metric, value in metrics.items():\n",
    "            if metric != 'task_type':\n",
    "                print(f\"  {metric}: {value:.4f}\")\n",
    "else:\n",
    "    print(\"Baseline results not found. Please run baseline_model.py first.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load evaluation on all institutions\n",
    "eval_results_path = Path('models/baseline_evaluation_all_institutions.json')\n",
    "\n",
    "if eval_results_path.exists():\n",
    "    with open(eval_results_path, 'r') as f:\n",
    "        eval_results = json.load(f)\n",
    "    \n",
    "    # Visualize baseline performance across institutions\n",
    "    institutions = list(eval_results.keys())\n",
    "    \n",
    "    # Regression metrics\n",
    "    reg_mae = [eval_results[inst]['regression']['mae'] for inst in institutions]\n",
    "    reg_r2 = [eval_results[inst]['regression']['r2'] for inst in institutions]\n",
    "    \n",
    "    # Classification metrics\n",
    "    clf_acc = [eval_results[inst]['classification']['accuracy'] for inst in institutions]\n",
    "    clf_f1 = [eval_results[inst]['classification']['f1'] for inst in institutions]\n",
    "    \n",
    "    fig, axes = plt.subplots(2, 2, figsize=(15, 10))\n",
    "    fig.suptitle('Baseline Model Performance Across Institutions', fontsize=16)\n",
    "    \n",
    "    # MAE\n",
    "    axes[0, 0].bar(range(len(institutions)), reg_mae, color='skyblue')\n",
    "    axes[0, 0].set_title('Regression: Mean Absolute Error')\n",
    "    axes[0, 0].set_xlabel('Institution')\n",
    "    axes[0, 0].set_ylabel('MAE')\n",
    "    axes[0, 0].set_xticks(range(len(institutions)))\n",
    "    axes[0, 0].set_xticklabels([f'Inst {i}' for i in range(len(institutions))])\n",
    "    \n",
    "    # R²\n",
    "    axes[0, 1].bar(range(len(institutions)), reg_r2, color='lightgreen')\n",
    "    axes[0, 1].set_title('Regression: R² Score')\n",
    "    axes[0, 1].set_xlabel('Institution')\n",
    "    axes[0, 1].set_ylabel('R²')\n",
    "    axes[0, 1].set_xticks(range(len(institutions)))\n",
    "    axes[0, 1].set_xticklabels([f'Inst {i}' for i in range(len(institutions))])\n",
    "    \n",
    "    # Accuracy\n",
    "    axes[1, 0].bar(range(len(institutions)), clf_acc, color='coral')\n",
    "    axes[1, 0].set_title('Classification: Accuracy')\n",
    "    axes[1, 0].set_xlabel('Institution')\n",
    "    axes[1, 0].set_ylabel('Accuracy')\n",
    "    axes[1, 0].set_xticks(range(len(institutions)))\n",
    "    axes[1, 0].set_xticklabels([f'Inst {i}' for i in range(len(institutions))])\n",
    "    \n",
    "    # F1 Score\n",
    "    axes[1, 1].bar(range(len(institutions)), clf_f1, color='gold')\n",
    "    axes[1, 1].set_title('Classification: F1 Score')\n",
    "    axes[1, 1].set_xlabel('Institution')\n",
    "    axes[1, 1].set_ylabel('F1 Score')\n",
    "    axes[1, 1].set_xticks(range(len(institutions)))\n",
    "    axes[1, 1].set_xticklabels([f'Inst {i}' for i in range(len(institutions))])\n",
    "    \n",
    "    plt.tight_layout()\n",
    "    plt.show()\n",
    "    \n",
    "    print(\"\\nBaseline Performance Summary:\")\n",
    "    print(f\"Average MAE: {np.mean(reg_mae):.3f} ± {np.std(reg_mae):.3f}\")\n",
    "    print(f\"Average R²: {np.mean(reg_r2):.3f} ± {np.std(reg_r2):.3f}\")\n",
    "    print(f\"Average Accuracy: {np.mean(clf_acc):.3f} ± {np.std(clf_acc):.3f}\")\n",
    "    print(f\"Average F1: {np.mean(clf_f1):.3f} ± {np.std(clf_f1):.3f}\")\n",
    "else:\n",
    "    print(\"Evaluation results not found.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Federated Learning Results {#federated-results}"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load and analyze federated learning results\n",
    "results_dir = Path('results')\n",
    "result_files = list(results_dir.glob('*.json'))\n",
    "\n",
    "if result_files:\n",
    "    print(f\"Found {len(result_files)} federated learning result files:\")\n",
    "    for file in result_files:\n",
    "        print(f\"  - {file.name}\")\n",
    "    \n",
    "    # Load all results\n",
    "    federated_results = []\n",
    "    for file in result_files:\n",
    "        with open(file, 'r') as f:\n",
    "            data = json.load(f)\n",
    "            federated_results.append(data)\n",
    "    \n",
    "    print(f\"\\nLoaded {len(federated_results)} experiment results\")\n",
    "else:\n",
    "    print(\"No federated learning results found. Please run experiments first.\")\n",
    "    federated_results = []"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Visualize federated learning training progress\n",
    "if federated_results:\n",
    "    fig, axes = plt.subplots(2, 2, figsize=(15, 12))\n",
    "    fig.suptitle('Federated Learning Training Progress', fontsize=16)\n",
    "    \n",
    "    for result in federated_results:\n",
    "        strategy = result['strategy']\n",
    "        task = result['task_type']\n",
    "        rounds = [r['round'] for r in result['round_metrics']]\n",
    "        losses = [r['loss'] for r in result['round_metrics']]\n",
    "        \n",
    "        label = f\"{strategy}_{task}\"\n",
    "        \n",
    "        # Loss over rounds\n",
    "        axes[0, 0].plot(rounds, losses, marker='o', label=label, linewidth=2)\n",
    "    \n",
    "    axes[0, 0].set_xlabel('Round')\n",
    "    axes[0, 0].set_ylabel('Loss')\n",
    "    axes[0, 0].set_title('Training Loss vs Rounds')\n",
    "    axes[0, 0].legend()\n",
    "    axes[0, 0].grid(True, alpha=0.3)\n",
    "    \n",
    "    # Regression performance\n",
    "    regression_results = [r for r in federated_results if r['task_type'] == 'regression']\n",
    "    for result in regression_results:\n",
    "        strategy = result['strategy']\n",
    "        rounds = [r['round'] for r in result['round_metrics']]\n",
    "        mae = [r.get('mae', 0) for r in result['round_metrics']]\n",
    "        r2 = [r.get('r2', 0) for r in result['round_metrics']]\n",
    "        \n",
    "        axes[0, 1].plot(rounds, mae, marker='s', label=f\"{strategy}_MAE\", linewidth=2)\n",
    "        axes[1, 0].plot(rounds, r2, marker='^', label=f\"{strategy}_R²\", linewidth=2)\n",
    "    \n",
    "    axes[0, 1].set_xlabel('Round')
    axes[0, 1].set_ylabel('Mean Absolute Error')
    axes[0, 1].set_title('Regression: MAE vs Rounds')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_xlabel('Round')
    axes[1, 0].set_ylabel('R² Score')
    axes[1, 0].set_title('Regression: R² vs Rounds')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Classification performance
    classification_results = [r for r in federated_results if r['task_type'] == 'classification']
    for result in classification_results:
        strategy = result['strategy']
        rounds = [r['round'] for r in result['round_metrics']]
        accuracy = [r.get('accuracy', 0) for r in result['round_metrics']]
        
        axes[1, 1].plot(rounds, accuracy, marker='d', label=f"{strategy}_Accuracy", linewidth=2)
    
    axes[1, 1].set_xlabel('Round')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Classification: Accuracy vs Rounds')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
else:
    print("No federated results to visualize.")