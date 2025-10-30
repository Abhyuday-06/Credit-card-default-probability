# Convolvo 3.0: Credit Card Default Prediction

## Pan IIT AI/ML Hackathon Project

A machine learning solution for predicting credit card customer default probability using ensemble methods and advanced feature engineering techniques.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Key Features](#key-features)
- [Technical Stack](#technical-stack)
- [Results](#results)
- [Future Improvements](#future-improvements)

---

## Project Overview

This project aims to predict the probability of credit card customer defaults (represented by the `bad_flag` column) using historical customer data. The solution employs a Random Forest classifier with extensive feature engineering and data preprocessing to achieve reliable predictions.

**Problem Statement:** Predict customer default probability to enable proactive risk management and decision-making in credit card operations.

---

## Dataset

### Development Data
- **File:** `Dev_data_to_be_shared.csv`
- **Purpose:** Training and testing the model
- **Features:** Multiple customer attributes (onus_attribute_*) and financial indicators
- **Target Variable:** `bad_flag` (binary classification: 0 = no default, 1 = default)

### Validation Data
- **File:** `validation_data_to_be_shared.csv`
- **Purpose:** Final model predictions
- **Contains:** `account_number` and customer features

### Output
- **File:** `validation_predictions.csv`
- **Format:** `account_number`, `predicted_probability`

---

## Methodology

### 1. Data Exploration
- Analyzed dataset structure, data types, and distributions
- Identified missing value patterns using visualization heatmaps
- Generated statistical summaries for all features

### 2. Data Cleaning
- **Missing Value Threshold:** Removed features with >50% missing values
- **Imputation Strategy:** Median imputation for remaining missing values
- **Rationale:** Median is robust to outliers, suitable for financial data

### 3. Feature Engineering
- **Ratio Features:** Created `onus_ratio_2_17` = `onus_attribute_2 / onus_attribute_17`
- **Sum Features:** Created `onus_sum_23_20` = `onus_attribute_23 + onus_attribute_20`
- **Polynomial Features:** Generated degree-2 polynomial interactions for key attributes
- **Feature Scaling:** Applied MinMaxScaler normalization

### 4. Feature Selection
- **Correlation Analysis:** Selected features with |correlation| > 0.1 with target
- **Feature Importance:** Used Random Forest to rank feature importance
- **Top Features:** Selected top 10 most important features
- **Multicollinearity Check:** Calculated VIF (Variance Inflation Factor) scores

### 5. Model Training
- **Algorithm:** Random Forest Classifier
- **Hyperparameters:**
  - `n_estimators`: 200
  - `max_depth`: 15
  - `min_samples_split`: 10
  - `min_samples_leaf`: 5
  - `class_weight`: 'balanced' (handles class imbalance)
- **Train-Test Split:** 80-20 split with stratification

### 6. Model Evaluation
- **Primary Metric:** ROC-AUC Score
- **Visualization:** ROC Curve with comparison to random classifier
- **Rationale:** ROC-AUC is appropriate for imbalanced classification problems

### 7. Predictions
- Applied identical preprocessing pipeline to validation data
- Generated probability scores for each account
- Saved predictions with account identifiers

---

## Installation

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab

### Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels
```

### Alternative: Install from requirements
```bash
pip install -r requirements.txt
```

---

## Usage

### Running the Analysis

1. **Clone or download the project:**
   ```bash
   cd Convolvo-3.0
   ```

2. **Ensure data files are present:**
   - `Dev_data_to_be_shared.csv`
   - `validation_data_to_be_shared.csv`

3. **Open the notebook:**
   ```bash
   jupyter notebook Convolvo_3.0.ipynb
   ```

4. **Execute cells sequentially:**
   - Start from the top and run each cell in order
   - The notebook is structured as a complete pipeline

5. **Output:**
   - Predictions will be saved to `validation_predictions.csv`
   - Visualizations will display inline


## Project Structure

```
Convolvo-3.0/
├── Convolvo_3.0.ipynb              # Main analysis notebook
├── Dev_data_to_be_shared.csv       # Training dataset
├── validation_data_to_be_shared.csv # Validation dataset
├── validation_predictions.csv       # Output predictions
├── documentation.md                 # Detailed documentation
└── README.md                        # This file
```

---

## Model Performance

### Evaluation Metrics
- **ROC-AUC Score:** Measures model's ability to distinguish between classes
- **ROC Curve:** Visual representation of true positive vs false positive rates

### Performance Characteristics
- Handles class imbalance through balanced class weights
- Robust to outliers due to median imputation
- Captures non-linear relationships through ensemble methods
- Reduces overfitting through max_depth limitation

---

## Key Features

### Technical Highlights
1. **Comprehensive Data Preprocessing**
   - Systematic missing value handling
   - Feature engineering with domain knowledge
   - Multicollinearity detection and removal

2. **Advanced Feature Engineering**
   - Mathematical combinations (ratios, sums)
   - Polynomial feature interactions
   - Correlation-based feature selection

3. **Robust Model Training**
   - Ensemble learning with Random Forest
   - Hyperparameter optimization
   - Stratified sampling for balanced representation

4. **Production-Ready Pipeline**
   - Consistent preprocessing for train and validation
   - Feature alignment and error handling
   - Automated prediction generation

---

## Technical Stack

### Core Libraries
- **pandas:** Data manipulation and analysis
- **numpy:** Numerical computations
- **scikit-learn:** Machine learning algorithms and preprocessing
- **matplotlib & seaborn:** Data visualization
- **statsmodels:** Statistical analysis (VIF calculation)

### Key Algorithms
- **Random Forest Classifier:** Ensemble learning
- **SimpleImputer:** Missing value imputation
- **PolynomialFeatures:** Feature interaction generation
- **MinMaxScaler:** Feature normalization

---

## Results

### Output File: `validation_predictions.csv`

**Format:**
```csv
account_number,predicted_probability
12345,0.234
67890,0.789
...
```

- **predicted_probability:** Float between 0 and 1
  - Values closer to 1 indicate higher default risk
  - Values closer to 0 indicate lower default risk

### Business Application
- **High Risk (>0.7):** Flag for immediate review
- **Medium Risk (0.3-0.7):** Monitor closely
- **Low Risk (<0.3):** Standard processing

---

## Acknowledgments

- Convolvo-3.0: Pan IIT AI/ML Hackathon organizers
