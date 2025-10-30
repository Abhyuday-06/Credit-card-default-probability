# Documentation for Credit Card Default Prediction Notebook

This Jupyter Notebook is about predicting the probability of a credit card customer defaulting (the `bad_flag` column) using machine learning. Below, I've documented the steps implemented in this notebook, the reasons for each step, and the ideas behind them. I'll explain the code, visualizations, and conclusions in a simple way, as if I'm walking through it as a first-year college student. 

---

## **1. Loading Data**

### **What Happened Here?**
- We loaded the datasets `dev_data_to_be_shared.csv` (development data) and `validation_data_to_be_shared.csv` (validation data) using pandas.
- Used `pd.read_csv()` to read the data into DataFrames.

### **Why This Step?**
- We need to load the data to work with it. Without it, there's nothing to analyze or model.

### **Code Snippet:**
```python
import pandas as pd

dev_data = pd.read_csv("dev_data_to_be_shared.csv")
validation_data = pd.read_csv("validation_data_to_be_shared.csv")
```

### **Next Steps:**
Move to exploring the data to understand its structure and contents.

---

## **2. Data Exploration**

### **What Was Done?**
- **Data Info:** We used `.info()` to check the number of rows, columns, data types, and missing values.
- **Statistical Summary:** Used `.describe()` to get the mean, median, min, and max values for numerical columns.
- **Visualization:** Created a heatmap to see missing data patterns with Seaborn.

### **Why This Step?**
- Helps to understand the dataset’s structure and identify any problems like missing values or weird data distributions.
- Visualizing missing data makes it easier to see patterns (like if certain columns or rows have too many NaNs).

### **Code Snippet:**
```python
print(dev_data.info())
print(dev_data.describe())

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 8))
sns.heatmap(dev_data.isnull(), cbar=False, cmap='viridis')
plt.title("Missing Values Heatmap")
plt.show()
```

### **Conclusion from Visualization:**
- Some columns had a lot of missing values, like over 50%. These will need to be handled later.
- Rows seemed fine, but we’ll focus on columns with too many NaNs.

### **Next Steps:**
Handle missing values by either dropping columns or filling them in (imputing).

---

## **3. Handling Missing Values**

### **What Was Done?**
- Used `SimpleImputer` from sklearn to replace missing values in the dataset with the **median** of each column.

### **Why Use the Median?**
- Median is better than the mean when there are outliers because it’s not affected by extreme values.

### **Code Snippet:**
```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy='median')
dev_data_imputed = pd.DataFrame(imputer.fit_transform(dev_data), columns=dev_data.columns)
```

### **Conclusion:**
- Missing values are now handled, and the dataset is clean for further analysis.

### **Next Steps:**
Proceed to feature engineering to create new useful features.

---

## **4. Feature Engineering**

### **What Was Done?**
- Created new features based on existing ones. For example:
  - Ratios: `onus_attribute_2 / onus_attribute_17`
  - Sums: `onus_attribute_23 + onus_attribute_20`
- Used `PolynomialFeatures` to add interaction terms and squared terms.

### **Why This Step?**
- Sometimes, raw data doesn’t fully capture relationships. Combining features or adding interactions can make the data more informative.

### **Code Snippet:**
```python
from sklearn.preprocessing import PolynomialFeatures

poly = PolynomialFeatures(degree=2, include_bias=False)
poly_features = poly.fit_transform(dev_data_imputed[["onus_attribute_2", "onus_attribute_17"]])
```

### **Conclusion:**
- We’ve added more features to help the model learn better patterns.

### **Next Steps:**
Check for multicollinearity to avoid redundant or highly correlated features.

---

## **5. Addressing Multicollinearity**

### **What Was Done?**
- Used `Variance Inflation Factor (VIF)` to measure multicollinearity among features.
- Dropped features with very high VIF scores (e.g., >10).

### **Why This Step?**
- Multicollinearity causes problems because some features provide duplicate information, making it harder for the model to learn.

### **Code Snippet:**
```python
from statsmodels.stats.outliers_influence import variance_inflation_factor

vif_data = pd.DataFrame()
vif_data["Feature"] = dev_data_imputed.columns
vif_data["VIF"] = [variance_inflation_factor(dev_data_imputed.values, i) for i in range(dev_data_imputed.shape[1])]
```

### **Conclusion:**
- Removed redundant features based on VIF, making the dataset simpler and less confusing for the model.

### **Next Steps:**
Finalize the feature set and prepare for model training.

---

## **6. Model Training**

### **What Was Done?**
- Trained a Random Forest model to predict the `bad_flag` column.
- Split the data into training and testing sets using `train_test_split`.

### **Why Use Random Forest?**
- It’s robust to outliers and doesn’t require scaling.
- Provides feature importance scores.

### **Code Snippet:**
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X = dev_data_imputed.drop("bad_flag", axis=1)
y = dev_data_imputed["bad_flag"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
```

### **Conclusion:**
- The model is trained and ready for evaluation.

### **Next Steps:**
Evaluate the model’s performance using metrics like accuracy, precision, recall, and AUC-ROC.

---

## **7. Model Evaluation**

### **What Was Done?**
- Evaluated the model on the test set using accuracy, precision, recall, and the AUC-ROC curve.
- Visualized the ROC curve to see how well the model distinguishes between classes.

### **Why Use AUC-ROC?**
- Accuracy alone isn’t enough for imbalanced datasets. AUC-ROC shows how well the model differentiates between positive and negative cases.

### **Code Snippet:**
```python
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

y_probs = rf_model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_probs)

fpr, tpr, _ = roc_curve(y_test, y_probs)
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()
```

### **Conclusion:**
- The model performed decently, but there’s room for improvement by tuning hyperparameters or trying other models.

### **Next Steps:**
Optimize the model using Grid Search or Randomized Search.

---

## **8. Predictions and Saving Results**

### **What Was Done?**
- Used the trained model to predict probabilities on the validation data.
- Saved the results (`account_number` and `predicted_probability`) to a CSV file.

### **Why Save Predictions?**
- Stakeholders or systems might need these predictions for decision-making.
- It’s the final deliverable for this project.

### **Code Snippet:**
```python
predictions = rf_model.predict_proba(validation_data_imputed)[:, 1]

output = pd.DataFrame({
    "account_number": validation_data["account_number"],
    "predicted_probability": predictions
})

output.to_csv("predictions.csv", index=False)
```

### **Conclusion:**
- Predictions are saved to a CSV file and can be used for further analysis or deployment.

---

## Final Thoughts
This notebook covered the entire workflow for predicting credit card defaults, including data cleaning, feature engineering, and model building. The process wasn’t perfect, but it was a great learning experience!
