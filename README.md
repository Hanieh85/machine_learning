# 📊 Predicting Bank Customer Subscription Using Supervised Machine Learning
### 📈 A Classification Approach Using the Bank Marketing Dataset

---

## 📌 Project Overview
This project aims to predict whether a bank customer will subscribe to a **term deposit** using supervised machine learning techniques.  
The analysis focuses on building classification models while addressing real-world challenges such as **class imbalance**, **data leakage**, and **misleading evaluation metrics**.

Dataset used: **Bank Marketing Dataset** from the UCI Machine Learning Repository.

---

## 📂 Dataset Description

The dataset contains customer information collected during direct marketing campaigns.

### Customer Demographics
- Age
- Job
- Marital status
- Education

### Financial Information
- Account balance
- Housing loan
- Personal loan
- Default status

### Contact & Campaign Information
- Contact communication type
- Month and day of contact
- Number of contacts during the campaign
- Number of previous contacts

### Target Variable
- `y`: Subscription to a term deposit  
  - `1` → Yes  
  - `0` → No  

---

## 📊 Exploratory Data Analysis (EDA)

### Summary Statistics (Numerical Features)

| Feature | Mean | Median | Mode |
|------|------|--------|------|
| Age | 40.78 | 39.0 | 32 |
| Education* | 1.14 | 1.0 | 1 |
| Balance | 1355.22 | 443.0 | 0 |
| Day | 15.80 | 16.0 | 20 |
| Campaign | 2.76 | 2.0 | 1 |
| Previous | 0.58 | 0.0 | 0 |
| Pdays_contacted | 0.18 | 0.0 | 0 |

\*Education encoded as:  
`0 = primary`, `1 = secondary`, `2 = tertiary`

---

### 🔍 Key Insights
- **Age**: Mean and median are close, indicating an approximately normal distribution.
- **Education**: Majority of customers have secondary education.
- **Balance**: Strong right-skewed distribution with significant outliers.
- **Campaign-related features**: Most customers were contacted only a few times.

---

## ⚠️ Baseline Model (Majority Class)

The target variable is highly imbalanced:

- No subscription (0): **88.38%**
- Subscription (1): **11.62%**

**Baseline accuracy: 88.28%**

This demonstrates that **accuracy alone is misleading**, as a model can achieve high accuracy by predicting only the majority class.

---

## 🧠 Modeling Workflow

### Data Preparation
- Train–Test Split: **75% training / 25% testing**
- Feature Scaling Strategy:
  - **StandardScaler** → features without strong outliers
  - **RobustScaler** → features with heavy outliers  
    (`balance`, `campaign`, `previous`)

### Models Trained
- Logistic Regression
- Support Vector Classifier (SVC)
- K-Nearest Neighbors (KNN)
- Random Forest

---

## 📈 Model Performance Comparison

### Logistic Regression
- Accuracy: **0.760**
- Precision: **0.273**
- Recall: **0.629**
- F1-score: **0.380**
- ROC AUC: **0.775**

### Random Forest
- Accuracy: **0.896**
- Precision: **0.697**
- Recall: **0.198**
- F1-score: **0.308**
- ROC AUC: **0.802**

### Support Vector Classifier (SVC)
- Accuracy: **0.884**
- Precision: **0.567**
- Recall: **0.027**
- F1-score: **0.051**
- ROC AUC: **0.717**

### K-Nearest Neighbors (KNN)
- Accuracy: **0.887**
- Precision: **0.577**
- Recall: **0.128**
- F1-score: **0.209**
- ROC AUC: **0.722**

---

## 🏆 Model Evaluation Summary
- All models achieve accuracy close to the baseline, confirming that **accuracy is not a reliable metric** for this dataset.
- **Random Forest**, **SVC**, and **KNN** fail to identify most actual subscribers.
- **Logistic Regression** performs best overall:
  - Highest **Recall (0.63)** → captures the most true subscribers.
  - Highest **F1-score (0.38)** → best balance between precision and recall.
- Random Forest achieves the highest precision and ROC AUC but misses over **80%** of subscribers.

**Logistic Regression is the most suitable model for this problem.**

---

## 💡 Practical Impact
- Identifies customers more likely to subscribe to a term deposit.
- Reduces wasted telemarketing calls.
- Improves marketing campaign efficiency.
- Supports data-driven decision-making.
- Outperforms the baseline.

---

## 🚧 Challenges & Key Learnings

### 1. Class Imbalance
- Only **11.6%** of customers subscribed.
- Accuracy alone did not reflect true model performance.

### 2. Data Leakage
- The `duration` feature had the strongest correlation with the target (~39%).
- It was removed because it is only known **after** the call.
- Removing it reduced performance but ensured ethical modeling.

### 3. Metric Selection
- Learned the importance of **Recall, F1-score, and ROC AUC** for imbalanced datasets.

---

## 🔮 Future Improvements
- Apply oversampling or undersampling techniques (e.g., SMOTE).
- Use class-weighted models.
- Hyperparameter tuning.
- Cost-sensitive learning based on campaign impact.

---

## 🛠️ Tools & Libraries
- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

---

## 📚 References
- UCI Machine Learning Repository – Bank Marketing Dataset
