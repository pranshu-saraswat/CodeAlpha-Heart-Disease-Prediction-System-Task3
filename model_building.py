import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import joblib
from sklearn.metrics import accuracy_score

# 1. Load the data
# Define the column names
column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
# Load the dataset. The 'na_values' argument handles missing values represented by '?'
df = pd.read_csv('heart_disease.csv', header=None, names=column_names, na_values='?')

print("Initial 5 rows of the DataFrame:")
print(df.head())

# 2. Data Preprocessing
print("\nMissing values in each column before imputation:")
print(df.isnull().sum())

# Impute the missing values in 'ca' and 'thal' with the mode of the respective columns
for column in ['ca', 'thal']:
    df[column] = df[column].fillna(df[column].mode()[0])

# Verify that the missing values are gone
print("\nAfter imputation, missing values in each column:")
print(df.isnull().sum())

# 3. Prepare the target variable
# Convert the target column to a binary format (0 for no disease, 1 for disease)
df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

# Check the distribution of the target variable
print("\nDistribution of the target variable:")
print(df['target'].value_counts())

# 4. Data Visualization
# Get the correlation matrix
corr_matrix = df.corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Features')
plt.show()

# 5. Prepare the data for machine learning
# Separate features (X) and target (y)
X = df.drop('target', axis=1)  # All columns except 'target'
y = df['target']  # The 'target' column

# Split the data into 80% training and 20% testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Print the shapes of the new datasets to confirm the split worked
print("\nShape of X_train:", X_train.shape)
print("Shape of X_test:", X_test.shape)

# 6. Model Training & Evaluation
print("\n--- Model Training & Evaluation ---")

# Train a Logistic Regression model
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
y_pred_log_reg = log_reg.predict(X_test)
accuracy_log_reg = accuracy_score(y_test, y_pred_log_reg)
print(f"Logistic Regression Accuracy: {accuracy_log_reg:.2f}")

# Train a Support Vector Machine (SVM) model
svc_model = SVC(kernel='linear')
svc_model.fit(X_train, y_train)
y_pred_svc = svc_model.predict(X_test)
accuracy_svc = accuracy_score(y_test, y_pred_svc)
print(f"Support Vector Machine (SVM) Accuracy: {accuracy_svc:.2f}")

# Train a Random Forest model
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"Random Forest Accuracy: {accuracy_rf:.2f}")

# Train an XGBoost model
xgb_model = xgb.XGBClassifier(random_state=42)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
print(f"XGBoost Accuracy: {accuracy_xgb:.2f}")

# 7. Finalize and save the best model
# Choose the best-performing model (e.g., Random Forest)
best_model = xgb_model
# Save the best model to a file
joblib.dump(best_model, 'heart_disease_model.pkl')

print("\nBest model saved to 'heart_disease_model.pkl'")