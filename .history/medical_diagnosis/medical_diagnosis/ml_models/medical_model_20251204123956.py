_import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import matplotlib.pyplot as plt
import shap
import pickle

# Dataseti oxu
df = pd.read_excel("health_risk_dataset.xlsx")

# Kategorik dəyişənləri kodla
le = LabelEncoder()
df['ExerciseLevel'] = le.fit_transform(df['ExerciseLevel'])

# Feature & Target
X = df[['Age', 'BMI', 'GlucoseLevel', 'BloodPressure', 'FamilyHistory', 'ExerciseLevel']]
y = df['Outcome']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1️⃣ Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# 2️⃣ Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# 3️⃣ XGBoost
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_train, y_train)

# Model comparison metrics
models = {'DecisionTree': dt, 'RandomForest': rf, 'XGBoost': xgb_model}
metrics = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    auc = roc_auc_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    metrics[name] = {'AUC': auc, 'ConfusionMatrix': cm}

# Feature importance XGBoost
importances = xgb_model.feature_importances_

# SHAP explainer
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# Modeli saxla
with open('ml_models/xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)
