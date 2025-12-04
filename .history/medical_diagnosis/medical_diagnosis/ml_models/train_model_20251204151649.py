import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import pickle
import os

# Dataseti oxu
df = pd.read_excel("health_risk_dataset.xlsx")

# Categorical dəyişənləri kodla
le = LabelEncoder()
df['ExerciseLevel'] = le.fit_transform(df['ExerciseLevel'])

# Feature & target
X = df[['Age', 'BMI', 'GlucoseLevel', 'BloodPressure', 'FamilyHistory', 'ExerciseLevel']]
y = df['Outcome']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# XGBoost Modeli
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# Faylı saxla
os.makedirs("ml_models", exist_ok=True)

with open("ml_models/xgb_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n🔥 Model uğurla öyrədildi və 'ml_models/xgb_model.pkl' yaradıldı!")
