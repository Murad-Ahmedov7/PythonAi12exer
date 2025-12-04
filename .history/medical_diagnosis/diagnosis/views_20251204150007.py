from django.shortcuts import render

# Create your views here.
from django.shortcuts import render
from .forms import HealthForm
import pickle
import pandas as pd
import shap
import plotly.graph_objects as go

# Modeli yüklə
with open('ml_models/xgb_model.pkl', 'rb') as f:
    xgb_model = pickle.load(f)

def health_form(request):
    if request.method == 'POST':
        form = HealthForm(request.POST)
        if form.is_valid():
            data = form.cleaned_data
            # DataFrame şəklinə gətir
            df = pd.DataFrame([{
                'Age': data['age'],
                'BMI': data['bmi'],
                'GlucoseLevel': data['glucose'],
                'BloodPressure': data['blood_pressure'],
                'FamilyHistory': int(data['family_history']),
                'ExerciseLevel': {'Low':0,'Medium':1,'High':2}[data['exercise_level']]
            }])
            # Proqnoz
            prob = xgb_model.predict_proba(df)[0][1] * 100
            prob = round(prob, 2)
            return render(request, 'diagnosis/result.html', {'prob': prob})
    else:
        form = HealthForm()
    return render(request, 'diagnosis/form.html', {'form': form})
