from django import forms

class HealthForm(forms.Form):
    age = forms.IntegerField(label="Yaş")
    bmi = forms.FloatField(label="BMI")
    glucose = forms.FloatField(label="Glucose Level")
    blood_pressure = forms.FloatField(label="Blood Pressure")
    family_history = forms.ChoiceField(choices=[(1,'Bəli'),(0,'Xeyr')], label="Ailə Tarixi")
    exercise_level = forms.ChoiceField(choices=[('Low','Az'),('Medium','Orta'),('High','Çox')], label="Fiziki Aktivlik")
