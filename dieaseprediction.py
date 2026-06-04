#   DISEASE PREDICTION FROM MEDICAL DATA
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
import xgboost as xgb
import joblib

import warnings
warnings.filterwarnings('ignore')

print("✅ All libraries imported successfully!")

# We'll use the Pima Indians Diabetes Dataset
# It's available for free on a public URL
import urllib.request

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"

columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv(url, names=columns)

print("✅ Dataset loaded successfully!")
print("\n📐 Shape of dataset:")
print(f"   Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

print("\n👀 First 5 rows of data:")
print(df.head())

print("\n📊 Dataset Info (column types):")
print(df.info())

print("\n📈 Statistical Summary:")
print(df.describe())

print("\n🔍 Missing Values Check:")
print(df.isnull().sum())

print("\n🎯 Target Column Distribution:")
print(df['Outcome'].value_counts())
print(f"\n   No Diabetes (0): {df['Outcome'].value_counts()[0]} patients")
print(f"   Has Diabetes (1): {df['Outcome'].value_counts()[1]} patients")

print("\n🔧 Starting Data Preprocessing...")

zero_not_valid = ['Glucose', 'BloodPressure', 'SkinThickness',
                  'Insulin', 'BMI']

print("\n⚠️  Zero values found (hidden missing values):")
for col in zero_not_valid:
    zero_count = (df[col] == 0).sum()
    print(f"   {col}: {zero_count} zeros")

for col in zero_not_valid:
    df[col] = df[col].replace(0, df[col].median())

print("\n✅ Zeros replaced with median values!")

X = df.drop('Outcome', axis=1)   # All columns EXCEPT Outcome
y = df['Outcome']                 

print(f"\n📌 Features (X) shape: {X.shape}")
print(f"📌 Target  (y) shape:  {y.shape}")
print(f"\n   Feature columns: {list(X.columns)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\n✂️  Data Split:")
print(f"   Training set:  {X_train.shape[0]} samples (80%)")
print(f"   Testing set:   {X_test.shape[0]} samples  (20%)")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print("\n📏 Feature Scaling done (StandardScaler)!")
print("   All features now have mean=0 and std=1")

print("\n✅ Preprocessing Complete! Data is ready for ML models.")

print("\n🤖 Training Machine Learning Models...")
print("=" * 55)

print("\n📌 Model 1: Logistic Regression")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_acc  = accuracy_score(y_test, lr_pred)
print(f"   ✅ Training done! Accuracy: {lr_acc*100:.2f}%")

print("\n📌 Model 2: Random Forest")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc  = accuracy_score(y_test, rf_pred)
print(f"   ✅ Training done! Accuracy: {rf_acc*100:.2f}%")

print("\n📌 Model 3: Support Vector Machine (SVM)")
svm_model = SVC(kernel='rbf', probability=True, random_state=42)
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_acc  = accuracy_score(y_test, svm_pred)
print(f"   ✅ Training done! Accuracy: {svm_acc*100:.2f}%")

print("\n📌 Model 4: XGBoost")
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss',
    verbosity=0
)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_acc  = accuracy_score(y_test, xgb_pred)
print(f"   ✅ Training done! Accuracy: {xgb_acc*100:.2f}%")

print("\n" + "=" * 55)
print("📊 MODEL COMPARISON SUMMARY")
print("=" * 55)
print(f"{'Model':<30} {'Accuracy':>10}")
print("-" * 55)
print(f"{'Logistic Regression':<30} {lr_acc*100:>9.2f}%")
print(f"{'Random Forest':<30} {rf_acc*100:>9.2f}%")
print(f"{'Support Vector Machine':<30} {svm_acc*100:>9.2f}%")
print(f"{'XGBoost':<30} {xgb_acc*100:>9.2f}%")
print("=" * 55)

scores = {
    'Logistic Regression': lr_acc,
    'Random Forest':       rf_acc,
    'SVM':                 svm_acc,
    'XGBoost':             xgb_acc
}
best_model_name = max(scores, key=scores.get)
print(f"\n🏆 Best Model: {best_model_name} "
      f"({scores[best_model_name]*100:.2f}%)")

print("\n📊 Deep Evaluation of All Models...")

models_info = {
    'Logistic Regression': (lr_model, lr_pred),
    'Random Forest':       (rf_model, rf_pred),
    'SVM':                 (svm_model, svm_pred),
    'XGBoost':             (xgb_model, xgb_pred)
}

print("\n" + "="*55)
for name, (model, pred) in models_info.items():
    print(f"\n📌 {name}")
    print(classification_report(y_test, pred,
          target_names=['No Diabetes', 'Diabetes']))
    print("-"*55)

print("\n🎯 ROC-AUC Scores:")
for name, (model, pred) in models_info.items():
    proba = model.predict_proba(X_test)[:, 1]
    auc   = roc_auc_score(y_test, proba)
    print(f"   {name:<30} AUC: {auc:.4f}")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Confusion Matrices — All Models',
             fontsize=16, fontweight='bold', y=1.02)

model_names = list(models_info.keys())
preds_list  = [lr_pred, rf_pred, svm_pred, xgb_pred]
colors      = ['Blues', 'Greens', 'Oranges', 'Purples']

for idx, (ax, name, pred, color) in enumerate(
        zip(axes.flatten(), model_names, preds_list, colors)):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap=color, ax=ax,
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'],
                linewidths=0.5, linecolor='gray')
    ax.set_title(f'{name}', fontsize=12, fontweight='bold')
    ax.set_ylabel('Actual', fontsize=10)
    ax.set_xlabel('Predicted', fontsize=10)

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
print("\n✅ Confusion matrices saved as 'confusion_matrices.png'")
plt.show()

from sklearn.metrics import roc_curve

plt.figure(figsize=(10, 7))
plot_colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

for (name, (model, pred)), color in zip(models_info.items(),
                                         plot_colors):
    proba    = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc      = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, color=color, linewidth=2.5,
             label=f'{name} (AUC = {auc:.3f})')

plt.plot([0,1], [0,1], 'k--', linewidth=1.5, label='Random Guess')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves — All Models', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
print("✅ ROC curves saved as 'roc_curves.png'")
plt.show()

feature_names = ['Pregnancies', 'Glucose', 'BloodPressure',
                 'SkinThickness', 'Insulin', 'BMI',
                 'DiabetesPedigreeFunction', 'Age']

importances = rf_model.feature_importances_
indices     = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
bars = plt.bar(range(len(feature_names)),
               importances[indices],
               color=['#E53935','#1E88E5','#43A047','#FB8C00',
                      '#8E24AA','#00ACC1','#F4511E','#6D4C41'],
               edgecolor='white', linewidth=0.5)

plt.xticks(range(len(feature_names)),
           [feature_names[i] for i in indices],
           rotation=35, ha='right', fontsize=10)
plt.ylabel('Importance Score', fontsize=12)
plt.title('Feature Importance — Random Forest\n'
          '(Which medical factor matters most?)',
          fontsize=13, fontweight='bold')
plt.grid(axis='y', alpha=0.3)

for bar, imp in zip(bars, importances[indices]):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.002,
             f'{imp:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
print("✅ Feature importance saved as 'feature_importance.png'")
plt.show()

model_names_list = ['Logistic\nRegression', 'Random\nForest',
                    'SVM', 'XGBoost']
accuracies = [lr_acc*100, rf_acc*100, svm_acc*100, xgb_acc*100]
bar_colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

plt.figure(figsize=(9, 6))
bars = plt.bar(model_names_list, accuracies,
               color=bar_colors, edgecolor='white',
               linewidth=0.5, width=0.5)

for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.3,
             f'{acc:.2f}%', ha='center',
             va='bottom', fontsize=11, fontweight='bold')

plt.ylim(60, 90)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.title('Model Accuracy Comparison',
          fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Model comparison saved as 'model_comparison.png'")
plt.show()

print("\n🎉 All visualizations complete!")

print("\n💾 Saving the Best Model...")

best_model = svm_model

joblib.dump(best_model, 'diabetes_model.pkl')
joblib.dump(scaler,     'scaler.pkl')

print("✅ Model saved  → diabetes_model.pkl")
print("✅ Scaler saved → scaler.pkl")

print("\n📂 Loading saved model...")
loaded_model  = joblib.load('diabetes_model.pkl')
loaded_scaler = joblib.load('scaler.pkl')
print("✅ Model loaded successfully!")

print("\n" + "="*55)
print("🏥 NEW PATIENT PREDICTION")
print("="*55)


new_patient = np.array([[2, 138, 62, 35, 0, 33.6, 0.127, 47]])

print("\n📋 Patient Medical Data:")
print(f"   Pregnancies:              2")
print(f"   Glucose Level:            138  (normal: 70-99)")
print(f"   Blood Pressure:           62   (normal: 60-80)")
print(f"   Skin Thickness:           35   (normal: 10-40)")
print(f"   Insulin:                  0    (fasting)")
print(f"   BMI:                      33.6 (overweight: >30)")
print(f"   Diabetes Pedigree Func:   0.127")
print(f"   Age:                      47")

# Scale the new patient data using the saved scaler
new_patient_scaled = loaded_scaler.transform(new_patient)

# Make prediction
prediction      = loaded_model.predict(new_patient_scaled)
probability     = loaded_model.predict_proba(new_patient_scaled)

prob_no_diabetes = probability[0][0] * 100
prob_diabetes    = probability[0][1] * 100

print("\n" + "="*55)
print("🔬 PREDICTION RESULT")
print("="*55)
print(f"\n   Probability - No Diabetes : {prob_no_diabetes:.1f}%")
print(f"   Probability - Diabetes    : {prob_diabetes:.1f}%")
print()

if prediction[0] == 1:
    print("   🔴 RESULT: HIGH RISK OF DIABETES")
    print("   ⚠️  Recommendation: Consult a doctor immediately.")
    print("       Monitor glucose levels regularly.")
    print("       Consider lifestyle changes.")
else:
    print("   🟢 RESULT: LOW RISK OF DIABETES")
    print("   ✅ Recommendation: Maintain healthy lifestyle.")
    print("       Regular checkups advised.")

print("\n" + "="*55)

print("\n👥 BATCH PREDICTION — Multiple Patients")
print("="*55)

patients = np.array([
    [6, 148, 72, 35, 0,    33.6, 0.627, 50],   # High risk
    [1,  85, 66, 29, 0,    26.6, 0.351, 31],   # Low risk
    [8, 183, 64,  0, 0,    23.3, 0.672, 32],   # High risk
    [1,  89, 66, 23, 94,   28.1, 0.167, 21],   # Low risk
    [5, 166, 72, 19, 175,  25.8, 0.587, 51],   # High risk
])

patients_scaled = loaded_scaler.transform(patients)
batch_preds     = loaded_model.predict(patients_scaled)
batch_probs     = loaded_model.predict_proba(patients_scaled)

print(f"\n{'Patient':<10} {'Glucose':<10} {'BMI':<8} "
      f"{'Age':<6} {'Risk %':<10} {'Result'}")
print("-"*55)

for i, (patient, pred, prob) in enumerate(
        zip(patients, batch_preds, batch_probs)):
    risk     = prob[1] * 100
    result   = "🔴 HIGH RISK" if pred == 1 else "🟢 LOW RISK"
    glucose  = patient[1]
    bmi      = patient[5]
    age      = patient[7]
    print(f"Patient {i+1:<3} {glucose:<10.0f} {bmi:<8.1f} "
          f"{age:<6.0f} {risk:<10.1f} {result}")

print("\n" + "="*55)
print("\n🎉 PROJECT COMPLETE!")
print("="*55)
print(" Files created:")
print("   ✅ disease_prediction.py    — Main source code")
print("   ✅ diabetes_model.pkl       — Saved ML model")
print("   ✅ scaler.pkl               — Saved data scaler")
print("   ✅ confusion_matrices.png   — Evaluation charts")
print("   ✅ roc_curves.png           — ROC curves")
print("   ✅ feature_importance.png   — Feature analysis")
print("   ✅ model_comparison.png     — Model comparison")
print("   ✅ requirements.txt         — Dependencies")
print("\n🚀 Ready to upload to GitHub!")