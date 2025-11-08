# AI for Disaster Response and Relief
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
from datetime import datetime

# Load disaster data
print("="*70)
print("AI DISASTER RESPONSE AND RELIEF SYSTEM")
print("="*70)

# Read the disaster dataset
data = pd.read_csv('us_disasters_m5.csv')
print(f"\n✓ Dataset loaded: {data.shape[0]} disaster records")
print(f"✓ Features: {data.shape[1]} columns")

# Display basic information
print("\nFirst 5 disaster records:")
print(data.head())

print("\n" + "="*70)
print("DATASET ANALYSIS")
print("="*70)

# Analyze incident types
print("\nDisaster Types Distribution:")
incident_counts = data['incident_type'].value_counts()
print(incident_counts)

# Analyze states
print(f"\nStates affected: {data['state'].nunique()}")
print(f"Most affected states:")
print(data['state'].value_counts().head(10))

# Analyze program declarations
print("\nProgram Declarations:")
print(f"Individual Assistance (IA): {data['ia_program_declared'].sum()} declarations")
print(f"Public Assistance (PA): {data['pa_program_declared'].sum()} declarations")
print(f"Hazard Mitigation (HM): {data['hm_program_declared'].sum()} declarations")

# Feature Engineering
print("\n" + "="*70)
print("FEATURE ENGINEERING FOR ML")
print("="*70)

# Convert dates to datetime
data['declaration_date'] = pd.to_datetime(data['declaration_date'])
data['incident_begin_date'] = pd.to_datetime(data['incident_begin_date'])

# Extract temporal features
data['year'] = data['declaration_date'].dt.year
data['month'] = data['declaration_date'].dt.month
data['day_of_week'] = data['declaration_date'].dt.dayofweek
data['quarter'] = data['declaration_date'].dt.quarter

# Calculate response time (hours between incident and declaration)
['response_time_hours'] = (data['declaration_date'] - data['incident_begin_date']).dt.total_seconds() / 3600

# Handle missing response times
data['response_time_hours'].fillna(data['response_time_hours'].median(), inplace=True)

# Count of programs declared (severity indicator)
data['total_programs'] = (data['ih_program_declared'] +
                          data['ia_program_declared'] +
                          data['pa_program_declared'] +
                          data['hm_program_declared'])

# Create disaster severity level
data['severity_level'] = pd.cut(data['total_programs'],
                                bins=[0, 1, 2, 4],
                                labels=['Low', 'Medium', 'High'])

print("✓ Temporal features extracted")
print("✓ Response time calculated")
print("✓ Severity indicators created")

# Encode categorical variables
le_state = LabelEncoder()
le_incident = LabelEncoder()
le_declaration = LabelEncoder()

data['state_encoded'] = le_state.fit_transform(data['state'])
data['incident_type_encoded'] = le_incident.fit_transform(data['incident_type'])
data['declaration_type_encoded'] = le_declaration.fit_transform(data['declaration_type'])

print("\n✓ Categorical variables encoded")

# Visualization 1: Disaster Types Over Time
plt.figure(figsize=(15, 6))
disaster_by_year = data.groupby(['year', 'incident_type']).size().unstack(fill_value=0)
disaster_by_year.plot(kind='bar', stacked=True, figsize=(15, 6), colormap='Set3')
plt.title('Disaster Types Distribution Over Years', fontsize=16, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Number of Disasters', fontsize=12)
plt.legend(title='Incident Type', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('disaster_timeline.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 2: Program Declaration Patterns
plt.figure(figsize=(12, 6))
programs = ['ia_program_declared', 'pa_program_declared', 'hm_program_declared']
program_data = data[programs].sum()
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
plt.bar(range(len(programs)), program_data, color=colors, edgecolor='black', linewidth=2)
plt.title('Relief Program Declarations', fontsize=16, fontweight='bold')
plt.ylabel('Number of Declarations', fontsize=12)
plt.xticks(range(len(programs)), ['Individual\nAssistance', 'Public\nAssistance', 'Hazard\nMitigation'])
for i, v in enumerate(program_data):
    plt.text(i, v + 50, str(int(v)), ha='center', fontweight='bold', fontsize=12)
plt.tight_layout()
plt.savefig('program_declarations.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 3: State Risk Map
plt.figure(figsize=(12, 8))
state_risk = data.groupby('state').agg({
    'disaster_number': 'count',
    'total_programs': 'mean'
}).sort_values('disaster_number', ascending=False).head(15)

fig, ax1 = plt.subplots(figsize=(14, 7))
x = np.arange(len(state_risk))
ax1.bar(x, state_risk['disaster_number'], color='coral', alpha=0.7, label='Disaster Count')
ax1.set_xlabel('State', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Disasters', fontsize=12, fontweight='bold', color='coral')
ax1.tick_params(axis='y', labelcolor='coral')
ax1.set_xticks(x)
ax1.set_xticklabels(state_risk.index, rotation=45)

ax2 = ax1.twinx()
ax2.plot(x, state_risk['total_programs'], color='darkblue', marker='o',
         linewidth=3, markersize=8, label='Avg Programs')
ax2.set_ylabel('Average Programs Declared', fontsize=12, fontweight='bold', color='darkblue')
ax2.tick_params(axis='y', labelcolor='darkblue')

plt.title('Top 15 High-Risk States: Disaster Frequency & Response Level',
          fontsize=16, fontweight='bold', pad=20)
fig.tight_layout()
plt.savefig('state_risk_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 4: Monthly Disaster Patterns
plt.figure(figsize=(12, 6))
monthly_disasters = data.groupby('month').size()
months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
plt.plot(range(1, 13), monthly_disasters, marker='o', linewidth=3, markersize=10, color='darkred')
plt.fill_between(range(1, 13), monthly_disasters, alpha=0.3, color='red')
plt.title('Seasonal Disaster Patterns', fontsize=16, fontweight='bold')
plt.xlabel('Month', fontsize=12)
plt.ylabel('Number of Disasters', fontsize=12)
plt.xticks(range(1, 13), months)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('seasonal_patterns.png', dpi=300, bbox_inches='tight')
plt.show()

# Machine Learning: Random Forest for Disaster Response
print("\n" + "="*70)
print("RANDOM FOREST MODEL: PREDICTING RELIEF PROGRAM REQUIREMENTS")
print("="*70)

# Prepare features for prediction
feature_cols = ['state_encoded', 'incident_type_encoded', 'declaration_type_encoded',
                'year', 'month', 'day_of_week', 'quarter', 'response_time_hours']

X = data[feature_cols].copy()
X = X.fillna(X.median())

# Target: Predict if Public Assistance will be needed (most critical program)
y = data['pa_program_declared'].values

print(f"\nFeatures shape: {X.shape}")
print(f"Target distribution:")
print(f"  PA Required: {y.sum()} cases ({y.sum()/len(y)*100:.1f}%)")
print(f"  PA Not Required: {len(y) - y.sum()} cases ({(len(y)-y.sum())/len(y)*100:.1f}%)")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42, stratify=y
)

print(f"\n✓ Training set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
print(f"✓ Testing set: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")

# Build Random Forest Model
print("\n" + "-"*70)
print("TRAINING RANDOM FOREST CLASSIFIER")
print("-"*70)

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("Training model...")
rf_model.fit(X_train, y_train)
print("✓ Model training complete!")

# Make predictions
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)

# Calculate accuracies
train_accuracy = accuracy_score(y_train, y_pred_train)
test_accuracy = accuracy_score(y_test, y_pred_test)

print(f"\nModel Performance:")
print(f"  Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.1f}%)")
print(f"  Testing Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.1f}%)")
print(f"  Generalization Gap: {(train_accuracy - test_accuracy)*100:.1f}%")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n" + "-"*70)
print("FEATURE IMPORTANCE ANALYSIS")
print("-"*70)
for idx, row in feature_importance.iterrows():
    bar = '█' * int(row['importance'] * 100)
    print(f"{row['feature']:25s}: {bar} {row['importance']:.4f}")

# Classification Report
print("\n" + "="*70)
print("DETAILED CLASSIFICATION REPORT")
print("="*70)
print(classification_report(y_test, y_pred_test,
                          target_names=['No PA Required', 'PA Required'],
                          digits=4))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_test)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='RdYlGn', cbar=True,
           xticklabels=['No PA', 'PA Required'],
           yticklabels=['No PA', 'PA Required'],
           annot_kws={'size': 16, 'weight': 'bold'})
plt.title('Confusion Matrix - Random Forest\nPublic Assistance Prediction',
         fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Predicted', fontsize=12, fontweight='bold')
plt.ylabel('Actual', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix_disaster.png', dpi=300, bbox_inches='tight')
plt.show()

# Feature Importance Visualization
plt.figure(figsize=(12, 7))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_importance)))
plt.barh(feature_importance['feature'], feature_importance['importance'],
         color=colors, edgecolor='black', linewidth=1.5)
plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
plt.title('Feature Importance for Disaster Response Prediction',
         fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# ROC Curve would go here if needed
from sklearn.metrics import roc_curve, roc_auc_score

y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = roc_auc_score(y_test, y_pred_proba)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkblue', linewidth=3, label=f'ROC Curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='red', linestyle='--', linewidth=2, label='Random Guess')
plt.fill_between(fpr, tpr, alpha=0.2, color='blue')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title('ROC Curve - Disaster Response Model', fontsize=16, fontweight='bold')
plt.legend(loc="lower right", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# Disaster Risk Prediction Function
def predict_disaster_response(state, incident_type, declaration_type,
                              year, month, day_of_week, quarter, response_time):
    """
    Predict if Public Assistance will be required for a disaster
    """
    # Encode inputs
    state_enc = le_state.transform([state])[0] if state in le_state.classes_ else 0
    incident_enc = le_incident.transform([incident_type])[0] if incident_type in le_incident.classes_ else 0
    decl_enc = le_declaration.transform([declaration_type])[0] if declaration_type in le_declaration.classes_ else 0

    # Create feature array
    features = np.array([[state_enc, incident_enc, decl_enc, year, month,
                         day_of_week, quarter, response_time]])
    features_scaled = scaler.transform(features)

    # Predict
    prediction = rf_model.predict(features_scaled)[0]
    probability = rf_model.predict_proba(features_scaled)[0]

    return prediction, probability

# Example Prediction
print("\n" + "="*70)
print("EXAMPLE DISASTER RESPONSE PREDICTION")
print("="*70)

example_state = data['state'].iloc[0]
example_incident = data['incident_type'].iloc[0]
example_decl = data['declaration_type'].iloc[0]

prediction, probability = predict_disaster_response(
    state=example_state,
    incident_type=example_incident,
    declaration_type=example_decl,
    year=2024,
    month=6,
    day_of_week=2,
    quarter=2,
    response_time=48
)

print(f"\nScenario:")
print(f"  State: {example_state}")
print(f"  Incident Type: {example_incident}")
print(f"  Declaration Type: {example_decl}")
print(f"  Response Time: 48 hours")
print(f"\nPrediction:")
print(f"  Public Assistance Required: {'YES' if prediction == 1 else 'NO'}")
print(f"  Confidence: {probability[1]*100:.1f}% (PA) | {probability[0]*100:.1f}% (No PA)")

# Summary Statistics
print("\n" + "="*70)
print("DISASTER RESPONSE SYSTEM SUMMARY")
print("="*70)
print(f"✓ Total disasters analyzed: {len(data):,}")
print(f"✓ Disaster types covered: {data['incident_type'].nunique()}")
print(f"✓ States monitored: {data['state'].nunique()}")
print(f"✓ Time period: {data['year'].min()} - {data['year'].max()}")
print(f"✓ ML Model: Random Forest Classifier")
print(f"✓ Model Accuracy: {test_accuracy*100:.1f}%")
print(f"✓ AUC Score: {roc_auc:.3f}")
print(f"✓ Average response time: {data['response_time_hours'].mean():.1f} hours")
print(f"✓ Most common disaster: {data['incident_type'].mode()[0]}")
print(f"✓ Highest risk state: {data['state'].value_counts().index[0]}")
print("\n✓ System ready for real-time disaster response prediction!")
print("="*70)