import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

try:
    url = "https://public.tableau.com/app/sample-data/TB_Burden_Country.csv"
    df = pd.read_csv(url)
except:
    url = "https://public.tableau.com/app/sample-data/IHME_GBD_2010_MORTALITY_AGE_SPECIFIC_BY_COUNTRY_1970_2010.csv"
    df = pd.read_csv(url)

df = df.dropna(thresh=len(df.columns)//2)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

target_col = num_cols[0]
df['health_risk'] = (df[target_col] > df[target_col].median()).astype(int)

feature_cols = [c for c in num_cols[1:6] if c != target_col and df[c].notna().sum() > len(df) * 0.7]
if len(feature_cols) < 3:
    for col in cat_cols[:2]:
        if df[col].nunique() < 20:
            df[f'{col}_enc'] = LabelEncoder().fit_transform(df[col].fillna('Unknown'))
            feature_cols.append(f'{col}_enc')

df = df.dropna(subset=feature_cols + ['health_risk'])
X, y = df[feature_cols], df['health_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000, random_state=42)
log_model.fit(X_train_scaled, y_train)
log_preds = log_model.predict(X_test_scaled)
log_probs = log_model.predict_proba(X_test_scaled)[:, 1]

tree_model = DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)
tree_model.fit(X_train, y_train)
tree_preds = tree_model.predict(X_test)
tree_probs = tree_model.predict_proba(X_test)[:, 1]

nn_model = keras.Sequential([
    layers.Dense(16, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    layers.Dropout(0.2),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])
nn_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = nn_model.fit(X_train_scaled, y_train, validation_split=0.25, epochs=100, batch_size=16, verbose=0)
nn_probs = nn_model.predict(X_test_scaled, verbose=0).flatten()
nn_preds = (nn_probs > 0.5).astype(int)

results = pd.DataFrame({
    "Algorithm": ["Logistic Regression", "Decision Tree", "Neural Network"],
    "Accuracy": [
        accuracy_score(y_test, log_preds),
        accuracy_score(y_test, tree_preds),
        accuracy_score(y_test, nn_preds)
    ],
    "AUC_Score": [
        roc_auc_score(y_test, log_probs),
        roc_auc_score(y_test, tree_probs),
        roc_auc_score(y_test, nn_probs)
    ]
})

plt.figure(figsize=(10, 5))
plt.bar(results['Algorithm'], results['Accuracy'], alpha=0.7, label="Accuracy")
plt.bar(results['Algorithm'], results['AUC_Score'], alpha=0.7, label="AUC")
plt.title("Model Performance Comparison")
plt.ylim(0, 1)
plt.legend()
plt.show()

fpr_log, tpr_log, _ = roc_curve(y_test, log_probs)
fpr_tree, tpr_tree, _ = roc_curve(y_test, tree_probs)
fpr_nn, tpr_nn, _ = roc_curve(y_test, nn_probs)

plt.figure(figsize=(8, 6))
plt.plot(fpr_log, tpr_log, label=f"Logistic (AUC={roc_auc_score(y_test, log_probs):.3f})")
plt.plot(fpr_tree, tpr_tree, label=f"Tree (AUC={roc_auc_score(y_test, tree_probs):.3f})")
plt.plot(fpr_nn, tpr_nn, label=f"Neural Net (AUC={roc_auc_score(y_test, nn_probs):.3f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.legend()
plt.title("ROC Curves")
plt.show()

feat_df = pd.DataFrame({"Feature": X_train.columns, "Importance": tree_model.feature_importances_}).sort_values("Importance")
plt.barh(feat_df['Feature'], feat_df['Importance'])
plt.title("Feature Importance (Decision Tree)")
plt.show()

best_model = results.loc[results['Accuracy'].idxmax()]
print("\n=== Health Risk Prediction Summary ===")
print(f"Best Model: {best_model['Algorithm']}")
print(f"Accuracy: {best_model['Accuracy']:.4f}, AUC: {best_model['AUC_Score']:.4f}")
print(f"Features used: {feature_cols}")
print("Top influencing features (Decision Tree):")
print(feat_df.sort_values('Importance', ascending=False).head().to_string(index=False))
