############################### Treino com Random Forest
print("Treinando com Random Forest")

import numpy as np
import pandas as pd
import joblib
import os
import time
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score, make_scorer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# ========================
# 1. Configurações
# ========================
FUSED_FEATURES_PATH = "processing/fusion/fused_concat.npy"
VIDEO_NAMES_PATH = "processing/fusion/video_names.npy"
CSV_LABELS_PATH = "segmentos_train.csv"
MODEL_DIR = "models/"
os.makedirs(MODEL_DIR, exist_ok=True)

# ========================
# 2. Carregar e preparar dados
# ========================
def load_data():
    X = np.load(FUSED_FEATURES_PATH)
    video_names = np.load(VIDEO_NAMES_PATH)
    labels_df = pd.read_csv(CSV_LABELS_PATH)
    
    labels_df["video_id"] = labels_df["segmento"].str.split('.').str[0]
    name_to_label = dict(zip(labels_df["video_id"], labels_df["classe"]))
    y = [name_to_label.get(name, None) for name in video_names]
    
    valid_idx = [i for i, label in enumerate(y) if label is not None]
    return X[valid_idx], np.array(y)[valid_idx], video_names[valid_idx]

X, y, video_names = load_data()

# ========================
# 3. Pré-processamento
# ========================
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# ========================
# 4. Pipeline de Modelagem
# ========================
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('rf', RandomForestClassifier(random_state=42, class_weight='balanced'))
])

# Grade de parâmetros otimizada
param_distributions = {
    'rf__n_estimators': [100],
    'rf__max_depth': [10],
    'rf__min_samples_split': [2],
    'rf__min_samples_leaf': [1],
    'rf__max_features': ['sqrt'],
    'rf__bootstrap': [False]
}

#1 100 / 10 / 2 / 1 / sqrt / True -> C: 0.6296 / O: 0.2995 / F1: 41.67%
#2 100 / 10 / 5 / 1 / sqrt / True -> C: 0.7090  / O: 0.4533 / F1: 44.90%

# 100 / 10 / 2 / 1 / sqrt / True -> C: 0.6296 / O: 0.2995
# 200 / 10 / 2 / 1 / sqrt / True -> C: 0.6712 / O: 1.029
# 100 / 20 / 2 / 1 / sqrt / True -> C: 0.5963  / O: 0.8564
# 100 / 10 / 5 / 1 / sqrt / True -> C: 0.7090  / O: 0.4533
# 100 / 10 / 5 / 2 / sqrt / True -> C: 0.61  / O: 1.39 
# 100 / 10 / 5 / 2 / log2 / True -> C: 0.49  / O: 0.80 
# 100 / 10 / 5 / 2 / sqrt / False -> C: 0.51  / O: 0.99 

'''
    'rf__n_estimators': [100, 200, 300],
    'rf__max_depth': [None, 10, 20, 30],
    'rf__min_samples_split': [2, 5],
    'rf__min_samples_leaf': [1, 2],
    'rf__max_features': ['sqrt', 'log2'],
    'rf__bootstrap': [True, False]
'''
# Métricas customizadas
scorers = {
    'f1_macro': make_scorer(f1_score, average='macro'),
    'balanced_accuracy': make_scorer(balanced_accuracy_score)
}

# ========================
# 5. Busca de Hiperparâmetros com Validação Cruzada
# ========================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=30,  # número de combinações testadas
    scoring=scorers,
    refit='f1_macro',
    cv=cv,
    n_jobs=4,
    verbose=3,
    random_state=42
)

start_time = time.time()
random_search.fit(X, y_encoded)
elapsed_time = time.time() - start_time
print(f"\nTempo total de treino: {elapsed_time:.2f} segundos")

# ========================
# 6. Avaliação do Melhor Modelo
# ========================
best_model = random_search.best_estimator_
cv_results = pd.DataFrame(random_search.cv_results_)

print("\nMelhores parâmetros encontrados:")
print(random_search.best_params_)

print("\nTop 5 resultados de validação cruzada (ordenado por F1-macro):")
print(cv_results[['params', 'mean_test_f1_macro', 'mean_test_balanced_accuracy']]
      .sort_values('mean_test_f1_macro', ascending=False).head())

# ========================
# 7. Avaliação Final
# ========================
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)
y_pred = best_model.predict(X_test)

print("\nRelatório de Classificação Final:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# ========================
# 8. Visualizações
# ========================
plt.figure(figsize=(10, 6))
heatmap_data = cv_results.pivot_table(index='param_rf__n_estimators',
                                      columns='param_rf__max_depth',
                                      values='mean_test_f1_macro')
sns.heatmap(heatmap_data, annot=True, cmap='YlOrBr')
plt.title("F1-Macro por n_estimators e max_depth")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "rf_heatmap.png"))

# ========================
# 9. Salvamento
# ========================
joblib.dump(best_model, os.path.join(MODEL_DIR, "exp10.pkl"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

scaler = best_model.named_steps['scaler']
joblib.dump(scaler, os.path.join(MODEL_DIR, "standard_scaler.pkl"))

cv_results.to_csv(os.path.join(MODEL_DIR, "rf_cv_results.csv"), index=False)
print("\nModelo e resultados salvos em:", MODEL_DIR)
