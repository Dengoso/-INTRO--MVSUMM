############################### Treino com SIFT apenas
print("Treinando com SIFT apenas")

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score, make_scorer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ========================
# 1. Configurações
# ========================
SIFT_FEATURES_PATH = "processing/histograms/sift_hists.npy"  # Alterado para usar apenas SIFT
VIDEO_NAMES_PATH = "processing/histograms/video_names.npy"
CSV_LABELS_PATH = "segmentos_train.csv"
MODEL_DIR = "models/"
os.makedirs(MODEL_DIR, exist_ok=True)

# Nome do modelo de saída
MODEL_NAME = "experimento_sift_only.pkl"

# ========================
# 2. Carregar e preparar dados (modificado para SIFT apenas)
# ========================
def load_data():
    X = np.load(SIFT_FEATURES_PATH)  # Carrega apenas os histogramas SIFT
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
# 4. Pipeline de Modelagem (simplificado)
# ========================
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('knn', KNeighborsClassifier())
])

# Grade de parâmetros otimizada para SIFT
param_grid = [
    {
        'knn__n_neighbors': [3, 5, 7],  # Valores mais comuns para testar
        'knn__weights': ['uniform', 'distance'],
        'knn__metric': ['cosine', 'euclidean'],
        'knn__algorithm': ['auto', 'brute']
    }
]

# Métricas customizadas
scorers = {
    'f1_macro': make_scorer(f1_score, average='macro'),
    'balanced_accuracy': make_scorer(balanced_accuracy_score)
}

# ========================
# 5. Busca de Hiperparâmetros com Validação Cruzada
# ========================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring=scorers,
    refit='f1_macro',
    n_jobs=-1,
    verbose=3
)

grid_search.fit(X, y_encoded)

# ========================
# 6. Avaliação do Melhor Modelo
# ========================
best_model = grid_search.best_estimator_
cv_results = pd.DataFrame(grid_search.cv_results_)

print("\nMelhores parâmetros encontrados:")
print(grid_search.best_params_)

print("\nResultados da Validação Cruzada:")
print(cv_results[['params', 'mean_test_f1_macro', 'mean_test_balanced_accuracy']].sort_values('mean_test_f1_macro', ascending=False).head())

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
plt.figure(figsize=(12, 6))
sns.heatmap(pd.DataFrame(grid_search.cv_results_).pivot_table(index='param_knn__n_neighbors', 
                                                             columns='param_knn__weights', 
                                                             values='mean_test_f1_macro'),
            annot=True, cmap='YlOrRd')
plt.title("Desempenho por Número de Vizinhos e Pesos (SIFT apenas)")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "knn_sift_heatmap.png"))

# ========================
# 9. Salvamento
# ========================
joblib.dump(best_model, os.path.join(MODEL_DIR, MODEL_NAME))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))

# Extrair e salvar o scaler do pipeline
scaler = best_model.named_steps['scaler']
joblib.dump(scaler, os.path.join(MODEL_DIR, "standard_scaler.pkl"))

print("\nModelo e resultados salvos em:", MODEL_DIR)