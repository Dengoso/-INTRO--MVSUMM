############################### Treino com SVM Otimizado
print("Treinando com SVM Otimizado")

import numpy as np
import pandas as pd
import joblib
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import classification_report, f1_score, balanced_accuracy_score, make_scorer
from imblearn.over_sampling import SMOTE

# ========================
# 1. Configurações
# ========================
FUSED_FEATURES_PATH = "processing/fusion/fused_concat.npy"
VIDEO_NAMES_PATH = "processing/fusion/video_names.npy"
CSV_LABELS_PATH = "segmentos_train.csv"
MODEL_DIR = "models/"
os.makedirs(MODEL_DIR, exist_ok=True)

# ========================
# 2. Utilitários
# ========================
def timestamp(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

# ========================
# 3. Carregar e preparar dados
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

timestamp("Carregando dados")
X, y, video_names = load_data()

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# ========================
# 4. Separar treino/teste
# ========================
timestamp("Separando treino e teste")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
)

# ========================
# 5. Pré-processamento e SMOTE
# ========================
timestamp("Aplicando escalonamento e SMOTE")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

# ========================
# 6. Escolha do kernel e modelo
# ========================
# Escolha do kernel ('linear', 'rbf', ou 'poly')
kernel = 'rbf'

if kernel == 'linear':
    model = LinearSVC(dual=False, max_iter=10000, random_state=42)
    param_grid = {
        'C': [100]
    }
else:
    model = SVC(kernel=kernel, probability=True, random_state=42)
    if kernel == 'rbf':
        param_grid = {
            'C': [10], # 0.1, 1, 10
            'gamma': ['auto'] # 'auto'
        }
    elif kernel == 'poly':
        param_grid = {
            'C': [10], # 10
            'gamma': ['scale'],
            'degree': [3] # 3
        }


# rbf -> 0.1 / scale / 55.82% / 77.51% / 32.07%
# rbf -> 10 / scale /  61.11% / 27.15%  / 66.46%
# rbf -> 10 / auto /  63.74% / 29.34%  / 67.02%
# poly -> 1 / scale /  71.49% /  71.60% / 40.65%
# poly -> 10 / scale /  71.49% /  71.60% / 40.65%


# ========================
# 7. Validação cruzada e busca de hiperparâmetros
# ========================
timestamp("Iniciando GridSearchCV")
scorers = {
    'f1_macro': make_scorer(f1_score, average='macro'),
    'balanced_accuracy': make_scorer(balanced_accuracy_score)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring=scorers,
    refit='f1_macro',
    cv=cv,
    n_jobs=4,
    verbose=2
)

start = time.time()
grid.fit(X_train_res, y_train_res)
elapsed = time.time() - start
timestamp(f"GridSearch finalizado em {elapsed:.2f} segundos")

# ========================
# 8. Avaliação final
# ========================
best_model = grid.best_estimator_
print("\nMelhores parâmetros encontrados:")
print(grid.best_params_)

print("\nTop 5 resultados de validação cruzada (ordenado por F1-macro):")
cv_results = pd.DataFrame(grid.cv_results_)
print(cv_results[['params', 'mean_test_f1_macro', 'mean_test_balanced_accuracy']]
      .sort_values('mean_test_f1_macro', ascending=False).head())

timestamp("Realizando predições no conjunto de teste")
y_pred = best_model.predict(X_test_scaled)

print("\nRelatório de Classificação Final:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# ========================
# 9. Visualização
# ========================
if kernel != 'linear':
    pivot_df = cv_results.copy()
    x_param = 'param_C'
    y_param = 'param_gamma' if kernel == 'rbf' else 'param_degree'

    if y_param in pivot_df:
        pivot_df[x_param] = pivot_df[x_param].astype(str)
        pivot_df[y_param] = pivot_df[y_param].astype(str)

        heatmap_data = pivot_df.pivot_table(
            index=x_param,
            columns=y_param,
            values='mean_test_f1_macro'
        )

        plt.figure(figsize=(8, 6))
        sns.heatmap(heatmap_data, annot=True, cmap='YlOrRd')
        plt.title(f"F1-Macro por {x_param} e {y_param} (kernel={kernel})")
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, f"svm_{kernel}_heatmap.png"))

# ========================
# 10. Salvamento
# ========================
timestamp("Salvando modelo e artefatos")
joblib.dump(best_model, os.path.join(MODEL_DIR, "exp9.pkl"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "standard_scaler.pkl"))
#cv_results.to_csv(os.path.join(MODEL_DIR, f"svm_cv_results_{kernel}.csv"), index=False)

print("\nModelo e resultados salvos em:", MODEL_DIR)