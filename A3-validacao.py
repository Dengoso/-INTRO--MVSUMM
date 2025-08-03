############################### Teste

import os
import numpy as np
import joblib
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import warnings
from tqdm import tqdm
import pandas as pd
import cv2
import librosa

dir_salvar = "exp10"

# Ignorar avisos
warnings.filterwarnings("ignore")
video_folder = "segmentos/"

# Configurações de caminhos
PATHS = {
    'model': "models/"+dir_salvar+".pkl",
    'label_encoder': "models/label_encoder.pkl",
    'scaler': "models/standard_scaler.pkl",
    'train_dict': {
        'sift': "processing/dictionaries/sift_dict.pkl",
        'mfcc': "processing/dictionaries/mfcc_dict.pkl"
    },
    'test_features': {
        'sift': "extract/sift/",
        'mfcc': "extract/mfcc/"
    },
    'output': {
        'predictions': dir_salvar+"/test-classification.csv",
        'fused_features': dir_salvar+"/fusion/fused_concat.npy"
    },
    'test_list': "videos_test.csv"
}

# Adicione estas funções (copiadas do 2-features.py)
SIFT = cv2.SIFT_create()

def extract_mfcc_features(video_path, output_path):
    try:
        y, sr = librosa.load(video_path, sr=None)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc, axis=1)
        np.save(output_path, mfcc_mean)
        return True
    except Exception as e:
        print(f"Erro ao processar MFCC para {video_path}: {e}")
        return False

def extract_sift_features(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    descriptors_list = []
    frame_count = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(round(fps)) if fps > 0 else 30

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, desc = SIFT.detectAndCompute(gray, None)
            if desc is not None:
                descriptors_list.append(desc)
        frame_count += 1
    cap.release()

    if descriptors_list:
        np.save(output_path, np.vstack(descriptors_list))
        return True
    return False

def load_components():
    """Carrega modelo e componentes necessários"""
    print("\nCarregando componentes...")
    components = {
        'model': joblib.load(PATHS['model']),
        'label_encoder': joblib.load(PATHS['label_encoder']),
        'scaler': joblib.load(PATHS['scaler']),
        'dictionaries': {
            'sift': pickle.load(open(PATHS['train_dict']['sift'], 'rb')),
            'mfcc': pickle.load(open(PATHS['train_dict']['mfcc'], 'rb'))
        }
    }
    print("Componentes carregados com sucesso!")
    return components

def get_test_videos():
    """Carrega a lista de vídeos de teste e gera a lista de segmentos correspondentes"""
    # Carrega o arquivo videos_test.csv
    test_df = pd.read_csv(PATHS['test_list'])
    test_video_ids = set(test_df['id_video'].tolist())
    
    # Lista todos os segmentos na pasta
    all_segments = [f for f in os.listdir(video_folder) if f.lower().endswith((".mp4", ".avi"))]
    
    # Filtra apenas os segmentos que pertencem aos vídeos de teste
    test_segments = []
    for segment in all_segments:
        # Extrai o id_video do nome do segmento (parte antes de '_seg_')
        video_id = segment.split('_seg_')[0]
        if video_id in test_video_ids:
            test_segments.append(segment)
    
    print(f"\nTotal de vídeos de teste: {len(test_video_ids)}")
    print(f"Total de segmentos encontrados: {len(test_segments)}")
    
    return test_segments

def generate_test_histograms(components, video_files):
    """Gera histogramas para os vídeos de teste usando dicionários do treino"""
    print("\nGerando histogramas para teste...")
    
    all_histograms = {'sift': [], 'mfcc': []}
    video_names_processed = []
    
    for video_name in tqdm(video_files, desc="Processando vídeos"):
        try:
            # Carrega features brutos
            sift_feat = np.load(os.path.join(PATHS['test_features']['sift'], f"{video_name}.npy"))
            mfcc_feat = np.load(os.path.join(PATHS['test_features']['mfcc'], f"{video_name}.npy"))
            
            # Gera histogramas usando os dicionários do treino
            sift_sims = cosine_similarity(sift_feat, components['dictionaries']['sift'])
            sift_hist = np.bincount(np.argmax(sift_sims, axis=1), 
                                  minlength=len(components['dictionaries']['sift']))
            
            mfcc_sims = cosine_similarity(mfcc_feat.reshape(1, -1), components['dictionaries']['mfcc'])
            mfcc_hist = np.bincount(np.argmax(mfcc_sims, axis=1),
                                   minlength=len(components['dictionaries']['mfcc']))
            
            # Normaliza
            sift_hist = sift_hist / (np.sum(sift_hist) + 1e-10)
            mfcc_hist = mfcc_hist / (np.sum(mfcc_hist) + 1e-10)
            
            all_histograms['sift'].append(sift_hist)
            all_histograms['mfcc'].append(mfcc_hist)
            video_names_processed.append(video_name)
            
        except Exception as e:
            print(f"\nErro ao processar {video_name}: {str(e)}")
            continue
    
    return all_histograms, video_names_processed

def predict():
    """Executa o pipeline completo de predição"""
    # 1. Carrega componentes
    components = load_components()
    
    # 2. Obtém lista de segmentos de teste
    test_segments = get_test_videos()
    
    # 3. Extrai features apenas para os segmentos de teste
    print("\nExtraindo features dos vídeos de teste...")
    os.makedirs(PATHS['test_features']['sift'], exist_ok=True)
    os.makedirs(PATHS['test_features']['mfcc'], exist_ok=True)

    for video_file in tqdm(test_segments, desc="Extraindo features"):
        name = os.path.splitext(video_file)[0]
        video_path = os.path.join(video_folder, video_file)
        
        sift_path = os.path.join(PATHS['test_features']['sift'], f"{name}.npy")
        mfcc_path = os.path.join(PATHS['test_features']['mfcc'], f"{name}.npy")
        
        if not os.path.exists(sift_path):
            extract_sift_features(video_path, sift_path)
        if not os.path.exists(mfcc_path):
            extract_mfcc_features(video_path, mfcc_path)

    # 4. Lista vídeos processados (apenas os de teste)
    video_files = [os.path.splitext(f)[0] for f in test_segments]
    print(f"\n{len(video_files)} vídeos para predição")
    
    # 5. Gera histogramas
    histograms, video_names = generate_test_histograms(components, video_files)
    
    # 6. Concatena features (igual ao treino)
    X_test = np.array([np.concatenate([histograms['sift'][i], histograms['mfcc'][i]]) 
                      for i in range(len(video_names))])

    # Somente SIFT
    #X_test = np.array([histograms['sift'][i] for i in range(len(video_names))])

    # Somente MFCC
    #X_test = np.array([histograms['mfcc'][i] for i in range(len(video_names))])

    # 7. Pré-processamento
    X_test_scaled = components['scaler'].transform(X_test)
    
    # 8. Faz predições
    y_pred_encoded = components['model'].predict(X_test_scaled)
    y_pred = components['label_encoder'].inverse_transform(y_pred_encoded)
    
    # 9. Salva resultados
    results = pd.DataFrame({
        'segment_name': video_names,
        'video_id': [name.split('_seg_')[0] for name in video_names],
        'segment_interval': [name.split('_seg_')[1] for name in video_names],
        'predicted_class': y_pred
    })
    results.to_csv(PATHS['output']['predictions'], index=False)
    
    print(f"\nPredições salvas em {PATHS['output']['predictions']}")
    print("\nProcesso de predição concluído!")

if __name__ == "__main__":
    predict()

##################################### Validação

import pandas as pd
import numpy as np

# === Caminhos ===
PREDICTIONS_PATH =dir_salvar+"/test-classification.csv"
ANNOTATIONS_PATH = "videos_test.csv"
OUTPUT_EVAL_PATH = dir_salvar+"/test-detect.csv"

# === Função de extração de identificadores e tempos ===
def extract_segment_info(name):
    try:
        video_id, time_range = name.split('_seg_')
        start_str, end_str = time_range.split('-')
        return video_id, int(start_str), int(end_str)
    except Exception as e:
        print(f"Erro ao processar '{name}': {e}")
        return None, None, None

# === Função para identificar blocos contínuos de introdução ===
def extract_intro_sequences(df_video):
    """
    Encontra o primeiro bloco contínuo de segmentos 'introducao' que só termina
    após 2 'not-introducao' consecutivos, mantendo o tempo final da introdução.
    """
    df_video = df_video.sort_values("start").reset_index(drop=True)

    in_intro = False
    start_intro = 0
    end_intro = None
    not_intro_streak = 0
    last_intro_end = None  # Armazena o último tempo de introdução válido

    for idx, row in df_video.iterrows():
        label = row["predicted_class"]
        s = row["start"]
        e = row["end"]

        if label == "intro":
            if not in_intro:
                end_intro = e
                in_intro = True
            else:
                end_intro = e
            last_intro_end = e
            not_intro_streak = 0

        else:
            if in_intro:
                not_intro_streak += 1
                if not_intro_streak >= 2:
                    end_intro = last_intro_end
                    break

    if start_intro is not None and end_intro is not None:
        return pd.Series({"start_predict": start_intro, "end_predict": end_intro})
    else:
        return pd.Series({"start_predict": 0, "end_predict": 0})

# === Processamento principal ===
def process_intro_segments():
    df_pred = pd.read_csv(PREDICTIONS_PATH)
    df_ann = pd.read_csv(ANNOTATIONS_PATH)

    # Extrai colunas auxiliares
    df_pred[['id_video', 'start', 'end']] = df_pred['segment_name'].apply(lambda x: pd.Series(extract_segment_info(x)))

    # Aplica extração por vídeo
    results = []
    for vid, group in df_pred.groupby('id_video'):
        seq = extract_intro_sequences(group)
        seq['id_video'] = vid
        results.append(seq)

    df_intro = pd.DataFrame(results)

    merged = pd.merge(df_ann, df_intro, on="id_video", how="inner")
    merged = merged[['id_video', 'start_annots', 'end_annots', 'start_predict', 'end_predict']]
    merged.to_csv(OUTPUT_EVAL_PATH, index=False)
    print(f"Resultados salvos em: {OUTPUT_EVAL_PATH}")
    return merged

# === Nova Avaliação ===
def avaliar_metricas(df, tolerancia=5):
    # Calcula diferenças absolutas
    df['start_diff'] = (df['start_predict'] - df['start_annots']).abs()
    df['end_diff'] = (df['end_predict'] - df['end_annots']).abs()
    
    # Verifica se as previsões estão dentro da tolerância
    df['start_correto'] = df['start_diff'] <= tolerancia
    df['end_correto'] = df['end_diff'] <= tolerancia
    df['total_correto'] = df['start_correto'] & df['end_correto']
    
    # Calcula VP, FP, FN, VN
    df['VP'] = df['total_correto'].astype(int)
    df['FP'] = ((~df['total_correto']) & (df['end_predict'] > 0)).astype(int)
    df['FN'] = ((df['end_predict'] == 0) & (df['end_annots'] > 0)).astype(int)
    df['VN'] = ((df['end_predict'] == 0) & (df['end_annots'] == 0)).astype(int)
    
    # Soma total de VP, FP, FN, VN
    total_vp = df['VP'].sum()
    total_fp = df['FP'].sum()
    total_fn = df['FN'].sum()
    total_vn = df['VN'].sum()
    
    # Calcula métricas
    precisao = total_vp / (total_vp + total_fp) if (total_vp + total_fp) > 0 else 0
    abrangencia = total_vp / (total_vp + total_fn) if (total_vp + total_fn) > 0 else 0
    f1_score = 2 * (precisao * abrangencia) / (precisao + abrangencia) if (precisao + abrangencia) > 0 else 0
    acuracia = (total_vp + total_vn) / (total_vp + total_fp + total_fn + total_vn) if (total_vp + total_fp + total_fn + total_vn) > 0 else 0
    
    print(f"\nMétricas de Detecção (±{tolerancia}s):")
    print(f"Acurácia: {acuracia:.2%}")
    print(f"Precisão: {precisao:.2%}")
    print(f"Abrangência (Recall): {abrangencia:.2%}")
    print(f"F1-score: {f1_score:.2%}")
    print(f"\nContagens:")
    print(f"VP: {total_vp} | FP: {total_fp} | FN: {total_fn} | VN: {total_vn}")
    
    # Métricas adicionais de tempo
    df['duracao_anotada'] = df['end_annots'] - df['start_annots']
    df['duracao_predita'] = df['end_predict'] - df['start_predict']
    df['duracao_diff'] = (df['duracao_predita'] - df['duracao_anotada']).abs()
    
    print("\nMétricas de Tempo:")
    print(f"MAE fim: {df['end_diff'].mean():.2f} s")
    print(f"MAE duração: {df['duracao_diff'].mean():.2f} s")
    
    return df

# === Métricas de cobertura e overflow (opcionais) ===
def avaliar_cobertura_overflow(df):
    coberturas, overflows = [], []
    for _, row in df.iterrows():
        start_gt, end_gt = row['start_annots'], row['end_annots']
        start_pred, end_pred = row['start_predict'], row['end_predict']

        dur_gt = end_gt - start_gt
        dur_pred = end_pred - start_pred
        intersec = max(0, min(end_gt, end_pred) - max(start_gt, start_pred))

        cobertura = intersec / dur_gt if dur_gt > 0 else 0
        overflow = (dur_pred - intersec) / dur_gt if dur_gt > 0 else 0

        print(row['id_video'],cobertura,overflow)

        coberturas.append(cobertura)
        overflows.append(overflow)

    df['cobertura'] = coberturas
    df['overflow'] = overflows

    print("\nMétricas de Segmentação:")
    print("Cobertura média:", np.mean(coberturas))
    print("Overflow médio:", np.mean(overflows))
    return df

if __name__ == "__main__":
    df_resultado = process_intro_segments()
    df_resultado = avaliar_metricas(df_resultado, tolerancia=5)
    df_resultado = avaliar_cobertura_overflow(df_resultado)