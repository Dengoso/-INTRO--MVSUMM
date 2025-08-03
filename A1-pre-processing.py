########################################### Separa conjunto de treino e test

import pandas as pd
from sklearn.model_selection import train_test_split

# Carrega o arquivo completo de vídeos
videos_df = pd.read_csv("videos.csv")

# Divide os vídeos em treino e teste (80/20) - SEM filtrar por segmentos
train_df, test_df = train_test_split(
    videos_df,
    test_size=0.2,
    random_state=42,
    stratify=videos_df['category']  # Mantém proporção por categoria
)

# Salva os conjuntos mantendo todas as colunas originais
train_df.to_csv("videos_train.csv", index=False)
test_df.to_csv("videos_test.csv", index=False)

print(f"Vídeos de treino: {len(train_df)}")
print(f"Vídeos de teste: {len(test_df)}")
print("\nDistribuição por categoria no treino:")
print(train_df['category'].value_counts(normalize=True))
print("\nDistribuição por categoria no teste:")
print(test_df['category'].value_counts(normalize=True))

############################### DOWNLOAD
print("Download")

import yt_dlp
import re
import os
import pandas as pd

def download_video(video_id, output_path):
    
    # Construir a URL do YouTube a partir do ID
    video_url = f'https://www.youtube.com/watch?v={video_id}'

    # Verificar se o vídeo já existe
    video_file = f'{output_path}{video_id}.mp4'
    if os.path.exists(video_file):
        #print(f"Vídeo já baixado: {video_id}")
        return

    ydl_opts = {
        'outtmpl': video_file,  # Salvar com o nome do ID e em formato MP4
        'format': 'bestvideo+bestaudio/best',  # Baixar o melhor vídeo e áudio disponível
        'merge_output_format': 'mp4',  # Garantir que a saída final seja em MP4
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])
        print(f"Download concluído: {video_id}")
    except Exception as e:
        print(f"Erro ao baixar o vídeo {video_id}: {e}")

td_videos = ['videos.csv']
output_path = 'videos/'

for video in td_videos:

    # Caminho do arquivo CSV
    csv_path = video  # Substitua pelo caminho correto

    # Carregar o CSV
    df = pd.read_csv(csv_path)

    # Garantir que o diretório de saída existe
    os.makedirs(output_path, exist_ok=True)

    # Iterar pelos IDs de vídeo no CSV
    for index, row in df.iterrows():
        video_id = row['id_video']  # ID do vídeo
        try:
            download_video(video_id, output_path)
        except Exception as e:
            print(f"Erro ao processar o vídeo {video_id}: {e}")

############################### Fazer os segmentos
print("Criando segmentos")

import os
import subprocess

'''
# Configurações 1
INPUT_FOLDER = "videos/"
OUTPUT_FOLDER = "segmentos/"
TARGET_HEIGHT = 240          # 240p (altura fixa, largura ajustada automaticamente)
SEGMENT_DURATION = 5         # Segmentos de 5 segundos
PRESET = "superfast"         # Máxima velocidade de encoding
CRF = 30                     # Qualidade (quanto maior, mais compressão)
AUDIO_BITRATE = "64k"        # Taxa de bits do áudio

# Configurações 2
INPUT_FOLDER = "videos/"
OUTPUT_FOLDER = "segmentos/"
TARGET_HEIGHT = 360          # 240p (altura fixa, largura ajustada automaticamente)
SEGMENT_DURATION = 2         # Segmentos de 5 segundos
PRESET = "medium"         # Máxima velocidade de encoding
CRF = 18                     # Qualidade (quanto maior, mais compressão)
AUDIO_BITRATE = "64k"        # Taxa de bits do áudio
'''

# Configurações 3
INPUT_FOLDER = "videos/"
OUTPUT_FOLDER = "segmentos/"
TARGET_HEIGHT = 240          # 240p (altura fixa, largura ajustada automaticamente)
SEGMENT_DURATION = 5         # Segmentos de 5 segundos
PRESET = "superfast"         # Máxima velocidade de encoding
CRF = 18                     # Qualidade (quanto maior, mais compressão)
AUDIO_BITRATE = "128k"        # Taxa de bits do áudio

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def get_video_duration(video_path):
    """Obtém a duração do vídeo usando ffprobe."""
    result = subprocess.run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if result.returncode != 0:
        print(f"[ERRO] ffprobe falhou para {video_path}:\n{result.stderr}")
        return 0

    try:
        duration = float(result.stdout.strip())
        if duration == 0:
            print(f"[AVISO] Vídeo com duração 0 detectado: {video_path}")
        return duration
    except ValueError:
        print(f"[ERRO] Duração inválida retornada por ffprobe para {video_path}: '{result.stdout.strip()}'")
        return 0

def process_video(video_path, video_id):
    """Segmenta o vídeo em partes de 5s com resolução 240p, limitado a 120s."""
    #print(f"\nProcessando: {video_id}")
    duration = get_video_duration(video_path)

    if duration <= 0:
        #print(f"[SKIP] Não foi possível obter duração de {video_path}")
        return

    effective_duration = min(duration, 120)

    for start in range(0, int(effective_duration), SEGMENT_DURATION):
        end = min(start + SEGMENT_DURATION, int(effective_duration))
        output_file = os.path.join(OUTPUT_FOLDER, f"{video_id}_seg_{start}-{end}.mp4")

        if os.path.exists(output_file):
            #print(f"[SKIP] Segmento já existe: {output_file}")
            continue

        try:
            subprocess.run([
                "ffmpeg", "-y",
                "-ss", str(start),
                "-t", str(SEGMENT_DURATION),
                "-i", video_path,
                "-vf", f"scale=-2:{TARGET_HEIGHT}",
                "-c:v", "libx264",
                "-preset", PRESET,
                "-crf", str(CRF),
                "-c:a", "aac",
                "-b:a", AUDIO_BITRATE,
                "-movflags", "+faststart",
                output_file
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            print(f"[OK] Segmento criado: {output_file}")
        except subprocess.CalledProcessError as e:
            print(f"[ERRO] Falha ao segmentar {video_path} ({start}-{end}s):\n{e.stderr}")

# Processa todos os vídeos na pasta
#print(f"\n[INFO] Listando vídeos em: {INPUT_FOLDER}")
for video_file in os.listdir(INPUT_FOLDER):
    if video_file.lower().endswith(('.mp4', '.avi', '.mkv', '.mov')):
        video_id = os.path.splitext(video_file)[0]
        video_path = os.path.join(INPUT_FOLDER, video_file)
        process_video(video_path, video_id)
    else:
        print(f"[IGNORADO] Arquivo não suportado: {video_file}")

############################### Extrair features
print("Extraindo features")

import os
import cv2
import numpy as np
import librosa
from tqdm import tqdm
import warnings
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import pandas as pd

# Ignorar avisos
warnings.filterwarnings("ignore", category=UserWarning)

# Caminhos
VIDEO_FOLDER = "segmentos/"
SIFT_OUTPUT_FOLDER = "extract/sift/"
MFCC_OUTPUT_FOLDER = "extract/mfcc/"
DICT_DIR = "processing/dictionaries/"
HISTOGRAMS_DIR = "processing/histograms/"
FUSION_DIR = "processing/fusion/"

# Configurações
SIFT = cv2.SIFT_create()
DICT_CONFIG = {
    "sift": {"path": SIFT_OUTPUT_FOLDER, "dict_size": 300, "batch_size": 100, "reshape": False},
    "mfcc": {"path": MFCC_OUTPUT_FOLDER, "dict_size": 100, "batch_size": 500, "reshape": True}
}

# Extração de características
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

def extract_sift_features(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erro ao abrir vídeo: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(round(fps)) if fps > 0 else 30
    descriptors_list = []
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kp, desc = SIFT.detectAndCompute(gray, None)
            if desc is not None:
                descriptors_list.append(desc)
        frame_count += 1

    cap.release()
    if descriptors_list:
        return np.vstack(descriptors_list)
    return None

def process_video(video_file):
    video_path = os.path.join(VIDEO_FOLDER, video_file)
    name = os.path.splitext(video_file)[0]
    sift_out = os.path.join(SIFT_OUTPUT_FOLDER, f"{name}.npy")
    mfcc_out = os.path.join(MFCC_OUTPUT_FOLDER, f"{name}.npy")

    sift_ok = os.path.exists(sift_out)
    mfcc_ok = os.path.exists(mfcc_out)

    if not sift_ok:
        feat = extract_sift_features(video_path)
        if feat is not None:
            np.save(sift_out, feat)
            sift_ok = True
    if not mfcc_ok:
        mfcc_ok = extract_mfcc_features(video_path, mfcc_out)

    return sift_ok, mfcc_ok

def process_all_videos():
    os.makedirs(SIFT_OUTPUT_FOLDER, exist_ok=True)
    os.makedirs(MFCC_OUTPUT_FOLDER, exist_ok=True)

    files = [f for f in os.listdir(VIDEO_FOLDER) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
    print(f"\nProcessando {len(files)} vídeos...")
    sift_cnt, mfcc_cnt = 0, 0

    for f in tqdm(files):
        ok_sift, ok_mfcc = process_video(f)
        sift_cnt += ok_sift
        mfcc_cnt += ok_mfcc

    print(f"\nSIFT extraídos: {sift_cnt}/{len(files)}")
    print(f"MFCC extraídos: {mfcc_cnt}/{len(files)}")

def create_dictionaries():
    os.makedirs(DICT_DIR, exist_ok=True)
    for feature_type, cfg in DICT_CONFIG.items():
        files = [f for f in os.listdir(cfg["path"]) if f.endswith(".npy")]
        features = []
        for f in tqdm(files, desc=f"Carregando {feature_type}"):
            data = np.load(os.path.join(cfg["path"], f))
            if cfg["reshape"] and data.ndim == 1:
                features.append(data.reshape(1, -1))
            else:
                features.append(data)

        if not features:
            print(f"Nenhuma feature para {feature_type}")
            continue

        all_features = np.vstack(features)
        n_clusters = min(cfg["dict_size"], all_features.shape[0])

        if n_clusters == 1:
            dictionary = np.mean(all_features, axis=0, keepdims=True)
        else:
            kmeans = MiniBatchKMeans(n_clusters=n_clusters, batch_size=cfg["batch_size"], random_state=42)
            kmeans.fit(all_features)
            dictionary = kmeans.cluster_centers_

        dict_path = os.path.join(DICT_DIR, f"{feature_type}_dict.pkl")
        with open(dict_path, "wb") as f:
            pickle.dump(dictionary, f)
        print(f"Dicionário de {feature_type} salvo em: {dict_path}")

def create_histograms():
    os.makedirs(HISTOGRAMS_DIR, exist_ok=True)
    
    # Carrega a lista de vídeos de treino
    train_videos = pd.read_csv("videos_train.csv")["id_video"].tolist()
    
    # Lista todos os vídeos processados
    all_video_files = [f.replace(".npy", "") for f in os.listdir(SIFT_OUTPUT_FOLDER) if f.endswith(".npy")]
    
    # Filtra apenas os que estão no treino (extrai o id_video do nome do arquivo)
    video_list = [v for v in all_video_files if v.split('_seg_')[0] in train_videos]
    
    print(f"Total de vídeos processados: {len(all_video_files)}")
    print(f"Vídeos de treino encontrados: {len(video_list)}")

    all_histograms = {ft: [] for ft in DICT_CONFIG}
    processed_videos = []

    dictionaries = {}
    for ft in DICT_CONFIG:
        dict_path = os.path.join(DICT_DIR, f"{ft}_dict.pkl")
        with open(dict_path, "rb") as f:
            dictionaries[ft] = pickle.load(f)

    for video_name in tqdm(video_list, desc="Gerando histogramas (apenas treino)"):
        try:
            for ft in DICT_CONFIG:
                path = os.path.join(DICT_CONFIG[ft]["path"], f"{video_name}.npy")
                features = np.load(path)
                if DICT_CONFIG[ft]['reshape'] and features.ndim == 1:
                    features = features.reshape(1, -1)
                sims = cosine_similarity(features, dictionaries[ft])
                nearest = np.argmax(sims, axis=1)
                hist = np.bincount(nearest, minlength=len(dictionaries[ft]))
                hist = hist / (np.sum(hist) + 1e-10)
                all_histograms[ft].append(hist)
            processed_videos.append(video_name)
        except Exception as e:
            print(f"Erro com {video_name}: {e}")

    for ft in DICT_CONFIG:
        np.save(os.path.join(HISTOGRAMS_DIR, f"{ft}_hists.npy"), np.array(all_histograms[ft]))
    np.save(os.path.join(HISTOGRAMS_DIR, "video_names.npy"), np.array(processed_videos))
    print("\nHistogramas (apenas treino) salvos com sucesso.")

def fuse_histograms():
    os.makedirs(FUSION_DIR, exist_ok=True)
    video_names = np.load(os.path.join(HISTOGRAMS_DIR, "video_names.npy"))
    sift_hists = np.load(os.path.join(HISTOGRAMS_DIR, "sift_hists.npy"))
    mfcc_hists = np.load(os.path.join(HISTOGRAMS_DIR, "mfcc_hists.npy"))

    # Verifica se temos o mesmo número de exemplos para ambas as features
    assert len(sift_hists) == len(mfcc_hists), "Número de exemplos diferente entre features"
    
    fused = [np.concatenate([sift_hists[i], mfcc_hists[i]]) for i in range(len(video_names))]
    fused = np.array(fused)

    np.save(os.path.join(FUSION_DIR, "fused_concat.npy"), fused)
    np.save(os.path.join(FUSION_DIR, "video_names.npy"), video_names)
    print("\nFusão (apenas treino) concluída e salva com sucesso.")

if __name__ == "__main__":

    # Processa todos os vídeos (treino e teste)
    process_all_videos()
    
    # Cria dicionários com todos os dados (melhor para representação)
    create_dictionaries()
    
    # Gera histogramas e fusão apenas para os vídeos de treino
    create_histograms()
    fuse_histograms()

############################### Cria arquivos dos segmentos
print("Criando arquivos de segmentos")

import os
import pandas as pd
from glob import glob

# Configurações
PASTA_SEGMENTOS = "segmentos"  # Pasta onde estão os segmentos de vídeo
ARQUIVO_REFERENCIA = "videos_train.csv"  # Arquivo com todos os vídeos e suas categorias
ARQUIVO_SAIDA = "segmentos_train.csv"

# Carregar arquivo de referência
df_referencia = pd.read_csv(ARQUIVO_REFERENCIA)

# Listar todos os segmentos de vídeo
padrao_nomes = os.path.join(PASTA_SEGMENTOS, "*.mp4")
arquivos_segmentos = [os.path.basename(f) for f in glob(padrao_nomes)]

# Dicionário para mapear id_video para informações
video_info_dict = {}
for _, row in df_referencia.iterrows():
    video_info_dict[row['id_video']] = {
        'start': row['start_annots'],
        'end': row['end_annots'],
        'category': row['category']  # Pegando a categoria do arquivo original
    }

# Processar cada segmento
resultados = []
for arquivo in arquivos_segmentos:
    # Extrair informações do nome do arquivo
    partes = arquivo.replace('.mp4', '').split('_seg_')
    if len(partes) != 2:
        continue  # Pula arquivos com formato inválido
    
    id_video = partes[0]
    intervalo = partes[1].split('-')
    seg_start = int(intervalo[0])
    seg_end = int(intervalo[1])
    
    # Verificar se o vídeo está na nossa referência
    if id_video not in video_info_dict:
        continue  # Ignora segmentos de vídeos que não estão no arquivo principal
    
    # Obter informações do vídeo
    start_annots = video_info_dict[id_video]['start']
    end_annots = video_info_dict[id_video]['end']
    category = video_info_dict[id_video]['category']
    
    # Determinar classe (verifica se há sobreposição entre os intervalos)
    if (seg_start < end_annots) and (seg_end > start_annots):
        classe = "intro"
    else:
        classe = "not"
    
    resultados.append({
        'segmento': arquivo,
        'id_video': id_video,
        'classe': classe,
        'category': category,
        'inicio_segmento': seg_start,
        'fim_segmento': seg_end
    })

# Criar DataFrame e salvar
df_resultado = pd.DataFrame(resultados)
df_resultado.to_csv(ARQUIVO_SAIDA, index=False)

print(f"Arquivo gerado com sucesso: {ARQUIVO_SAIDA}")
print(f"Total de segmentos processados: {len(df_resultado)}")
print("\nDistribuição por categoria:")
print(df_resultado['category'].value_counts())
print("\nDistribuição por classe:")
print(df_resultado['classe'].value_counts())