import pandas as pd
import numpy as np
import os
import cv2
import time
from datetime import datetime

# Caminhos
VIDEOS_PATH = "videos/"
ANNOTATIONS_PATH = "videos_test.csv"
OUTPUT_EVAL_PATH = "results/hsmvideosumm.csv"

def find_intro_end(video_path, timeout=180):
    """Detecta o fim da introdução usando comparação de histogramas com timeout"""
    start_time = time.time()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        cap.release()
        return None

    success, frame = cap.read()
    if not success:
        cap.release()
        return None

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hist1 = cv2.calcHist([gray_frame], [0], None, [256], [0, 256])
    cv2.normalize(hist1, hist1, norm_type=cv2.NORM_L1)

    frame_index = 1
    while success:
        # Verifica timeout
        if time.time() - start_time > timeout:
            print(f"Timeout atingido para o vídeo {video_path} - retornando 0")
            cap.release()
            return 0

        success, frame = cap.read()
        if not success:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist2 = cv2.calcHist([gray_frame], [0], None, [256], [0, 256])
        cv2.normalize(hist2, hist2, norm_type=cv2.NORM_L1)

        intersection = cv2.compareHist(hist1, hist2, cv2.HISTCMP_INTERSECT)

        if intersection < 0.7 and frame_index > fps:
            intro_end_time = (frame_index - 1) / fps
            cap.release()
            return intro_end_time

        hist1 = hist2
        frame_index += 1

    cap.release()
    return None

def process_videos():
    """Processa os vídeos com salvamento incremental"""
    # Carrega anotações
    df_ann = pd.read_csv(ANNOTATIONS_PATH)
    
    # Verifica/Cria diretório de resultados
    os.makedirs(os.path.dirname(OUTPUT_EVAL_PATH), exist_ok=True)
    
    # Carrega resultados existentes ou cria novo DataFrame
    if os.path.exists(OUTPUT_EVAL_PATH):
        df_result = pd.read_csv(OUTPUT_EVAL_PATH)
        processed_videos = set(df_result['id_video'])
    else:
        df_result = pd.DataFrame(columns=[
            'id_video', 'start_annots', 'end_annots', 
            'start_predict', 'end_predict', 'method',
            'processing_time', 'status'
        ])
        processed_videos = set()
    
    # Cria arquivo temporário para salvamento incremental
    temp_output = OUTPUT_EVAL_PATH + '.temp'
    
    for _, row in df_ann.iterrows():
        video_id = row['id_video']
        
        # Verifica se o vídeo já foi processado
        if video_id in processed_videos:
            print(f"Vídeo {video_id} já processado - pulando")
            continue
        
        video_path = os.path.join(VIDEOS_PATH, f"{video_id}.mp4")
        result = {
            'id_video': video_id,
            'start_annots': row['start_annots'],
            'end_annots': row['end_annots'],
            'start_predict': 0,
            'end_predict': 0,
            'method': 'histogram',
            'processing_time': None,
            'status': 'pending'
        }
        
        if not os.path.exists(video_path):
            print(f"Vídeo não encontrado: {video_id}")
            result['status'] = 'video_not_found'
        else:
            print(f"Processando vídeo: {video_id}")
            start_time = time.time()
            try:
                end_predict = find_intro_end(video_path)
                result['end_predict'] = end_predict if end_predict is not None else 0
                result['processing_time'] = time.time() - start_time
                result['status'] = 'completed'
            except Exception as e:
                print(f"Erro ao processar vídeo {video_id}: {str(e)}")
                result['status'] = f'error: {str(e)}'
        
        # Adiciona o resultado ao DataFrame e salva imediatamente
        df_result = pd.concat([df_result, pd.DataFrame([result])], ignore_index=True)
        df_result.to_csv(temp_output, index=False)
        
        # Move o arquivo temporário para o destino final (operação atômica)
        os.replace(temp_output, OUTPUT_EVAL_PATH)
        
        print(f"Resultado para {video_id} salvo em {OUTPUT_EVAL_PATH}")
    
    print(f"Processamento concluído. Resultados finais em: {OUTPUT_EVAL_PATH}")
    return df_result

if __name__ == "__main__":
    print(f"Iniciando processamento em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    df_resultado = process_videos()
    print(f"Processamento concluído em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")