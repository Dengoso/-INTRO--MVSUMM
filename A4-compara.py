import pandas as pd
import numpy as np

# Diretório base
DIR_SALVAR = "exp10"

# Caminhos dos arquivos
TEST_DETECT_PATH = f"{DIR_SALVAR}/test-detect.csv"
HSM_VIDEO_SUMM_PATH = "results/hsmvideosumm.csv"
COMPARISON_OUTPUT_PATH = f"{DIR_SALVAR}/comparacao.csv"
VIDEO_RESULTS_PATH = f"{DIR_SALVAR}/video_results_details.csv"
VIDEOS_TEST_PATH = "videos_test.csv"  # Arquivo com a lista oficial de vídeos de teste

def load_and_filter_data():
    # Carrega os dados
    df_test = pd.read_csv(TEST_DETECT_PATH)
    df_hsm = pd.read_csv(HSM_VIDEO_SUMM_PATH)
    df_test_videos = pd.read_csv(VIDEOS_TEST_PATH)
    
    # Verifica e corrige nomes de colunas
    def standardize_columns(df, prefix):
        col_map = {}
        if f'start_{prefix}' not in df.columns:
            if 'start_predict' in df.columns:
                col_map['start_predict'] = f'start_{prefix}'
            elif 'start_pred' in df.columns:
                col_map['start_pred'] = f'start_{prefix}'
        
        if f'end_{prefix}' not in df.columns:
            if 'end_predict' in df.columns:
                col_map['end_predict'] = f'end_{prefix}'
            elif 'end_pred' in df.columns:
                col_map['end_pred'] = f'end_{prefix}'
        
        if col_map:
            df = df.rename(columns=col_map)
        return df

    df_test = standardize_columns(df_test, 'test')
    df_hsm = standardize_columns(df_hsm, 'hsm')

    # Verifica se as colunas necessárias existem
    required_cols_test = ['id_video', 'start_test', 'end_test']
    required_cols_hsm = ['id_video', 'start_hsm', 'end_hsm']
    
    missing_test = [col for col in required_cols_test if col not in df_test.columns]
    missing_hsm = [col for col in required_cols_hsm if col not in df_hsm.columns]
    
    if missing_test:
        raise ValueError(f"Colunas faltando em test-detect.csv: {missing_test}")
    if missing_hsm:
        raise ValueError(f"Colunas faltando em hsmvideosumm.csv: {missing_hsm}")

    # Remove duplicatas
    df_test = df_test.drop_duplicates('id_video', keep='first')
    df_hsm = df_hsm.drop_duplicates('id_video', keep='first')
    df_test_videos = df_test_videos.drop_duplicates('id_video', keep='first')

    # Filtra pelos vídeos oficiais
    test_video_ids = df_test_videos['id_video'].unique()
    df_test = df_test[df_test['id_video'].isin(test_video_ids)].copy()
    df_hsm = df_hsm[df_hsm['id_video'].isin(test_video_ids)].copy()

    # Merge seguro
    df_merged = pd.merge(
        df_test_videos[['id_video', 'start_annots', 'end_annots']],
        df_test[['id_video', 'start_test', 'end_test']],
        on='id_video',
        how='left'
    ).merge(
        df_hsm[['id_video', 'start_hsm', 'end_hsm']],
        on='id_video',
        how='left'
    )

    # Preenchimento de valores ausentes
    df_merged.fillna({
        'start_test': 0,
        'end_test': 0,
        'start_hsm': 0,
        'end_hsm': 0
    }, inplace=True)

    # Verificação final
    print("\nColunas disponíveis no DataFrame final:")
    print(df_merged.columns.tolist())
    
    print(f"\nTotal de vídeos processados: {len(df_merged)}")
    print(f"Vídeos com dados de test-detect: {len(df_merged[df_merged['end_test'] > 0])}")
    print(f"Vídeos com dados de hsmvideosumm: {len(df_merged[df_merged['end_hsm'] > 0])}")

    return df_merged

def calculate_metrics(df, prefix, tolerancia=5):
    # Calcula diferenças absolutas
    df[f'{prefix}_start_diff'] = (df[f'start_{prefix}'] - df['start_annots']).abs()
    df[f'{prefix}_end_diff'] = (df[f'end_{prefix}'] - df['end_annots']).abs()
    
    # Determina se a detecção está correta (dentro da tolerância)
    df[f'{prefix}_start_correto'] = df[f'{prefix}_start_diff'] <= tolerancia
    df[f'{prefix}_end_correto'] = df[f'{prefix}_end_diff'] <= tolerancia
    df[f'{prefix}_total_correto'] = df[f'{prefix}_start_correto'] & df[f'{prefix}_end_correto']
    
    # Classificação precisa que mantém a propriedade VP + FP + FN + VN = total_videos
    df[f'{prefix}_VP'] = 0
    df[f'{prefix}_FP'] = 0
    df[f'{prefix}_FN'] = 0
    df[f'{prefix}_VN'] = 0
    
    # Condições mutuamente exclusivas
    for idx, row in df.iterrows():
        annot_exists = (row['end_annots'] > 0)  # Se há anotação (não zero)
        pred_exists = (row[f'end_{prefix}'] > 0)  # Se há predição (não zero)
        
        if annot_exists and pred_exists:
            if row[f'{prefix}_total_correto']:
                df.at[idx, f'{prefix}_VP'] = 1  # Verdadeiro Positivo
            else:
                df.at[idx, f'{prefix}_FP'] = 1  # Falso Positivo
        elif annot_exists and not pred_exists:
            df.at[idx, f'{prefix}_FN'] = 1  # Falso Negativo
        elif not annot_exists and pred_exists:
            df.at[idx, f'{prefix}_FP'] = 1  # Falso Positivo
        else:
            df.at[idx, f'{prefix}_VN'] = 1  # Verdadeiro Negativo
    
    return df

def verificar_integridade(df, prefix):
    total = len(df)
    soma = df[f'{prefix}_VP'].sum() + df[f'{prefix}_FP'].sum() + df[f'{prefix}_FN'].sum() + df[f'{prefix}_VN'].sum()
    
    if total != soma:
        print(f"ERRO: Soma das métricas ({soma}) ≠ total de vídeos ({total})")
        print("Distribuição:")
        print(f"VP: {df[f'{prefix}_VP'].sum()}")
        print(f"FP: {df[f'{prefix}_FP'].sum()}")
        print(f"FN: {df[f'{prefix}_FN'].sum()}")
        print(f"VN: {df[f'{prefix}_VN'].sum()}")
        return False
    return True

def generate_video_details(df, tolerancia=5):
    df = calculate_metrics(df, 'test', tolerancia)
    df = calculate_metrics(df, 'hsm', tolerancia)

    df['status_test'] = np.where(
        df['test_total_correto'], 'VP',
        np.where(df['test_FP'] == 1, 'FP', 
                np.where(df['test_FN'] == 1, 'FN', 'VN'))
    )

    df['status_hsm'] = np.where(
        df['hsm_total_correto'], 'VP',
        np.where(df['hsm_FP'] == 1, 'FP', 
                np.where(df['hsm_FN'] == 1, 'FN', 'VN'))
    )

    video_details = df[[
        'id_video', 
        'start_annots', 'end_annots',
        'start_test', 'end_test', 'status_test',
        'start_hsm', 'end_hsm', 'status_hsm',
        'test_start_diff', 'test_end_diff',
        'hsm_start_diff', 'hsm_end_diff'
    ]].copy()

    video_details['diff_test_start'] = video_details['start_test'] - video_details['start_annots']
    video_details['diff_test_end'] = video_details['end_test'] - video_details['end_annots']
    video_details['diff_hsm_start'] = video_details['start_hsm'] - video_details['start_annots']
    video_details['diff_hsm_end'] = video_details['end_hsm'] - video_details['end_annots']

    video_details = video_details.sort_values('id_video')
    return video_details

def calcular_metricas_agregadas(df, metodo):
    """
    Calcula métricas agregadas de avaliação incluindo o New Overflow proposto por Han e Wu (2011)
    
    Args:
        df: DataFrame com os resultados
        metodo: string com o prefixo das colunas do método sendo avaliado
        
    Returns:
        Dicionário com todas as métricas calculadas
    """
    # Cálculo do New Overflow
    new_overflow_values = []
    for _, row in df.iterrows():
        annot_start, annot_end = row['start_annots'], row['end_annots']
        pred_start, pred_end = row[f'start_{metodo}'], row[f'end_{metodo}']
        annot_duration = annot_end - annot_start
        
        if annot_duration <= 0:
            new_overflow_values.append(0)
            continue
            
        intersection = max(0, min(annot_end, pred_end) - max(annot_start, pred_start))
        denominator = (pred_end - pred_start) * min(1, intersection)
        
        if denominator == 0:
            no_i = 1  # Máximo overflow quando não há interseção
        else:
            no_i = 1 - (annot_duration / denominator)
        
        new_overflow_values.append(max(0, min(1, no_i)))
    
    # Cálculo do overflow original (mantido para compatibilidade)
    overflow_values = [
        ((row[f'end_{metodo}'] - row[f'start_{metodo}']) -
         max(0, min(row['end_annots'], row[f'end_{metodo}']) - max(row['start_annots'], row[f'start_{metodo}']))) /
        (row['end_annots'] - row['start_annots']) if (row['end_annots'] - row['start_annots']) > 0 else 0
        for _, row in df.iterrows()
    ]
    
    return {
        'acuracia': (df[f'{metodo}_VP'].sum() + df[f'{metodo}_VN'].sum()) / len(df),
        'precisao': df[f'{metodo}_VP'].sum() / (df[f'{metodo}_VP'].sum() + df[f'{metodo}_FP'].sum()) if (df[f'{metodo}_VP'].sum() + df[f'{metodo}_FP'].sum()) > 0 else 0,
        'abrangencia': df[f'{metodo}_VP'].sum() / (df[f'{metodo}_VP'].sum() + df[f'{metodo}_FN'].sum()) if (df[f'{metodo}_VP'].sum() + df[f'{metodo}_FN'].sum()) > 0 else 0,
        'VP': df[f'{metodo}_VP'].sum(),
        'FP': df[f'{metodo}_FP'].sum(),
        'FN': df[f'{metodo}_FN'].sum(),
        'VN': df[f'{metodo}_VN'].sum(),
        'mae_fim': df[f'{metodo}_end_diff'].mean(),
        'mae_duracao': (df[f'end_{metodo}'] - df[f'start_{metodo}'] - (df['end_annots'] - df['start_annots'])).abs().mean(),
        'cobertura_media': np.mean([
            max(0, min(row['end_annots'], row[f'end_{metodo}']) - max(row['start_annots'], row[f'start_{metodo}'])) /
            (row['end_annots'] - row['start_annots']) if (row['end_annots'] - row['start_annots']) > 0 else 0
            for _, row in df.iterrows()
        ]),
        'overflow_medio': np.mean(overflow_values),  # Original
        'new_overflow_medio': np.mean(new_overflow_values),  # Nova métrica
        'media_harmonica': 2 * (np.mean([
            max(0, min(row['end_annots'], row[f'end_{metodo}']) - max(row['start_annots'], row[f'start_{metodo}'])) /
            (row['end_annots'] - row['start_annots']) if (row['end_annots'] - row['start_annots']) > 0 else 0
            for _, row in df.iterrows()
        ]) * (1 - np.mean(new_overflow_values))) / (
            np.mean([
                max(0, min(row['end_annots'], row[f'end_{metodo}']) - max(row['start_annots'], row[f'start_{metodo}'])) /
                (row['end_annots'] - row['start_annots']) if (row['end_annots'] - row['start_annots']) > 0 else 0
                for _, row in df.iterrows()
            ]) + (1 - np.mean(new_overflow_values))) if (np.mean([
                max(0, min(row['end_annots'], row[f'end_{metodo}']) - max(row['start_annots'], row[f'start_{metodo}'])) /
                (row['end_annots'] - row['start_annots']) if (row['end_annots'] - row['start_annots']) > 0 else 0
                for _, row in df.iterrows()
            ]) + (1 - np.mean(new_overflow_values))) > 0 else 0
    }

def generate_comparison_report():
    df = load_and_filter_data()
    tolerancia = 5
    
    # Cálculo das métricas
    df = calculate_metrics(df, 'test', tolerancia)
    df = calculate_metrics(df, 'hsm', tolerancia)
    
    # Verificação crítica
    if not verificar_integridade(df, 'test') or not verificar_integridade(df, 'hsm'):
        raise ValueError("Inconsistência detectada nas métricas!")
    
    video_details = generate_video_details(df, tolerancia)
    video_details.to_csv(VIDEO_RESULTS_PATH, index=False)

    metrics_test = calcular_metricas_agregadas(df, 'test')
    metrics_hsm = calcular_metricas_agregadas(df, 'hsm')

    metrics_test['f1_score'] = 2 * (metrics_test['precisao'] * metrics_test['abrangencia']) / (metrics_test['precisao'] + metrics_test['abrangencia']) if (metrics_test['precisao'] + metrics_test['abrangencia']) > 0 else 0
    metrics_hsm['f1_score'] = 2 * (metrics_hsm['precisao'] * metrics_hsm['abrangencia']) / (metrics_hsm['precisao'] + metrics_hsm['abrangencia']) if (metrics_hsm['precisao'] + metrics_hsm['abrangencia']) > 0 else 0

    # Cálculo da FCO
    media_harmonica_test = (2 * metrics_test['cobertura_media'] * (1 - metrics_test['overflow_medio'])) / (metrics_test['cobertura_media'] + (1 - metrics_test['overflow_medio']))
    media_harmonica_hsm = (2 * metrics_hsm['cobertura_media'] * (1 - metrics_hsm['overflow_medio'])) / (metrics_hsm['cobertura_media'] + (1 - metrics_hsm['overflow_medio']))

    comparison_df = pd.DataFrame({
        'Metrica': [
            'Acurácia', 'Precisão', 'Abrangência (Recall)', 'F1-score',
            'Verdadeiros Positivos (VP)', 'Falsos Positivos (FP)',
            'Falsos Negativos (FN)', 'Verdadeiros Negativos (VN)',
            'Erro Médio (segundos)',
            'Cobertura Média', 'Novo Transbordamento', 'Média Harmônica', 'Overflow Médio', 'Média Harmônica 1'  
        ],
        'Test_Detect': [
            metrics_test['acuracia'], metrics_test['precisao'], metrics_test['abrangencia'],
            metrics_test['f1_score'], metrics_test['VP'], metrics_test['FP'], metrics_test['FN'],
            metrics_test['VN'], metrics_test['mae_fim'],
            metrics_test['cobertura_media'], metrics_test['new_overflow_medio'],metrics_test['media_harmonica'],metrics_test['overflow_medio'], media_harmonica_test
        ],
        'HSM_Video_Summ': [
            metrics_hsm['acuracia'], metrics_hsm['precisao'], metrics_hsm['abrangencia'],
            metrics_hsm['f1_score'], metrics_hsm['VP'], metrics_hsm['FP'], metrics_hsm['FN'],
            metrics_hsm['VN'], metrics_hsm['mae_fim'],
            metrics_hsm['cobertura_media'], metrics_hsm['new_overflow_medio'],metrics_hsm['media_harmonica'], metrics_hsm['overflow_medio'], media_harmonica_hsm
        ]
    })

    comparison_df['Diferença_Percentual'] = (
        (comparison_df['Test_Detect'] - comparison_df['HSM_Video_Summ']) /
        comparison_df['HSM_Video_Summ'].replace(0, 1e-10)
    ) * 100

    for idx, row in comparison_df.iterrows():
        if "Positivos" in row['Metrica'] or "Negativos" in row['Metrica']:
            continue

        # Força tipo objeto para permitir strings formatadas
        comparison_df['Test_Detect'] = comparison_df['Test_Detect'].astype(object)
        comparison_df['HSM_Video_Summ'] = comparison_df['HSM_Video_Summ'].astype(object)
        comparison_df['Diferença_Percentual'] = comparison_df['Diferença_Percentual'].astype(object)

        for col in ['Test_Detect', 'HSM_Video_Summ', 'Diferença_Percentual']:
            value = row[col]
            if isinstance(value, (float, int)):
                if col != 'Diferença_Percentual' and 0 <= value <= 1:
                    comparison_df.at[idx, col] = f"{value:.2%}"
                else:
                    comparison_df.at[idx, col] = f"{value:.2f}"

        # Força tipo objeto para permitir strings formatadas
        comparison_df['Test_Detect'] = comparison_df['Test_Detect'].astype(object)
        comparison_df['HSM_Video_Summ'] = comparison_df['HSM_Video_Summ'].astype(object)
        comparison_df['Diferença_Percentual'] = comparison_df['Diferença_Percentual'].astype(object)

    comparison_df.to_csv(COMPARISON_OUTPUT_PATH, index=False)

    return comparison_df, video_details

if __name__ == "__main__":
    report, details = generate_comparison_report()
    
    # Verificação adicional
    print("\nVídeos incluídos na análise:")
    print(details['id_video'].unique())
    
    # Classificação dos vídeos (mesmo código anterior)
    ambos_acertaram = details[(details['status_test'] == 'VP') & (details['status_hsm'] == 'VP')]
    test_acertou_hsm_errou = details[(details['status_test'] == 'VP') & (details['status_hsm'] != 'VP')]
    hsm_acertou_test_errou = details[(details['status_test'] != 'VP') & (details['status_hsm'] == 'VP')]
    ambos_erraram = details[(details['status_test'] != 'VP') & (details['status_hsm'] != 'VP')]


    print("\nResumo por categorias:")
    print(f"✓ Ambos acertaram: {len(ambos_acertaram)} vídeos")
    print(f"✓ Test-Detect acertou, HSM-Video-Summ errou: {len(test_acertou_hsm_errou)} vídeos")
    print(f"✓ HSM-Video-Summ acertou, Test-Detect errou: {len(hsm_acertou_test_errou)} vídeos")
    print(f"✗ Ambos erraram: {len(ambos_erraram)} vídeos")