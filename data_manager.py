"""
Módulo de Gestão de Dados (data_manager.py)
-------------------------------------------
Responsável pela ingestão, sanitização e organização do dataset.

Este módulo resolve os dois problemas mais comuns que causam falhas no treino:
1. 'RuntimeError: Calculated size mismatch': Resolvido pela função de Padding.
2. 'ValueError: Scale mismatch': Resolvido pela função de Redimensionamento.

Dependências:
    - opencv-python (cv2): Para leitura e manipulação de imagens.
    - pathlib: Para navegação robusta em sistemas de arquivos (Windows/Linux).
    - config: Para acessar os caminhos definidos no projeto.

Autor: Millennium (para ICPR 2026 LRLPR)
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm  # Barra de progresso profissional
import config  # Importa nossas configurações globais

def check_image_validity(img_path):
    """
    Verifica se uma imagem é válida e não está corrompida.
    """
    if not os.path.exists(img_path):
        return False
    try:
        # Tenta ler apenas o cabeçalho para validar
        img = cv2.imread(str(img_path))
        return img is not None
    except:
        return False

def sanitize_dataset(min_lr_size=32, scale=4):
    """
    Função principal de processamento.
    Lê os dados brutos (RAW), aplica correções e salva na pasta PROCESSED.
    
    Args:
        min_lr_size (int): Tamanho mínimo (altura ou largura) para a imagem LR.
                           O SwinFIR geralmente requer entradas >= 32px.
        scale (int): Fator de escala da Super-Resolução (Padrão 4x).
    """
    
    print("\n" + "="*50)
    print("🛡️  INICIANDO MOTOR DE SANITIZAÇÃO DE DADOS")
    print("="*50)
    
    # 1. Validação de Diretórios
    if not os.path.exists(config.DATA_RAW):
        print(f"❌ ERRO CRÍTICO: Pasta de dados brutos não encontrada:\n   -> {config.DATA_RAW}")
        print("   Por favor, coloque suas pastas (Scenario-A, etc.) lá dentro.")
        return

    # Cria as pastas de destino se não existirem (HR e LR)
    hr_destination = os.path.join(config.DATA_PROCESSED, 'HR')
    lr_destination = os.path.join(config.DATA_PROCESSED, 'LR')
    os.makedirs(hr_destination, exist_ok=True)
    os.makedirs(lr_destination, exist_ok=True)

    # 2. Descoberta de Arquivos (Crawler)
    print(f"🔍 Rastreando tracks em: {config.DATA_RAW}...")
    # Buscamos 'annotations.json' pois ele garante que estamos na pasta raiz de um track
    raw_path_obj = Path(config.DATA_RAW)
    tracks = list(raw_path_obj.rglob('annotations.json'))
    
    if not tracks:
        print("⚠️  AVISO: Nenhum arquivo 'annotations.json' encontrado.")
        print("   Verifique se a estrutura de pastas está correta (ex: data/raw/Scenario-A/...).")
        return

    print(f"📂 Encontrados {len(tracks)} diretórios de tracks válidos.")
    
    # Variáveis para estatísticas finais
    stats = {
        'total_processed': 0,
        'padded_count': 0,
        'resized_count': 0,
        'errors': 0
    }

    # 3. Loop de Processamento (com barra de progresso)
    for json_file in tqdm(tracks, desc="Processando Imagens", unit="track"):
        track_path = json_file.parent
        
        # --- Construção do Nome Único (Flattening) ---
        # Transformamos "data/raw/Scenario-A/Brazilian/track_001/..."
        # em "Scenario-A_Brazilian_track_001_..."
        try:
            parts = track_path.parts
            # Pega as últimas 3 partes do caminho para garantir unicidade
            # Exemplo: ('Scenario-A', 'Brazilian', 'track_0001')
            if len(parts) >= 3:
                # Usa união por underline para criar um nome de arquivo seguro
                scenario = parts[-3]
                plate_type = parts[-2]
                track_id = parts[-1]
                
                # Validação simples para evitar nomes de pasta estranhos
                if "Scenario" in scenario:
                    filename_prefix = f"{scenario}_{plate_type}_{track_id}"
                else:
                    # Fallback: usa apenas o nome da pasta do track se a estrutura for diferente
                    filename_prefix = track_path.name
            else:
                filename_prefix = track_path.name
        except Exception as e:
            filename_prefix = track_path.name

        # --- Processamento das Imagens do Track ---
        # Geralmente existem 5 pares (001 a 005), mas buscamos até 10 por segurança
        for i in range(1, 11): 
            # Define nomes esperados
            file_suffix = f"{i:03d}.png" # Ex: 001.png
            src_hr_path = track_path / f"hr-{file_suffix}"
            src_lr_path = track_path / f"lr-{file_suffix}"
            
            # Verifica se o par existe
            if not (src_hr_path.exists() and src_lr_path.exists()):
                continue
            
            try:
                # Leitura das imagens
                img_lr = cv2.imread(str(src_lr_path))
                img_hr = cv2.imread(str(src_hr_path))
                
                if img_lr is None or img_hr is None:
                    stats['errors'] += 1
                    continue

                # --- CORREÇÃO 1: SMART PADDING (LR < 32px) ---
                # Redes SwinFIR usando window_size=8 muitas vezes exigem input >= 32px
                h_lr, w_lr = img_lr.shape[:2]
                pad_h = max(0, min_lr_size - h_lr)
                pad_w = max(0, min_lr_size - w_lr)
                
                if pad_h > 0 or pad_w > 0:
                    # Adiciona borda preta (0,0,0) na direita e embaixo
                    img_lr = cv2.copyMakeBorder(
                        img_lr, 0, pad_h, 0, pad_w, 
                        cv2.BORDER_CONSTANT, value=[0, 0, 0]
                    )
                    stats['padded_count'] += 1
                
                # --- CORREÇÃO 2: ENFORCEMENT DE ESCALA (HR = 4x LR) ---
                # O tamanho da HR deve ser EXATAMENTE scale * tamanho_LR_atual
                # Se fizemos padding na LR, a HR esperada aumenta proporcionalmente.
                h_lr_new, w_lr_new = img_lr.shape[:2]
                expected_h_hr = h_lr_new * scale
                expected_w_hr = w_lr_new * scale
                
                h_hr, w_hr = img_hr.shape[:2]
                
                if h_hr != expected_h_hr or w_hr != expected_w_hr:
                    # Redimensiona a HR para casar com a matemática
                    # INTER_CUBIC é o padrão da indústria para redimensionamento de alta qualidade
                    img_hr = cv2.resize(
                        img_hr, (expected_w_hr, expected_h_hr), 
                        interpolation=cv2.INTER_CUBIC
                    )
                    stats['resized_count'] += 1

                # --- Salvamento ---
                final_name = f"{filename_prefix}_{file_suffix}"
                
                # Salva nas pastas 'processed' definidas no config.py
                cv2.imwrite(os.path.join(lr_destination, final_name), img_lr)
                cv2.imwrite(os.path.join(hr_destination, final_name), img_hr)
                
                stats['total_processed'] += 1

            except Exception as e:
                # Loga o erro mas não para o processo inteiro
                # print(f"Erro ao processar {src_lr_path}: {e}")
                stats['errors'] += 1
                continue

    # 4. Relatório Final
    print("\n✅ SANITIZAÇÃO CONCLUÍDA COM SUCESSO!")
    print("-" * 30)
    print(f"📊 Imagens Totais Geradas: {stats['total_processed']}")
    print(f"🛡️  Imagens Corrigidas (Padding <32px): {stats['padded_count']}")
    print(f"📐 Imagens Corrigidas (Erro de Escala): {stats['resized_count']}")
    print(f"⚠️  Erros de Leitura (Ignorados): {stats['errors']}")
    print("-" * 30)
    print(f"📁 Dados salvos em: {config.DATA_PROCESSED}")

# Bloco para teste isolado (se rodar 'python data_manager.py' direto)
if __name__ == "__main__":
    sanitize_dataset()