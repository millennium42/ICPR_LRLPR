"""
Módulo de Configuração (config.py)
----------------------------------
Este arquivo centraliza todas as constantes, caminhos de diretórios e
configurações padrão para o treinamento do modelo SwinFIR.

Objetivo:
    - Facilitar a manutenção: Se um caminho mudar, altera-se apenas aqui.
    - Adaptar para Hardware: Configurações padrão ajustadas para CPU (Intel i5).
    - Servir de base para a geração dos arquivos YAML exigidos pelo BasicSR.

Autor: Millennium (para ICPR 2026 LRLPR)
"""

import os

# =============================================================================
# 1. DEFINIÇÃO DE CAMINHOS DO SISTEMA (PATHS)
# =============================================================================

# Obtém o diretório onde este arquivo (config.py) está localizado.
# Isso torna o software portátil (funciona em qualquer pasta).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Estrutura de Pastas de Dados
# raw: Onde você coloca as pastas extraídas do ZIP (Scenario-A, etc.)
DATA_RAW = os.path.join(BASE_DIR, 'data', 'raw')

# processed: Onde o script salvará as imagens limpas e organizadas (HR/LR)
DATA_PROCESSED = os.path.join(BASE_DIR, 'data', 'processed')

# Estrutura de Pastas do Modelo e Experimentos
# models: Onde o código fonte do SwinFIR será baixado
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# experiments: Onde logs, checkpoints (.state/.pth) e imagens de validação serão salvos
# Nota: O nome 'train_LRLPR_SwinFIR_x4' define a subpasta do experimento.
EXP_NAME = 'train_LRLPR_SwinFIR_x4'
EXP_DIR = os.path.join(BASE_DIR, 'experiments', EXP_NAME)

# Repositório Oficial do SwinFIR (usado na instalação)
SWINFIR_REPO = "https://github.com/Zdafeng/SwinFIR.git"


# =============================================================================
# 2. CONFIGURAÇÃO PADRÃO DO MODELO (TEMPLATE YAML)
# =============================================================================
# Este dicionário python será convertido para um arquivo .yml que o BasicSR entende.
# As configurações abaixo foram OTIMIZADAS PARA CPU INTEL I5 e 12GB RAM.

DEFAULT_YAML_CONFIG = {
    # Nome do experimento (aparece nos logs)
    'name': EXP_NAME,
    
    # Tipo do Modelo (Classe interna do BasicSR/SwinFIR)
    'model_type': 'SwinFIRModel',
    
    # Escala de Super-Resolução (4x é o padrão da competição LRLPR)
    'scale': 4,
    
    # Número de GPUs: 0 força o uso da CPU (PyTorch)
    'num_gpu': 0,
    
    # Semente para reprodutibilidade (resultados iguais se rodar de novo)
    'manual_seed': 0,

    # --- Configuração dos Datasets (Treino e Validação) ---
    'datasets': {
        'train': {
            'name': 'train_dataset',
            'type': 'PairedImageDataset', # Dataset de pares (HR + LR)
            
            # Caminhos para as imagens processadas (definidos acima)
            'dataroot_gt': os.path.join(DATA_PROCESSED, 'HR'),
            'dataroot_lq': os.path.join(DATA_PROCESSED, 'LR'),
            
            'filename_tmpl': '{}', # Template de nome (padrão)
            
            # Backend: 'disk' é mais lento que 'lmdb', mas mais seguro e fácil de configurar
            'io_backend': {'type': 'disk'},
            
            # Tamanho do recorte da imagem para treino (Patch Size)
            # 128px é um bom equilíbrio. Se estourar a RAM, reduza para 96 ou 64.
            'gt_size': 128,
            
            # Data Augmentation (Aumenta a variedade dos dados)
            'use_hflip': True,    # Inverter horizontalmente
            'use_rot': True,      # Rotações
            'use_shuffle': True,  # Embaralhar dados
            
            # --- OTIMIZAÇÃO CRÍTICA PARA CPU ---
            # num_worker_per_gpu: Quantos processos paralelos carregam dados.
            # Seu i5 tem 2 núcleos físicos (4 threads). Usar 2 é seguro.
            'num_worker_per_gpu': 2,
            
            # batch_size_per_gpu: Quantas imagens processar por vez.
            # Em GPU usamos 32. Na CPU, isso travaria o PC. 
            # 4 é conservador. Se ficar muito lento, tente 8. Se travar, use 2.
            'batch_size_per_gpu': 4,
            
            'dataset_enlarge_ratio': 1,
            'prefetch_mode': None
        },
        'val': {
            'name': 'val_dataset',
            'type': 'PairedImageDataset',
            'dataroot_gt': os.path.join(DATA_PROCESSED, 'HR'),
            'dataroot_lq': os.path.join(DATA_PROCESSED, 'LR'),
            'io_backend': {'type': 'disk'}
        }
    },

    # --- Arquitetura da Rede Neural (SwinFIR) ---
    # Não alterar estes parâmetros a menos que saiba exatamente o que faz.
    # Eles definem o tamanho e a complexidade da rede.
    'network_g': {
        'type': 'SwinFIR',
        'upscale': 4,
        'in_chans': 3,
        'img_size': 32, # Tamanho base de entrada (LR)
        'window_size': 8,
        'img_range': 1.0,
        'depths': [6, 6, 6, 6, 6, 6],
        'embed_dim': 180,
        'num_heads': [6, 6, 6, 6, 6, 6],
        'mlp_ratio': 2,
        'upsampler': 'pixelshuffle',
        'resi_connection': '1conv'
    },

    # --- Definição de Caminhos Absolutos para o BasicSR ---
    'path': {
        'pretrain_network_g': None, # Nenhum modelo pré-treinado inicial
        'strict_load_g': True,
        'resume_state': None,       # Será preenchido automaticamente pela lógica de "Resume"
        
        # Caminhos absolutos baseados nas variáveis do topo do arquivo
        'experiments_root': EXP_DIR,
        'models': os.path.join(EXP_DIR, 'models'),
        'training_states': os.path.join(EXP_DIR, 'training_states'),
        'log': EXP_DIR,
        'visualization': os.path.join(EXP_DIR, 'visualization')
    },

    # --- Configurações do Treinador (Optimizer & Scheduler) ---
    'train': {
        'ema_decay': 0.999, # Exponential Moving Average (estabiliza o treino)
        'optim_g': {
            'type': 'Adam',
            'lr': 2e-4,       # Taxa de aprendizado (Learning Rate)
            'weight_decay': 0,
            'betas': [0.9, 0.99]
        },
        'scheduler': {
            'type': 'MultiStepLR',
            'milestones': [25000, 40000], # Quando reduzir a taxa de aprendizado
            'gamma': 0.5
        },
        'total_iter': 50000, # Total de passos de treino
        'warmup_iter': -1,   # Sem aquecimento
        
        # Função de Perda (Loss): L1 Loss é padrão para Super-Resolução
        'pixel_opt': {
            'type': 'L1Loss',
            'loss_weight': 1.0,
            'reduction': 'mean'
        },
        
        # Frequência de Log (Print na tela)
        # Setado em 10 para\ ver progresso rápido na CPU lenta
        'print_freq': 10,
        
        # Frequência de Salvamento Automático (Checkpoints)
        # Salva o estado a cada 500 iterações (segurança contra crashes)
        'save_checkpoint_freq': 500,
        
        # Tensorboard consome recursos. Desativado para economizar RAM/CPU.
        'use_tb_logger': False
    },

    # --- Configurações de Validação ---
    'val': {
        'val_freq': 1000, # Validar a cada 1000 iterações
        'save_img': True  # Salvar imagens de resultado para inspeção visual
    },

    # --- Configurações de Log ---
    'logger': {
        'print_freq': 10,
        'save_checkpoint_freq': 500,
        'use_tb_logger': False
    }
}