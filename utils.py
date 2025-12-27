"""
Módulo de Utilitários (utils.py)
--------------------------------
Contém funções auxiliares genéricas que dão suporte à interface do usuário
e operações do sistema operacional.

Objetivo:
    - Separar a lógica de "Interface" (UI) da lógica de "Negócio".
    - Fornecer ferramentas comuns (limpar tela, cabeçalhos) para outros módulos.

Autor: Assistente (para ICPR 2026 LRLPR)
"""

import os
import platform
import sys

def clear_screen():
    """
    Limpa o terminal de forma compatível com múltiplos sistemas operacionais.
    - Windows: usa 'cls'
    - Linux/Mac: usa 'clear'
    """
    # Verifica o nome do sistema operacional (nt = Windows)
    command = 'cls' if os.name == 'nt' else 'clear'
    os.system(command)

def print_header(title):
    """
    Imprime um cabeçalho estilizado para separar seções visualmente.
    
    Args:
        title (str): O título a ser exibido.
    """
    width = 60
    print("\n" + "#" * width)
    print(f"{title.center(width)}")
    print("#" * width + "\n")

def check_hardware_warning():
    """
    Verifica se o hardware pode ser um problema e emite avisos amigáveis.
    Focado no cenário de CPU Intel i5.
    """
    # Tenta detectar se há CUDA (Nvidia) disponível via PyTorch, se instalado.
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    print("🔍 [Hardware Check] Verificando ambiente...")
    
    if not has_cuda:
        print("⚠️  AVISO: Nenhuma GPU NVIDIA detectada (CUDA).")
        print("   - O software rodará em modo CPU (Processador).")
        print("   - O treino será SIGNIFICATIVAMENTE mais lento.")
        print("   - Recomendado: Batch Size = 2 ou 4.")
    else:
        print("✅ GPU NVIDIA Detectada! O treino será acelerado.")

def pause():
    """
    Pausa a execução até o usuário pressionar Enter.
    Útil para ler logs antes de limpar a tela.
    """
    if os.name == 'nt':
        os.system('pause')
    else:
        input("\nPressione [Enter] para continuar...")