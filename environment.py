"""
Módulo de Ambiente (environment.py)
-----------------------------------
Responsável pela preparação do sistema operacional e das dependências Python.

Este módulo atua como um "Instalador Inteligente". Ele verifica se as
ferramentas necessárias existem, clona repositórios externos e configura
o ambiente de execução para evitar erros de 'ModuleNotFoundError'.

Funcionalidades Principais:
1. Instalação automática de bibliotecas (PyTorch, BasicSR, etc.).
2. Setup do SwinFIR (Clone + setup.py develop).
3. Criação do 'Launcher' (gatilho) que corrige os caminhos de importação.

Autor: Millennium (para ICPR 2026 LRLPR)
"""

import os
import sys
import subprocess
import config  # Importa as configurações para saber onde instalar as coisas

def run_command(command, description):
    """
    Executa um comando no terminal do sistema (shell) e verifica erros.
    
    Args:
        command (str): O comando a ser executado.
        description (str): Texto descritivo para mostrar ao usuário.
    """
    print(f"⚙️  Executando: {description}...")
    try:
        # check=True lança uma exceção se o comando falhar (código != 0)
        subprocess.check_call(command, shell=True)
        print(f"✅  Sucesso: {description}")
    except subprocess.CalledProcessError as e:
        print(f"❌  ERRO FATAL ao executar: {description}")
        print(f"   Código de erro: {e.returncode}")
        print("   Verifique sua conexão com a internet ou permissões de arquivo.")
        sys.exit(1) # Interrompe o programa imediatamente para segurança

def install_dependencies():
    """
    Instala as bibliotecas Python necessárias via PIP.
    """
    print("\n" + "="*50)
    print("📦  VERIFICANDO E INSTALANDO DEPENDÊNCIAS")
    print("="*50)

    # Lista de pacotes essenciais.
    # Nota: 'torch' sem sufixo geralmente instala a versão compatível com o sistema.
    # Como estamos num i5 (CPU), ele instalará a versão CPU ou CUDA (que funcionará na CPU).
    packages = [
        "torch torchvision torchaudio",  # Core do Deep Learning
        "basicsr",                       # Framework base do SwinFIR
        "timm",                          # Modelos de visão computacional
        "pyyaml",                        # Leitura de configurações .yml
        "tqdm",                          # Barras de progresso
        "opencv-python",                 # Processamento de imagem
        "lmdb"                           # Banco de dados (opcional, mas bom ter)
    ]

    for pkg in packages:
        # sys.executable garante que usamos o mesmo Python que está rodando este script
        cmd = f"{sys.executable} -m pip install {pkg}"
        run_command(cmd, f"Instalação de {pkg}")

def setup_swinfir():
    """
    Baixa o código fonte do SwinFIR e o registra como um pacote Python local.
    Isso é crucial para que o comando 'from swinfir.archs import ...' funcione.
    """
    print("\n" + "="*50)
    print("🏗️  CONFIGURANDO O MODELO SWINFIR")
    print("="*50)

    # Caminho onde o SwinFIR será instalado: ./models/swinfir
    swin_path = os.path.join(config.MODELS_DIR, 'swinfir')

    # 1. Clonar Repositório (se não existir)
    if not os.path.exists(swin_path):
        print(f"📂 Diretório não encontrado. Clonando repositório oficial...")
        clone_cmd = f"git clone {config.SWINFIR_REPO} {swin_path}"
        run_command(clone_cmd, "Clonagem do SwinFIR (Git)")
    else:
        print(f"⚡ Repositório SwinFIR já existe em: {swin_path}")

    # 2. Instalar dependências específicas do SwinFIR (requirements.txt)
    req_file = os.path.join(swin_path, 'requirements.txt')
    if os.path.exists(req_file):
        run_command(
            f"{sys.executable} -m pip install -r {req_file}", 
            "Instalação de requisitos internos do SwinFIR"
        )

    # 3. Executar 'setup.py develop'
    # Isso cria links simbólicos no Python para que a pasta 'swinfir' seja vista como uma biblioteca.
    # É aqui que a mágica acontece para evitar erros de importação.
    print("🔧 Registrando SwinFIR no ambiente Python (Setup Develop)...")
    
    # Mudamos o diretório de trabalho temporariamente para rodar o setup
    original_cwd = os.getcwd()
    try:
        os.chdir(swin_path)
        setup_cmd = f"{sys.executable} setup.py develop"
        run_command(setup_cmd, "Registro do Pacote SwinFIR")
    finally:
        # Sempre volta para o diretório original, mesmo se der erro
        os.chdir(original_cwd)

def create_launcher():
    """
    Gera o arquivo 'run_local.py' dinamicamente.
    
    Este arquivo é um 'wrapper' (invólucro). Ele serve para:
    1. Adicionar o diretório atual ao PATH do sistema.
    2. Importar forçosamente os módulos do SwinFIR antes do treino começar.
    3. Chamar a pipeline de treino do BasicSR.
    
    Por que gerar via código? Para garantir que ele sempre exista e esteja atualizado.
    """
    print("\n📝 Gerando script de lançamento (Launcher)...")
    
    launcher_path = os.path.join(config.MODELS_DIR, 'swinfir', 'run_local.py')
    
    # Conteúdo do script Python que será criado
    launcher_content = """
import os
import sys
import argparse

# 1. Adiciona o diretório atual (onde este script está) ao path do Python
# Isso permite que o Python "enxergue" a pasta swinfir como um módulo
sys.path.append(os.getcwd())

print("🌍 [Launcher] Inicializando ambiente de treino...")

try:
    # 2. Importação Explícita (O Segredo)
    # Ao importar isso, o BasicSR registra as classes do SwinFIR no seu registro interno.
    # Sem isso, ele daria o erro "KeyError: SwinFIRModel".
    from swinfir.models import swinfir_model
    from swinfir.archs import swinfir_arch
    print("✅ [Launcher] Módulos SwinFIR carregados e registrados.")
except Exception as e:
    print(f"⚠️ [Launcher] Aviso: Falha na importação explícita: {e}")
    print("   Tentando prosseguir mesmo assim...")

# 3. Importar a pipeline de treino oficial
from basicsr.train import train_pipeline

if __name__ == '__main__':
    # Parse básico de argumentos para aceitar a flag '-opt' (arquivo de configuração)
    # O BasicSR espera receber os argumentos via sys.argv, mas podemos ajudar
    # garantindo que o diretório de trabalho é o correto.
    root_path = os.getcwd()
    
    print(f"🚀 [Launcher] Iniciando Pipeline na raiz: {root_path}")
    train_pipeline(root_path)
"""
    
    # Escrever o arquivo
    try:
        with open(launcher_path, 'w') as f:
            f.write(launcher_content)
        print(f"✅ Launcher criado com sucesso em: {launcher_path}")
    except IOError as e:
        print(f"❌ Erro ao criar launcher: {e}")

def prepare_environment():
    """
    Função Facade (Fachada) que chama todas as etapas na ordem correta.
    Esta é a única função que o main.py precisa chamar.
    """
    install_dependencies()
    setup_swinfir()
    create_launcher()
    print("\n✅ AMBIENTE 100% PREPARADO PARA EXECUÇÃO.")

# Bloco de teste isolado
if __name__ == "__main__":
    prepare_environment()