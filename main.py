"""
Software Principal (main.py) - ICPR 2026 LRLPR
----------------------------------------------
Este é o ponto de entrada (Entry Point) da aplicação.

Responsabilidades:
    1. Exibir o Menu Principal (CLI).
    2. Receber o input do usuário.
    3. Orquestrar chamadas para os módulos especializados:
       - environment.py (Instalação)
       - data_manager.py (Limpeza de Dados)
       - SwinFIR (Execução do treino via subprocesso)

Arquitetura:
    O main.py não "sabe" como limpar dados ou instalar bibliotecas.
    Ele apenas pede para os módulos fazerem isso.

Autor: Millennium (para ICPR 2026 LRLPR)
"""

import os
import sys
import yaml
import glob
import subprocess
import time

# --- IMPORTAÇÃO DOS MÓDULOS LOCAIS ---
# Aqui conectamos todas as peças do quebra-cabeça que criamos.
import config
import environment
import data_manager
import utils

def run_training_process(resume=False):
    """
    Prepara e executa o processo de treinamento.
    
    Args:
        resume (bool): Se True, busca o último checkpoint para continuar.
                       Se False, inicia do zero.
    """
    utils.print_header("PREPARAÇÃO PARA TREINAMENTO")

    # 1. Garantia de Dados
    # Antes de treinar, sempre verificamos se os dados estão prontos e limpos.
    data_manager.sanitize_dataset()
    
    # 2. Gestão de Configuração (YAML)
    print("\n📝 Gerando arquivo de configuração de treino...")
    yaml_path = os.path.join(config.BASE_DIR, 'options.yml')
    
    # Carregamos a configuração padrão definida no config.py
    # Usamos .copy() para não alterar a variável original na memória
    current_config = config.DEFAULT_YAML_CONFIG.copy()

    # --- Lógica de Retomada (Resume) ---
    if resume:
        print("🔄 Buscando checkpoints anteriores...")
        states_dir = current_config['path']['training_states']
        
        # Verifica se a pasta existe e procura arquivos .state
        if os.path.exists(states_dir):
            list_of_states = glob.glob(os.path.join(states_dir, '*.state'))
            
            if list_of_states:
                # Encontra o arquivo com o maior número (ex: 500.state)
                # split('.')[0] pega o nome, int() converte para número para comparar
                latest_state = max(list_of_states, key=lambda x: int(os.path.basename(x).split('.')[0]))
                
                # Atualiza a configuração para apontar para este arquivo
                current_config['path']['resume_state'] = latest_state
                print(f"✅ Checkpoint encontrado! Retomando de: {os.path.basename(latest_state)}")
            else:
                print("⚠️  Aviso: Pasta existe, mas está vazia. Iniciando do zero.")
        else:
            print("⚠️  Aviso: Nenhum treino anterior encontrado. Iniciando do zero.")
    
    # Salva o arquivo .yml físico que o SwinFIR vai ler
    with open(yaml_path, 'w') as f:
        yaml.dump(current_config, f)
    print(f"📄 Configuração salva em: {yaml_path}")

    # 3. Garantia do Launcher
    # Cria o arquivo run_local.py caso ele tenha sido deletado
    environment.create_launcher()
    
    # 4. Execução do Processo
    utils.print_header("INICIANDO MOTOR SWINFIR (CPU)")
    print("ℹ️  Para interromper o treino, pressione Ctrl+C")
    print("ℹ️  O modelo salvará o progresso automaticamente.\n")
    
    # Mudamos para a pasta do modelo para que os imports relativos funcionem
    os.chdir(os.path.join(config.MODELS_DIR, 'swinfir'))
    
    # Montamos o comando: python run_local.py -opt "caminho/do/options.yml"
    cmd = f"{sys.executable} run_local.py -opt \"{yaml_path}\""
    
    try:
        # subprocess.run executa o comando e espera ele terminar
        # shell=True permite usar comandos do sistema
        subprocess.run(cmd, shell=True)
    except KeyboardInterrupt:
        print("\n\n⏹️  TREINAMENTO INTERROMPIDO PELO USUÁRIO.")
        print("   O último checkpoint salvo (se houver) está seguro.")
    except Exception as e:
        print(f"\n❌ Erro inesperado durante execução: {e}")
    finally:
        # Importante: Voltar para a pasta raiz ao terminar ou se der erro
        os.chdir(config.BASE_DIR)
        utils.pause()

def edit_settings():
    """
    Interface simples para editar configurações críticas sem abrir o código.
    """
    utils.print_header("EDIÇÃO DE HIPERPARÂMETROS")
    
    # Carrega valores atuais da memória (do config.py)
    cfg = config.DEFAULT_YAML_CONFIG
    
    print(f"Configurações Atuais (Otimizadas para CPU):")
    print(f"1. Batch Size (Lote):  {cfg['datasets']['train']['batch_size_per_gpu']} (Recomendado: 2-4)")
    print(f"2. Workers (CPU):      {cfg['datasets']['train']['num_worker_per_gpu']} (Recomendado: 2)")
    print(f"3. Iterações Totais:   {cfg['train']['total_iter']}")
    print("-" * 30)
    print("Nota: Edições aqui são temporárias para a próxima execução.")
    print("Para mudar permanentemente, edite o arquivo 'config.py'.")
    
    utils.pause()

def main_menu():
    """
    Loop principal do programa. Exibe o menu e processa escolhas.
    """
    while True:
        utils.clear_screen()
        print("========================================")
        print("   ICPR 2026 LRLPR - SWINFIR MANAGER    ")
        print("        (Versão Local - CPU)            ")
        print("========================================")
        
        # Verifica hardware na inicialização do menu para informar o usuário
        utils.check_hardware_warning()
        print("----------------------------------------")
        
        print("1. [INSTALAÇÃO] Configurar Ambiente e Dependências")
        print("2. [TREINO]     Iniciar Treinamento (Do Zero)")
        print("3. [TREINO]     Retomar Treinamento (Resume)")
        print("4. [CONFIG]     Ver Parâmetros de Treino")
        print("5. [DADOS]      Forçar Sanitização do Dataset")
        print("0. Sair")
        print("----------------------------------------")
        
        choice = input("Digite sua opção: ")
        
        if choice == '1':
            utils.clear_screen()
            environment.prepare_environment()
            utils.pause()
            
        elif choice == '2':
            run_training_process(resume=False)
            
        elif choice == '3':
            run_training_process(resume=True)
            
        elif choice == '4':
            edit_settings()
            
        elif choice == '5':
            utils.clear_screen()
            data_manager.sanitize_dataset()
            utils.pause()
            
        elif choice == '0':
            print("\nSaindo... Boa sorte na competição! 🚀")
            break
            
        else:
            print("\n❌ Opção inválida!")
            time.sleep(1)

if __name__ == "__main__":
    # Verifica se estamos rodando o arquivo diretamente
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\nPrograma fechado forçadamente.")