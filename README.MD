# 🚀 Solução de Treinamento SwinFIR - ICPR 2026 LRLPR

**Autor:** Pablo Belinaso Millani (Millennium)  
**Contexto:** Competição Internacional de Reconhecimento de Padrões (ICPR 2026)  
**Tarefa:** Super-Resolução de Placas de Veículos de Baixa Resolução (Low-Resolution License Plate Recognition).

---

## 🎯 Objetivo e Foco

Desenvolvi este software para automatizar e estabilizar o treinamento do modelo **SwinFIR** (Swin Transformer for Image Restoration). O nosso foco é realizar o *upscaling* (4x) de imagens de placas degradadas (32x32px) para alta resolução (128x128px), permitindo que sistemas de OCR subsequentes consigam ler os caracteres.

Devido às limitações de hardware local (treinamento em CPU Intel i5), projetei esta arquitetura para ser **robusta a falhas**, **modular** e **otimizada para baixo consumo de memória**.

---

## 🧠 Processo Lógico e Arquitetura

Para evitar o "código espaguete" e facilitar a manutenção por qualquer membro da equipe, adotei uma arquitetura modular baseada em responsabilidade única:

1.  **Orquestração (`main.py`):** Atua apenas como interface (CLI) e gerenciador de fluxo. Não contém lógica pesada.
2.  **Infraestrutura (`environment.py`):** Resolve o problema clássico de dependências. Ele instala o PyTorch, clona o repositório do SwinFIR e, crucialmente, gera o `run_local.py` para corrigir erros de *import path* do Python.
3.  **Engenharia de Dados (`data_manager.py`):** O coração da estabilidade. Ele não apenas lê as imagens, mas aplica **Sanitização Ativa**:
    * *Smart Padding:* Se a imagem LR for menor que 32px, adiciona bordas pretas (evita crash da rede).
    * *Scale Enforcement:* Garante matematicamente que a imagem HR seja exatamente 4x a LR (evita erros de tensor mismatch).
4.  **Configuração Centralizada (`config.py`):** Elimina "números mágicos" espalhados pelo código. Tudo (caminhos, hiperparâmetros, batch size) é controlado aqui.

---

## 🔄 Fluxo de Dados (Pipeline)

O dado percorre o seguinte caminho dentro da solução:

1.  **Ingestão:** Imagens brutas (`Scenario-A`, etc.) são colocadas em `data/raw/`.
2.  **Sanitização:** O `data_manager.py` varre as pastas, corrige dimensões e salva uma cópia limpa e plana (sem subpastas complexas) em `data/processed/HR` e `data/processed/LR`.
3.  **Carregamento:** O `BasicSR` (framework base) lê as imagens processadas do disco.
4.  **Treinamento:** O modelo SwinFIR processa em *mini-batches* (otimizados para CPU).
5.  **Checkpoint:** O estado do treino é salvo automaticamente em `experiments/.../training_states` a cada X iterações.

---

## 🛠️ Instalação e Uso

### Pré-requisitos
* Ubuntu/Linux (Recomendado) ou Windows.
* Python 3.8+.
* Recomendo fortemente o uso de **venv**.

### Passo a Passo

1.  **Clone/Copie este repositório.**
2.  **Crie e Ative o Ambiente Virtual:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
    2.1 **(Via Miniconda)**

        Recomendamos o uso do [Miniconda] para isolar o ambiente e evitar problemas com o Python do sistema (especialmente no Ubuntu 24.04+ que removeu o Python 3.10).

        ### 2.1.1 Pré-requisitos
        Certifique-se de ter o [Miniconda](https://docs.conda.io/en/latest/miniconda.html) instalado:
        ```bash
        # Se não tiver, instale rapidamente:
        wget [https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh](https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh)
        bash Miniconda3-latest-Linux-x86_64.sh

3.  **Instale os Requisitos Básicos:**
    *Para CPU (recomendado para i5):*
    ```bash
    pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
    pip install -r requirements.txt
    ```
4.  **Coloque os Dados:**
    Extraia o zip do dataset em: `ICPR_LRLPR_Software/data/raw/`
5.  **Execute:**
    ```bash
    python main.py
    ```

Siga o menu interativo:
* Opção **1**: Para instalação inicial do SwinFIR.
* Opção **2**: Para iniciar o treino do zero.
* Opção **3**: Para retomar caso o PC tenha desligado.

---

## ⚠️ Erros Comuns e Soluções (Troubleshooting)

**1. `ModuleNotFoundError: No module named 'cv2'`**
* **Causa:** Você tentou rodar o `main.py` sem instalar as dependências ou sem ativar a venv.
* **Solução:** Rode `pip install -r requirements.txt` dentro da venv.

**2. `O computador travou ou ficou muito lento.`**
* **Causa:** O *Batch Size* está muito alto para a sua RAM/CPU.
* **Solução:** Abra o arquivo `config.py` e altere `'batch_size_per_gpu': 4` para `2`.

**3. `RuntimeError: size mismatch`**
* **Causa:** Imagens no dataset original com tamanhos inconsistentes.
* **Solução:** Escolha a opção **5 (Forçar Sanitização)** no menu principal. O meu script `data_manager.py` vai corrigir isso automaticamente.

**4. `KeyError: SwinFIRModel`**
* **Causa:** O Python não está encontrando a pasta do modelo.
* **Solução:** Escolha a opção **1** no menu novamente. Isso vai regenerar o `run_local.py` e registrar os módulos corretamente.

---

## ❓ FAQ (Perguntas Frequentes)

**Q: Por que o treino é tão lento?**
R: Estamos rodando uma rede neural profunda (Transformer) em uma CPU (i5-4200U). Não temos aceleração CUDA. A velocidade esperada é baixa, mas o resultado será consistente. Tenham paciência.

**Q: Posso usar uma GPU se eu tiver?**
R: Sim! O código detecta automaticamente. Se tiver uma NVIDIA, basta instalar o PyTorch com CUDA e mudar `'num_gpu': 1` no arquivo `config.py`.

**Q: Onde estão os modelos treinados (.pth)?**
R: Eles são salvos automaticamente na pasta: `experiments/train_LRLPR_SwinFIR_x4/models/`.

**Q: Como retomo o treino se a luz cair?**
R: O sistema tem **Auto-Resume**. Basta abrir o software e escolher a Opção 3. Ele busca o último arquivo `.state` salvo e continua exatamente de onde parou.

---

### Estrutura de Pastas Esperada

```text
ICPR_LRLPR_Software/
├── config.py           # Ajustes finos
├── data_manager.py     # Script de limpeza
├── environment.py      # Script de instalação
├── main.py             # Menu principal
├── utils.py            # Funções de tela
├── requirements.txt    # Lista de libs
├── data/
│   └── raw/            # Jogue as pastas do ZIP aqui
└── experiments/        # Aqui estarão seus resultados