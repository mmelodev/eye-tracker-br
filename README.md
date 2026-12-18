# Eye Tracker BR

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1f425f.svg)
![Licença: MIT](https://img.shields.io/badge/Licen%C3%A7a-MIT-yellow.svg)
![Status: prova de conceito](https://img.shields.io/badge/status-prova%20de%20conceito-orange.svg)

Controle do cursor do mouse **pelo olhar**, usando apenas uma webcam comum, com **clique por piscada deliberada**.

O objetivo é acessibilidade: permitir que pessoas com mobilidade reduzida nas mãos operem o computador sem hardware especializado de eye tracking. Tudo roda localmente: nenhum frame da câmera sai da máquina.

> **Status:** prova de conceito em desenvolvimento ativo. Já dá para controlar o cursor e clicar, mas a precisão ainda não é suficiente para uso diário sem paciência. Veja [Limitações](#limitações) e [Pendências](#pendências-e-roadmap) antes de depender disso.

---

## Sumário

- [Origem do projeto](#origem-do-projeto)
- [Como funciona](#como-funciona)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Instalação](#instalação)
- [Uso](#uso)
- [Uso como biblioteca](#uso-como-biblioteca)
- [Resultados medidos](#resultados-medidos)
- [Pontos fortes](#pontos-fortes)
- [Limitações](#limitações)
- [Pendências e roadmap](#pendências-e-roadmap)
- [Como contribuir](#como-contribuir)
- [Privacidade](#privacidade)
- [Créditos e licença](#créditos-e-licença)

---

## Origem do projeto

Este projeto começou como um fork de [GazeTracking](https://github.com/antoinelame/GazeTracking), de Antoine Lamé, que detecta a pupila com **dlib** e limiarização de contorno e informa se a pessoa olha para a esquerda, direita ou centro.

Essa base se mostrou insuficiente para mover um cursor até um ponto específico da tela (ver [Resultados medidos](#resultados-medidos)). Por isso o projeto evoluiu em outra direção:

| | GazeTracking original | Eye Tracker BR |
|---|---|---|
| Detecção | dlib + limiarização da pupila | **MediaPipe Face Landmarker** (478 landmarks, com íris) |
| Saída | esquerda / direita / centro | **coordenada (x, y) na tela** |
| Calibração | limiar de binarização | **grade de 15 pontos + regressão ridge** |
| Movimento de cabeça | não tratado | **pose de cabeça entra no modelo** |
| Piscada | flag `is_blinking()` | **clique por piscada deliberada**, com classificador opcional treinado por pessoa |

A base dlib original continua no repositório como **legado opcional**, apenas para comparação (`--legacy`).

---

## Como funciona

```
webcam ──► MediaPipeGazeTracking ──► gaze_measurements() ──► features.build_vector()
                                                                       │
                cursor ◄── suavização ◄── curva de resposta ◄── ScreenCalibration (ridge)
                                                                       
webcam ──► EAR (abertura do olho) ──► BlinkTracker ──► BlinkIntentClassifier ──► clique
```

1. **Medida do olhar.** A posição da íris é medida em relação aos **cantos do olho** (referência anatômica estável), não a um recorte da imagem. O eixo vertical é normalizado pela largura do olho, que não muda quando a pálpebra desce.
2. **Features.** Razões de olhar de cada olho, termos polinomiais, pose de cabeça (pitch/yaw/roll), distância estimada pelo tamanho da íris e interações entre olhar e cabeça. Os grupos podem ser ligados e desligados em [features.py](gaze_tracking/features.py).
3. **Calibração.** A pessoa olha para 15 pontos na tela. Cada frame vira uma amostra; uma regressão ridge, com `alpha` escolhido por validação cruzada e descarte de amostras grosseiramente erradas, mapeia features para pixels.
4. **Cursor.** Mediana sobre as últimas leituras, curva de resposta que amortece o ruído perto do centro e suavização exponencial adaptativa.
5. **Clique.** O cursor congela enquanto o olho está fechado. O clique dispara por piscada longa (≥ 0,4 s) ou, se houver modelo treinado, quando um classificador logístico julga a piscada como deliberada.

---

## Estrutura do repositório

```
.
├── cursor_poc.py              # Aplicativo principal: controle do cursor pelo olhar + clique por piscada
├── coletar_piscadas.py        # Coleta piscadas rotuladas e treina o classificador de intenção
├── teste_precisao.html        # "Campo de Prova": página para medir a precisão do cursor
├── example.py                 # Demo do GazeTracking original (requer o extra [legacy])
├── gaze_tracking/
│   ├── __init__.py
│   ├── mediapipe_tracking.py  # Rastreador principal (MediaPipe)
│   ├── features.py            # Montagem do vetor de features
│   ├── screen_calibration.py  # Mapeamento olhar → tela (ridge + validação cruzada)
│   ├── blink_intent.py        # Detecção de piscada e classificador de intenção
│   ├── gaze_tracking.py       # [legado] Rastreador dlib original
│   ├── eye.py, pupil.py       # [legado] Isolamento do olho e detecção de pupila
│   ├── calibration.py         # [legado] Calibração do limiar de binarização
│   └── trained_models/
│       ├── face_landmarker.task                 # Modelo MediaPipe (~3,7 MB)
│       └── shape_predictor_68_face_landmarks.dat # [legado] Modelo dlib (~95 MB)
├── pyproject.toml
├── environment.yml            # [legado] Ambiente conda da base dlib
├── Dockerfile, build_and_run.sh # [legado] Container Linux da demo original
└── PRÉ PROJETO .docx          # Documento de pré-projeto (motivação e roadmap original)
```

---

## Instalação

Requer **Python 3.10+** e uma webcam. Desenvolvido e testado principalmente no **Windows 11**.

```shell
git clone https://github.com/mmelodev/eye-tracker-br.git
cd eye-tracker-br

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -e .
```

Com [uv](https://docs.astral.sh/uv/):

```shell
uv venv
uv pip install -e .
```

Extras opcionais:

```shell
pip install -e ".[dev]"     # ruff e pytest
pip install -e ".[legacy]"  # dlib, só para comparar com a base antiga
```

> **Sobre o dlib:** ele não é mais necessário. Instale o extra `legacy` apenas se for usar `--legacy` ou `example.py`. A instalação do dlib pode exigir CMake e um compilador C++, e pode não haver wheel para versões recentes do Python.

---

## Uso

### 1. Controle do cursor

```shell
python cursor_poc.py
```

Na primeira execução aparece a **calibração**: 15 pontos verdes em tela cheia, um de cada vez. Olhe fixamente para cada um **movendo só os olhos**. Leva cerca de 25 segundos. A calibração fica salva em `gaze_calibration_mediapipe.json` e é reaproveitada nas próximas execuções.

| Ação | Como |
|---|---|
| Mover o cursor | Olhar para o ponto desejado |
| Clicar | Fechar os olhos de propósito (≥ 0,4 s, ou conforme o classificador) |
| Pausar (failsafe) | Mover o mouse físico até o canto superior esquerdo |
| Sair | `ESC` na janela de vídeo |

Opções:

| Flag | Efeito |
|---|---|
| `--recalibrate` | Ignora a calibração salva e calibra de novo |
| `--legacy` | Usa a base dlib antiga (requer `.[legacy]`), com calibração separada |

A janela de vídeo mostra dados de diagnóstico: razões de olhar, alvo bruto, posição suavizada e um aviso quando a cabeça sai da pose vista na calibração.

**Dicas para uma boa calibração:** rosto bem iluminado e de frente, webcam centralizada acima do monitor, e a cabeça na mesma posição em que você vai usar depois.

### 2. Treinar o clique por piscada (opcional, recomendado)

```shell
python coletar_piscadas.py
```

Duas rodadas de cerca de 25 piscadas cada: uma **natural** e uma **deliberada**. O script treina um classificador e salva `blink_intent_model.json`, que o `cursor_poc.py` carrega automaticamente. Sem esse arquivo, o clique usa o limiar fixo de duração. Coletas novas se somam às anteriores (`blink_samples.json`).

### 3. Medir a precisão (Campo de Prova)

Abra `teste_precisao.html` no navegador, em tela cheia, com o `cursor_poc.py` rodando. A página mostra alvos, registra onde o clique caiu e gera um relatório de erro, inclusive indicando quando o problema é de calibração e não de ruído.

---

## Uso como biblioteca

```python
import cv2
from gaze_tracking import MediaPipeGazeTracking, ScreenCalibration

gaze = MediaPipeGazeTracking()
webcam = cv2.VideoCapture(0)

ret, frame = webcam.read()
gaze.refresh(frame)

gaze.horizontal_ratio()    # posição horizontal do olhar (cresce para a direita da imagem)
gaze.vertical_ratio()      # posição vertical do olhar (cresce para baixo)
gaze.head_pose()           # (pitch, yaw, roll) em radianos
gaze.depth_mm()            # distância estimada do rosto à câmera
gaze.is_blinking()         # olhos fechados (Eye Aspect Ratio)
gaze.gaze_measurements()   # dicionário com todas as medidas, entrada da calibração
gaze.annotated_frame()     # frame com íris e eixos dos olhos desenhados
```

`MediaPipeGazeTracking` mantém a interface pública do `GazeTracking` original (`is_left()`, `is_right()`, `is_center()`, `pupil_left_coords()` etc.), então código escrito para a biblioteca original funciona trocando a classe.

Para mapear para a tela, colete amostras com `ScreenCalibration.add_measurement(medidas, x, y)`, chame `fit()` e depois `map_measurements(medidas)`. Veja `run_calibration()` em [cursor_poc.py](cursor_poc.py) como referência.

---

## Resultados medidos

Medições feitas com o Campo de Prova durante o desenvolvimento, numa única máquina e numa única pessoa. Servem para comparar versões, **não** como garantia de desempenho.

| Métrica | Base dlib (original) | Base MediaPipe (atual) |
|---|---|---|
| Correlação alvo × clique, horizontal | 0,11 | **0,85** |
| Correlação alvo × clique, vertical | ~0,00 | **0,36** |
| Espalhamento das leituras | referência | **−55%** |
| Erro médio | 493 px | em medição |

Para referência, o estado da arte com webcam fica em torno de 139 px de erro médio.

---

## Pontos fortes

- **Sem hardware especial:** qualquer webcam serve.
- **Local e privado:** nada é enviado para a rede.
- **Instalação simples:** depende só de `mediapipe`, `opencv-python`, `numpy` e `pyautogui`, todos com wheels prontas.
- **Compensa movimento de cabeça:** a pose entra como feature, então o mapa não se perde ao menor movimento.
- **Calibração honesta:** o erro reportado vem de validação cruzada (dados não vistos), não do erro de treino. Também há relatório de erro por região da tela.
- **Clique pessoal:** o classificador de piscada aprende o gesto de cada pessoa com poucos minutos de coleta, e seus pesos são inspecionáveis.
- **Decisões documentadas no código:** os comentários explicam o porquê de cada constante e registram o que foi medido e descartado.
- **Ferramenta de medição incluída:** o Campo de Prova permite comparar mudanças com números, não com impressão.

## Limitações

- **Precisão vertical fraca.** O olho é uma fenda larga e baixa: a íris anda bem menos na vertical, e a correlação vertical (0,36) ainda é baixa. Alvos pequenos na vertical são difíceis.
- **Precisão geral ainda insuficiente** para alvos pequenos, como o "X" de fechar janela.
- **Sensível a iluminação, óculos e posição da webcam.** Reflexos e contraluz degradam a detecção.
- **Calibração por pessoa, webcam e resolução.** Mudar a resolução da tela invalida a calibração salva.
- **Só um monitor.** O mapeamento usa o monitor principal (`pyautogui.size()`).
- **Fadiga visual.** Uso prolongado com o olhar como ponteiro cansa; não há pausa automática ou modo de descanso.
- **Clique único apenas.** Não há clique direito, arrastar, rolagem nem duplo clique.
- **Testado em poucos ambientes**, principalmente Windows 11 com uma única pessoa.
- **Interface só por terminal e janelas OpenCV**, sem instalador ou interface gráfica.

---

## Pendências e roadmap

### Organização do repositório (prioritário para o open-source)

- [ ] Atualizar `pyproject.toml`: nome do pacote, autores e URLs ainda apontam para o projeto original.
- [ ] Remover do versionamento `blink_samples.json` e `blink_intent_model.json`. São dados pessoais de piscada e devem entrar no `.gitignore`, como já acontece com `gaze_calibration*.json`.
- [ ] Decidir se `PRÉ PROJETO .docx` e o backup devem ficar públicos; se sim, considerar convertê-los para Markdown em `docs/`.
- [ ] Tirar o modelo dlib de ~95 MB do repositório (download sob demanda ou Git LFS). Ele está perto do limite de 100 MB do GitHub e não é mais necessário por padrão.
- [ ] Atualizar ou aposentar `example.py`, `Dockerfile`, `build_and_run.sh` e `environment.yml`, que ainda usam a base dlib (o Docker hoje não instala o dlib, então a demo dele falha).
- [ ] Padronizar o idioma do código e das mensagens (hoje há português e inglês misturados).

### Qualidade

- [ ] Criar a suíte de testes: `pytest` está configurado, mas não há pasta `tests/`. Boas candidatas: `features.build_vector`, `ScreenCalibration.fit/load`, `blink_intent.extract_features`.
- [ ] CI no GitHub Actions rodando `ruff` e `pytest` em cada pull request.
- [ ] Testar em Linux e macOS.

### Funcionalidade

- [ ] Melhorar a precisão vertical.
- [ ] Recalibração contínua/incremental durante o uso.
- [ ] Clique direito, duplo clique, arrastar e rolagem.
- [ ] Suporte a múltiplos monitores.
- [ ] Modo de pausa por gesto (sem precisar do mouse físico).
- [ ] Interface gráfica de configuração e empacotamento como aplicativo instalável.
- [ ] Validação com usuários do público-alvo.

Se for trabalhar em algum desses itens, abra (ou comente) uma issue antes, para evitar trabalho duplicado.

---

## Como contribuir

Contribuições são bem-vindas: código, testes, documentação, relatos de uso e principalmente **medições em hardware diferente**.

### Fluxo de trabalho

1. Faça um **fork** do repositório (ou crie uma branch, se tiver acesso de escrita).
2. Crie uma branch a partir da `main` atualizada.
3. Faça commits pequenos e focados.
4. Rode `ruff check .` antes de enviar.
5. Abra um **pull request** para a `main`.

### Branches

A `main` deve estar sempre funcional. **Não faça commit direto nela**: todo trabalho passa por pull request.

Use um prefixo que diga o tipo de mudança:

| Prefixo | Uso | Exemplo |
|---|---|---|
| `feat/` | Nova funcionalidade | `feat/clique-direito` |
| `fix/` | Correção de bug | `fix/cursor-salta-apos-piscada` |
| `docs/` | Só documentação | `docs/guia-calibracao` |
| `refactor/` | Reorganização sem mudar comportamento | `refactor/separar-legado` |
| `test/` | Testes | `test/screen-calibration` |
| `exp/` | Experimento que pode ser descartado | `exp/features-cubicas` |
| `chore/` | Configuração, dependências, CI | `chore/github-actions` |

Uma branch deve tratar de **um assunto só**. Se surgir outra ideia no meio do caminho, abra outra branch.

### Commits

Recomendamos [Conventional Commits](https://www.conventionalcommits.org/pt-br/), em português:

```
feat: adiciona clique direito por piscada de um olho só
fix: congela o cursor durante a recuperação da piscada
docs: explica o relatório de erro por região
```

### Pull requests

Um bom PR:

- **Explica o porquê**, não só o quê.
- **Traz números quando mexe em precisão.** Mudanças em calibração, features, suavização ou piscada devem incluir medições de antes e depois no Campo de Prova (erro médio, correlação, cliques involuntários). "Parece melhor" não basta: a validação cruzada já mostrou neste projeto que um ajuste "melhor" no treino pode ser pior em uso.
- **É pequeno.** PRs grandes demoram mais para revisar e para entrar.
- **Não inclui dados pessoais:** arquivos de calibração, amostras de piscada, gravações ou fotos de rosto.
- **Não muda o comportamento padrão sem avisar.** Se alterar constantes como limiares ou suavização, diga isso na descrição.
- **Atualiza este README** se mudar instalação, uso ou estrutura.

Checklist sugerido para a descrição do PR:

```markdown
## O que muda
## Por quê
## Como testei
- [ ] `ruff check .` sem erros
- [ ] Rodei `cursor_poc.py` com calibração nova
- [ ] Medições antes/depois no Campo de Prova (se aplicável)
## Ambiente
SO, webcam, resolução, óculos (s/n), iluminação
```

### Issues

Ao relatar um problema, inclua: sistema operacional, versão do Python, modelo e resolução da webcam, a saída do terminal do `cursor_poc.py` (ela traz o resumo da calibração e o erro por região) e, se possível, o relatório do Campo de Prova.

---

## Privacidade

- Todo o processamento é local. Nenhuma imagem ou medida é enviada para a rede.
- Os arquivos `gaze_calibration_*.json`, `blink_samples.json` e `blink_intent_model.json` contêm dados biométricos derivados do seu rosto e dos seus olhos. **Não os compartilhe nem os envie em pull requests.**

---

## Créditos e licença

Distribuído sob a **licença MIT**. Veja [LICENSE](LICENSE).

- Baseado em [GazeTracking](https://github.com/antoinelame/GazeTracking), © 2019 Antoine Lamé, também sob licença MIT. O aviso de copyright original deve ser mantido.
- Usa o [MediaPipe Face Landmarker](https://developers.google.com/mediapipe/solutions/vision/face_landmarker), do Google (Apache 2.0).
- O modelo legado `shape_predictor_68_face_landmarks.dat` (dlib) foi treinado com o dataset iBUG 300-W, cuja licença **não permite uso comercial**. Se pretender uso comercial, não use a base `--legacy`.
- O detector de piscada usa o Eye Aspect Ratio de Soukupová & Čech (2016).
