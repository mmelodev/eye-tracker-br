"""
Prova de conceito: controle do cursor do mouse pelo olhar, com clique ao piscar.

Fases 1+2+3 (adiantada) do roadmap de execução do projeto (ver PRÉ PROJETO .docx):
    - "Navegador ou aplicativo?" -> aplicativo nativo (decisão já tomada)
    - "Como será feito o clique?" -> ao piscar (decisão já tomada)
    - Calibração contínua (Fase 3) -> versão simplificada de 5 pontos,
      implementada aqui antes do previsto porque o esquema anterior
      (controle por velocidade/joystick, Fases 1+2) não dava a sensação de
      "olhar para um ponto e o cursor ir até lá", que é o que o usuário
      realmente precisa para o objetivo do projeto.

Histórico de iterações:
    v1 (zona + passo fixo por frame): sensibilidade excessiva e nenhuma
       relação perceptível de posição entre olhar e cursor -- era só
       "anda pra um lado enquanto o olhar estiver fora do centro".
    v2 (velocidade contínua e proporcional): resolveu a sensibilidade,
       mas ainda é controle por VELOCIDADE (joystick), não por POSIÇÃO --
       ao voltar o olhar pro centro o cursor simplesmente para onde
       estiver, não volta para debaixo do olhar. Usuário confirmou que
       esperava controle por posição.
    v3 (esta versão): mapeamento direto ratio->coordenada de tela via
       gaze_tracking.ScreenCalibration, calibrado com 5 pontos reais na
       tela. Isso também elimina de vez a dúvida sobre convenção
       esquerda/direita (mirrored) -- a calibração grava o que o ratio
       realmente vale quando a pessoa olha pra cada lado de verdade, não
       importa a convenção teórica.
"""

import sys
import time
from collections import deque

import cv2
import numpy as np
import pyautogui

from gaze_tracking import BlinkIntentClassifier, BlinkTracker, MediaPipeGazeTracking, ScreenCalibration
from gaze_tracking.blink_intent import extract_features as blink_features
from gaze_tracking.features import describe_groups

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

# Um arquivo de calibração por base de detecção: as duas produzem faixas de
# ratio completamente diferentes, então reaproveitar a calibração de uma na
# outra daria um mapeamento errado sem nenhum aviso.
CALIBRATION_FILES = {
    "mediapipe": "gaze_calibration_mediapipe.json",
    "legacy": "gaze_calibration_dlib.json",
}
# Grade 3x3, em fração da tela. Substituiu a cruz de 5 pontos por dois
# motivos:
#
# 1. Os CANTOS passam a ser amostrados. A cruz só media os meios das
#    bordas, e o ajuste tinha que adivinhar os cantos por extrapolação --
#    justamente onde ficam os alvos mais difíceis da interface (o "X" de
#    fechar janela, por exemplo).
# 2. O polinômio de mapeamento tem um termo cruzado h·v, que descreve como
#    a leitura horizontal muda conforme a pessoa olha mais para cima ou
#    para baixo. Esse termo fica indeterminado se todos os pontos estão nos
#    eixos centrais: precisa de amostras fora da cruz.
#
# Os pontos não vão até 0.0/1.0 porque um alvo colado na borda faz a pessoa
# olhar para fora da tela, e aí a íris chega ao limite da órbita e a leitura
# satura.
#
# A grade é mais densa na VERTICAL (5 níveis) do que na horizontal (3
# colunas), de propósito. O eixo vertical é o mais fraco de medir: o olho é
# uma fenda larga e baixa, então a íris percorre muito menos distância
# vertical que horizontal, e a leitura tem menos margem sobre o ruído. Isso
# apareceu na medição: correlação horizontal 0.85 contra vertical 0.36. Mais
# níveis verticais dão ao ajuste mais evidência justamente no eixo onde ele
# tem menos.
CALIBRATION_TARGETS = []
for _name_y, _fy in (
    ("topo", 0.05),
    ("alto", 0.28),
    ("meio", 0.50),
    ("baixo", 0.72),
    ("base", 0.95),
):
    for _name_x, _fx in (("esquerda", 0.05), ("centro", 0.5), ("direita", 0.95)):
        CALIBRATION_TARGETS.append((f"{_name_y}-{_name_x}", _fx, _fy))

# Reduzido junto com o aumento de pontos: 15 pontos a 1.4s dariam 30s de
# fixação contínua, e fadiga ocular degrada justamente as últimas amostras.
# Com 1.0s o total fica em ~24s, e agora há pontos de sobra para o ajuste
# descartar uma amostra ruim em vez de precisar acertar todas.
CALIBRATION_DWELL_SECONDS = 1.0
CALIBRATION_SETTLE_MS = 600  # pausa antes de comecar a amostrar em cada ponto, pra pessoa "achar" o alvo
DOT_RADIUS = 18

# Suavização exponencial ADAPTATIVA da posição do cursor. Um alpha único
# fixo sempre troca tremor por alcance: baixo o suficiente pra não
# tremer, o cursor fica lento demais pra realmente chegar nas
# extremidades da tela num olhar rápido; alto o suficiente pra chegar
# rápido nas extremidades, ele treme perto de onde você está olhando.
#
# Em vez disso, o alpha usado a cada frame depende de quão longe o alvo
# calculado está da posição atual do cursor: olhar parado (alvo pertinho
# da posição atual) usa o alpha mínimo (bem suave, sem tremor); um
# movimento grande de olhar (alvo longe) usa o alpha máximo (acompanha
# rápido, chega na extremidade em poucos frames).
#
# Atenção: isso só controla a VELOCIDADE com que o cursor se aproxima da
# posição calculada -- não corrige o cursor apontar pro lugar errado. Se
# o cursor vai consistentemente para um ponto diferente de onde você está
# olhando (não só "tremendo" ou "devagar" perto do lugar certo), o
# problema é de CALIBRAÇÃO, não de smoothing (rode com --recalibrate).
SMOOTHING_ALPHA_MIN = 0.06  # usado quando o alvo está praticamente parado
SMOOTHING_ALPHA_MAX = 0.22  # usado quando o alvo muda bastante (olhar se moveu de verdade)
SMOOTHING_JUMP_PX = 250  # distância (em pixels) a partir da qual já usamos o alpha máximo

# Resolução de captura pedida à webcam. O padrão do OpenCV costuma ser
# 640x480, onde o recorte de um olho fica com ~40-50px de largura -- pouca
# informação para estimar a posição da íris com precisão. Pedir uma
# resolução maior aumenta o recorte do olho na mesma proporção, o que
# melhora diretamente a granularidade do olhar. A webcam pode ignorar o
# pedido e entregar outra resolução; por isso o valor real é impresso no
# início da execução.
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720

# --- Sensibilidade -------------------------------------------------------
# O ganho do mapeamento é (largura da tela) / (ratio_direita - ratio_esquerda).
# Como a faixa de ratio entre olhar na borda esquerda e na direita costuma
# ser estreita, esse ganho fica alto e qualquer ruído de poucos milésimos no
# ratio vira dezenas de pixels de salto no cursor.
#
# A curva de resposta abaixo amortece justamente os desvios PEQUENOS em
# relação ao centro da tela (onde o ruído domina e onde se quer controle
# fino), sem perder o alcance das bordas: um desvio de 100% continua
# valendo 100%. Expoente 1.0 = resposta linear; quanto maior, menos
# sensível perto do centro.
#
# Reduzido de 2.0 para 1.2 depois da migração para o MediaPipe. O expoente
# alto foi criado para domar o ruído da base antiga, que dominava o sinal.
# Com o MediaPipe o espalhamento caiu 55% e a correlação horizontal subiu
# de 0.11 para 0.85 -- ou seja, agora existe sinal de verdade, e amortecer
# forte passou a suprimir movimento real do olhar: o ganho medido ficou em
# 0.70 na horizontal (o cursor percorre menos que o olhar). O remédio
# antigo virou o problema novo.
RESPONSE_EXPONENT = 1.2

# Filtro de mediana aplicado aos ratios brutos antes de mapear para a tela.
# Mediana (e não média) porque o que faz o cursor parecer "sensível demais"
# são picos isolados de detecção da pupila: a média é puxada por um
# outlier, a mediana simplesmente o descarta. Janela maior = mais estável
# e um pouco mais atrasado.
RATIO_MEDIAN_WINDOW = 5


def adaptive_alpha(distance_px):
    """Interpola entre SMOOTHING_ALPHA_MIN e SMOOTHING_ALPHA_MAX conforme
    a distância entre a posição atual do cursor e o alvo calculado."""
    if distance_px <= 0:
        return SMOOTHING_ALPHA_MIN
    t = min(1.0, distance_px / SMOOTHING_JUMP_PX)
    return SMOOTHING_ALPHA_MIN + t * (SMOOTHING_ALPHA_MAX - SMOOTHING_ALPHA_MIN)


def apply_response_curve(position, span):
    """Amortece desvios pequenos em relação ao centro, preservando o
    alcance das extremidades.

    `position` é a coordenada mapeada (0..span) e `span` é a largura ou
    altura da tela. O desvio em relação ao centro é normalizado para
    -1..1, elevado a RESPONSE_EXPONENT (mantendo o sinal) e reexpandido.
    Como 1**n == 1, olhar para a borda continua levando o cursor até a
    borda; já um desvio de 20% vira 4% com expoente 2.
    """
    if position is None:
        return None
    half = span / 2
    offset = (position - half) / half  # -1 (borda inicial) .. +1 (borda final)
    sign = 1.0 if offset >= 0 else -1.0
    damped = sign * (abs(offset) ** RESPONSE_EXPONENT)
    return half + damped * half


def median(values):
    """Mediana de uma sequência não vazia (evita dependência extra só
    para isso)."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2

# is_blinking() fica True por vários frames seguidos durante uma única
# piscada -- sem debounce, uma piscada geraria vários cliques seguidos.
BLINK_COOLDOWN_SECONDS = 0.6

# Duração mínima de olho fechado para valer como clique intencional.
#
# Medido no Campo de Prova: 6 de 12 cliques dispararam em menos de 1.5s do
# alvo aparecer -- rápido demais até para localizar o alvo, ou seja, foram
# piscadas involuntárias. É o "problema de Midas": usar um gesto que a
# pessoa faz o tempo todo sem querer como comando.
#
# Piscada natural dura ~0.1-0.15s; uma piscada deliberada passa
# folgadamente de 0.4s. Exigir essa duração separa as duas sem trocar o
# gesto escolhido no pré-projeto (clique ao piscar).
DELIBERATE_BLINK_SECONDS = 0.4

# Classificador de intenção de piscada (Nível 4 do plano de ML). Se o arquivo
# existir, substitui o limiar fixo acima: aprende o gesto DESTA pessoa a
# partir de exemplos que ela mesma rotulou, e usa mais evidência que só a
# duração (amplitude, velocidade de fechar e abrir, assimetria entre olhos,
# tempo sustentado no fundo).
BLINK_MODEL_FILE = "blink_intent_model.json"

# Confiança mínima para o classificador autorizar um clique. Alta de
# propósito: um clique errado é pior que um clique que não saiu, porque o
# usuário não tem como desfazer facilmente com os olhos.
BLINK_CONFIDENCE = 0.65

# Carência após o olho reabrir, sem mover o cursor. Os primeiros frames de
# olho reaberto têm a pálpebra a meio caminho e dão leitura de íris ruim.
POST_BLINK_RECOVERY_SECONDS = 0.15

# Margem para nunca mandar o pyautogui exatamente para o pixel (0, 0),
# que é o canto de failsafe -- olhar para o cantinho da tela não deveria
# acionar o failsafe por acidente.
EDGE_MARGIN_PX = 3


def _collect_samples(gaze, webcam, calibration, duration_seconds, target_x, target_y):
    """Lê frames da webcam por `duration_seconds` e registra CADA frame
    válido como uma amostra de calibração para o ponto (target_x, target_y).

    Devolve quantas amostras foram aceitas.

    Antes esta função reduzia ~30 frames a uma única média por ponto, e
    descartava o resto. Guardar frame a frame muda duas coisas:

    1. Dá centenas de amostras em vez de 15, o que é o que permite um modelo
       com mais features (pose de cabeça, dois olhos separados, interações)
       sem sobreajustar.
    2. Mais importante: durante a fixação a cabeça se mexe um pouco, sempre.
       Esses micro-movimentos são exatamente o SINAL DE TREINO da compensação
       de pose -- o modelo vê a mesma posição de tela com poses de cabeça
       ligeiramente diferentes e aprende a separar um efeito do outro. A
       média destruía justamente essa informação.

    Levanta SystemExit se o usuário apertar ESC durante a coleta."""
    accepted = 0
    deadline = time.monotonic() + duration_seconds
    while time.monotonic() < deadline:
        ret, frame = webcam.read()
        if not ret or frame is None:
            continue
        gaze.refresh(frame)
        measurements = gaze.gaze_measurements()
        if measurements is not None and calibration.add_measurement(measurements, target_x, target_y):
            accepted += 1
        if cv2.waitKey(1) & 0xFF == 27:
            sys.exit("Calibração cancelada pelo usuário.")

    return accepted


def run_calibration(gaze, webcam, screen_w, screen_h):
    """Mostra a grade de pontos em tela cheia, grava o olhar médio em cada
    um e ajusta o mapeamento, devolvendo uma ScreenCalibration pronta."""
    window_name = "Calibracao - olhe para o ponto verde"
    cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    calibration = ScreenCalibration(screen_w, screen_h)
    total = len(CALIBRATION_TARGETS)
    for order, (name, fx, fy) in enumerate(CALIBRATION_TARGETS, start=1):
        cx, cy = int(fx * screen_w), int(fy * screen_h)
        canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
        cv2.circle(canvas, (cx, cy), DOT_RADIUS, (0, 255, 0), -1)
        cv2.putText(
            canvas, f"Olhe fixamente para o ponto verde  ({order}/{total} - {name})", (40, 50),
            cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 1,
        )
        cv2.putText(
            canvas, "Mantenha a cabeca parada: mova so os olhos.", (40, 88),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1,
        )
        cv2.imshow(window_name, canvas)
        if cv2.waitKey(CALIBRATION_SETTLE_MS) & 0xFF == 27:
            sys.exit("Calibração cancelada pelo usuário.")

        accepted = _collect_samples(gaze, webcam, calibration, CALIBRATION_DWELL_SECONDS, cx, cy)
        if accepted == 0:
            print(f"Nenhum frame válido no ponto '{name}'. Tentando mais uma vez...")
            accepted = _collect_samples(gaze, webcam, calibration, CALIBRATION_DWELL_SECONDS, cx, cy)
            if accepted == 0:
                cv2.destroyWindow(window_name)
                sys.exit(
                    f"Calibração falhou no ponto '{name}': rosto não detectado. "
                    "Verifique iluminação e se o rosto está bem enquadrado na webcam."
                )
        print(f"Ponto '{name}' ({cx},{cy}): {accepted} amostras")

    cv2.destroyWindow(window_name)

    if not calibration.fit():
        sys.exit(
            "Calibração falhou: não foi possível ajustar o mapeamento. "
            "Isso acontece quando o olhar variou pouco entre os pontos -- "
            "olhe de fato para cada ponto, sem mover a cabeça para acompanhá-lo."
        )
    return calibration


def clamp(value, low, high):
    return max(low, min(high, value))


def main():
    # --legacy usa a base antiga (dlib) para comparar as duas no Campo de
    # Prova com o mesmo relatório. Sem a flag, usa o MediaPipe.
    if "--legacy" in sys.argv:
        from gaze_tracking import GazeTracking

        gaze = GazeTracking()
        base = "legacy"
        print("Base de detecção: dlib (legado)")
    else:
        gaze = MediaPipeGazeTracking()
        base = "mediapipe"
        print("Base de detecção: MediaPipe Face Landmarker")

    calibration_file = CALIBRATION_FILES[base]
    webcam = cv2.VideoCapture(0)

    if not webcam.isOpened():
        sys.exit("Não foi possível abrir a webcam. Verifique se está conectada e se a permissão de câmera foi concedida.")

    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    actual_w = int(webcam.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(webcam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Captura da webcam: {actual_w}x{actual_h} (pedido: {CAPTURE_WIDTH}x{CAPTURE_HEIGHT})")
    if actual_w < CAPTURE_WIDTH:
        print("Aviso: a webcam não aceitou a resolução pedida. A precisão do olhar fica limitada pelo tamanho do recorte do olho.")

    screen_w, screen_h = pyautogui.size()

    calibration = None
    if "--recalibrate" not in sys.argv:
        calibration = ScreenCalibration.load(calibration_file, screen_w, screen_h)
        if calibration is not None:
            print(f"Calibração anterior carregada de '{calibration_file}'. Rode com --recalibrate para refazer.")

    if calibration is None:
        print(f"Iniciando calibração: {len(CALIBRATION_TARGETS)} pontos. Olhe fixo em cada ponto verde até ele sumir.")
        calibration = run_calibration(gaze, webcam, screen_w, screen_h)
        calibration.save(calibration_file)
        print(f"Calibração salva em '{calibration_file}'.")

    print(f"Calibração: {calibration.describe()}")
    print(f"Features: {describe_groups(calibration.groups)}")
    # O número que importa é o de validação cruzada, não o resíduo de treino:
    # ele estima o erro em dados NÃO vistos, que é o que se sente em uso. O
    # resíduo de treino sempre subestima.
    cv_error = calibration.cross_validation_error()
    if cv_error is not None and cv_error > screen_w * 0.10:
        print(
            f"AVISO: erro estimado em uso de {cv_error:.0f} px "
            f"({cv_error / screen_w * 100:.0f}% da largura da tela). "
            "Recalibre mantendo a cabeça imóvel e com o rosto bem iluminado."
        )

    # Erro por região: um número único esconde o que importa. O PADRÃO do
    # erro pela tela é que diz o que fazer a respeito.
    print("Erro do ajuste por região da tela:")
    print(calibration.format_region_report())
    envelope = calibration.pose_envelope()
    if envelope is not None:
        _, pose_std = envelope
        print(
            "Variação de pose de cabeça na calibração: "
            f"pitch ±{np.rad2deg(pose_std[0]):.1f}°, "
            f"yaw ±{np.rad2deg(pose_std[1]):.1f}°, "
            f"roll ±{np.rad2deg(pose_std[2]):.1f}°"
        )
        if max(pose_std) < 0.005:
            print(
                "  Cabeça ficou quase imóvel na calibração. Isso é bom para a precisão, "
                "mas o modelo aprendeu pouco sobre compensar movimento -- se você se mexer "
                "durante o uso, a precisão vai cair rápido."
            )
    print(f"Curva de resposta: expoente {RESPONSE_EXPONENT} | mediana sobre {RATIO_MEDIAN_WINDOW} leituras")

    # Classificador de intenção de piscada (Nível 4). Opcional: sem ele o
    # programa cai no limiar fixo de duração. Treine com coletar_piscadas.py.
    blink_model = BlinkIntentClassifier.load(BLINK_MODEL_FILE)
    if blink_model is not None:
        print(
            f"Classificador de piscada carregado ({blink_model.sample_counts[0]} naturais, "
            f"{blink_model.sample_counts[1]} deliberadas | acerto no treino "
            f"{(blink_model.training_accuracy or 0) * 100:.0f}%)"
        )
        print(f"  pesos: {blink_model.weights_report()}")
    else:
        print(
            f"Sem classificador de piscada ('{BLINK_MODEL_FILE}' ausente): "
            f"usando limiar fixo de {DELIBERATE_BLINK_SECONDS}s. "
            "Rode 'python coletar_piscadas.py' para treinar um."
        )

    live_window = "Controle por Olhar (ESC para sair)"
    smoothed_x, smoothed_y = screen_w / 2, screen_h / 2
    last_click_time = 0.0
    h_history = deque(maxlen=RATIO_MEDIAN_WINDOW)
    v_history = deque(maxlen=RATIO_MEDIAN_WINDOW)
    blink_started_at = None
    click_fired_this_blink = False
    blink_tracker = BlinkTracker()
    recover_until = 0.0

    print("Controle por olhar em execução. Olhe para onde quer que o cursor vá.")
    print("Pisque para clicar. Mova o mouse manualmente até o canto superior esquerdo da tela para pausar (failsafe).")
    print("Pressione ESC na janela de vídeo para sair.")

    while True:
        ret, frame = webcam.read()
        if not ret or frame is None:
            sys.exit("Perdemos o sinal da webcam. Verifique se nenhum outro app está usando a câmera.")

        gaze.refresh(frame)
        annotated = gaze.annotated_frame()

        measurements = gaze.gaze_measurements()
        h_ratio = measurements["h"] if measurements else None
        v_ratio = measurements["v"] if measurements else None

        # Mediana sobre as últimas leituras das razões de olhar: descarta
        # picos isolados de detecção, que são amplificados pelo ganho do
        # mapeamento. Aplicada só às razões (o sinal ruidoso); pose de cabeça
        # e profundidade são estáveis e passam direto.
        if measurements is not None:
            h_history.append(h_ratio)
            v_history.append(v_ratio)
            smoothed_measurements = dict(measurements)
            smoothed_measurements["h"] = median(h_history)
            smoothed_measurements["v"] = median(v_history)
        else:
            smoothed_measurements = None

        # O modelo usa TODAS as medidas: razões de olhar dos dois olhos,
        # pose de cabeça, distância e as interações entre olhar e cabeça.
        # É o que permite ao mapa compensar movimento de cabeça em vez de
        # simplesmente errar quando ela se mexe.
        mapped = calibration.map_measurements(smoothed_measurements) if smoothed_measurements else None
        target_x = apply_response_curve(mapped[0], screen_w) if mapped else None
        target_y = apply_response_curve(mapped[1], screen_h) if mapped else None

        is_blinking = gaze.is_blinking()

        # CONGELAMENTO NA PISCADA: enquanto o olho está fechando, a pálpebra
        # cobre a íris progressivamente e enviesa o centro estimado --
        # arrastando o cursor exatamente no instante em que o clique vai
        # sair. Congelar aqui é o que faz o clique cair onde a pessoa estava
        # olhando, e não onde o olho pareceu estar no meio da piscada.
        alpha_x = alpha_y = 0.0
        if not is_blinking and time.monotonic() >= recover_until:
            if target_x is not None:
                dx = target_x - smoothed_x
                alpha_x = adaptive_alpha(abs(dx))
                smoothed_x += alpha_x * dx
            if target_y is not None:
                dy = target_y - smoothed_y
                alpha_y = adaptive_alpha(abs(dy))
                smoothed_y += alpha_y * dy

        cursor_x = int(clamp(smoothed_x, EDGE_MARGIN_PX, screen_w - EDGE_MARGIN_PX))
        cursor_y = int(clamp(smoothed_y, EDGE_MARGIN_PX, screen_h - EDGE_MARGIN_PX))
        try:
            pyautogui.moveTo(cursor_x, cursor_y, duration=0)
        except pyautogui.FailSafeException:
            print("Failsafe acionado (mouse no canto) - controle por olhar pausado.")

        # Piscada: independente de pupils_located -- de olho fechado a íris
        # não é detectável, mas a geometria da pálpebra continua disponível.
        #
        # Dois modos, e a diferença de TEMPO entre eles é inerente:
        #
        # - Com classificador treinado, a decisão sai quando o olho REABRE,
        #   porque parte da evidência (velocidade de abertura, formato do
        #   gesto inteiro) só existe aí. O cursor está congelado desde o
        #   início da piscada, então o clique cai onde você estava olhando.
        # - Sem classificador, cai no limiar de duração: dispara no meio da
        #   piscada, ao completar DELIBERATE_BLINK_SECONDS.
        now = time.monotonic()
        blink_probability = None

        completed_blink = None
        if measurements is not None and measurements.get("ear") is not None:
            ear_right = gaze._eye_aspect_ratio(gaze.RIGHT_EYE_EAR)
            ear_left = gaze._eye_aspect_ratio(gaze.LEFT_EYE_EAR)
            if ear_right is not None and ear_left is not None:
                completed_blink = blink_tracker.update(now, measurements["ear"], ear_right, ear_left)

        should_click = False
        if blink_model is not None:
            if completed_blink is not None:
                vector = blink_features(completed_blink)
                blink_probability = blink_model.probability(vector)
                if blink_probability is not None and blink_probability >= BLINK_CONFIDENCE:
                    should_click = True
        else:
            if is_blinking:
                if blink_started_at is None:
                    blink_started_at = now
                held = now - blink_started_at
                if not click_fired_this_blink and held >= DELIBERATE_BLINK_SECONDS:
                    should_click = True
                    click_fired_this_blink = True
            else:
                blink_started_at = None
                click_fired_this_blink = False

        if should_click and (now - last_click_time) > BLINK_COOLDOWN_SECONDS:
            try:
                pyautogui.click()
                last_click_time = now
                extra = f" (confiança {blink_probability:.0%})" if blink_probability is not None else ""
                print(f"Clique!{extra}")
            except pyautogui.FailSafeException:
                pass

        if completed_blink is not None:
            # Carência após reabrir: os primeiros frames de olho reaberto têm
            # a pálpebra ainda baixa e dão leitura ruim. Sem isso, o cursor
            # é arrastado justamente depois do clique -- que é o sintoma
            # "ao piscar o cursor vai para outra direção".
            recover_until = now + POST_BLINK_RECOVERY_SECONDS

        blink_held = blink_tracker.closed_duration

        if is_blinking:
            if blink_model is not None:
                status = f"Olho fechado {blink_held:.1f}s (avalia ao reabrir)"
            else:
                progresso = min(1.0, blink_held / DELIBERATE_BLINK_SECONDS)
                status = f"Segurando... {int(progresso * 100)}%"
        elif now < recover_until:
            status = "Recuperando da piscada"
        elif blink_probability is not None:
            status = f"Piscada: {blink_probability:.0%} deliberada"
        else:
            status = "Rastreando"
        cv2.putText(annotated, status, (30, 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, (147, 58, 31), 2)

        # Diagnóstico: números crus na tela para distinguir "está tremendo
        # perto do lugar certo" (ratio muda pouco, smoothed segue target de
        # perto -> ajustar SMOOTHING_ALPHA) de "aponta pro lugar errado"
        # (target_x/y não corresponde a pra onde você está olhando de
        # verdade -> problema de calibração, refazer com --recalibrate).
        def fmt(value, digits=3):
            return f"{value:.{digits}f}" if value is not None else "None"

        debug_lines = [
            f"ratio h={fmt(h_ratio)} v={fmt(v_ratio)}",
            f"alvo (sem suavizar) x={fmt(target_x, 0)} y={fmt(target_y, 0)}",
            f"cursor (suavizado) x={cursor_x} y={cursor_y}",
            f"alpha usado: x={alpha_x:.2f} y={alpha_y:.2f}",
        ]

        # Deriva de pose: avisa quando a cabeça saiu da faixa que a
        # calibração viu. Sem isso, o erro cresce sem nada explicar por quê
        # -- que é exatamente a sensação de "não está bem calibrado".
        drift = calibration.pose_drift(measurements) if measurements else None
        if drift is not None:
            if drift > ScreenCalibration.POSE_DRIFT_WARNING:
                debug_lines.append(f"CABECA FORA DA POSE CALIBRADA ({drift:.1f} desvios)")
            else:
                debug_lines.append(f"pose de cabeca: {drift:.1f} desvios (ok)")
        for i, line in enumerate(debug_lines):
            cv2.putText(annotated, line, (30, 65 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)

        cv2.imshow(live_window, annotated)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    webcam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
