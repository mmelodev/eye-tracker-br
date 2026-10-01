"""
Coleta dados rotulados de piscada e treina o classificador de intenção.

Nível 4 do plano de machine learning: em vez de um limiar fixo de duração
(hoje 0.4s em cursor_poc.py), aprender o SEU gesto de clique a partir de
exemplos que você mesmo rotula.

Por que este é o problema de ML mais viável do projeto: o dado é trivial de
obter. Você sabe se a piscada foi intencional, então você é o rotulador. Não
precisa de dataset público, não precisa de GPU, e o dado é seu -- na sua
iluminação, com a sua webcam, com o seu jeito de piscar.

Como usar
---------
    python coletar_piscadas.py

O programa pede duas rodadas:

  1. NATURAL   -- fique olhando a tela e pisque como pisca normalmente,
                  sem pensar nisso. Não force nada.
  2. DELIBERADA -- feche os olhos como se fosse clicar, com intenção.

Cada piscada detectada é gravada com o rótulo da rodada. No fim, treina o
classificador e salva em `blink_intent_model.json`, que o cursor_poc.py
carrega automaticamente se existir.

Rode as duas rodadas na mesma sessão, sentado como você usa o computador:
o modelo aprende o gesto no contexto em que ele vai ser usado.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from gaze_tracking import BlinkIntentClassifier, BlinkTracker, MediaPipeGazeTracking
from gaze_tracking.blink_intent import FEATURE_NAMES, extract_features

MODEL_FILE = "blink_intent_model.json"
DATA_FILE = "blink_samples.json"

# Alvo por rodada. Abaixo de ~15 o classificador fica instável; acima de ~40
# o retorno cai e a coleta fica cansativa.
TARGET_PER_ROUND = 25

CAPTURE_WIDTH, CAPTURE_HEIGHT = 1280, 720

ROUNDS = (
    (
        "NATURAL",
        0,
        [
            "Olhe para a tela e pisque NORMALMENTE.",
            "Nao force, nao conte, nao pense em piscar.",
            "Se ajudar, leia algo na tela e ignore a coleta.",
        ],
    ),
    (
        "DELIBERADA",
        1,
        [
            "Feche os olhos como se fosse CLICAR.",
            "Com intencao, do jeito que voce quer que o clique funcione.",
            "Repita o mesmo gesto -- e ele que o modelo vai aprender.",
        ],
    ),
)


def draw_panel(frame, title, lines, collected, target, ear, is_closed):
    """Desenha o painel de instrução e progresso sobre o frame da webcam."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 190), (18, 24, 32), -1)
    frame = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)

    cv2.putText(frame, f"RODADA: {title}", (24, 40), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 200, 255), 2)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (24, 74 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    progress = f"{collected}/{target} piscadas"
    cv2.putText(frame, progress, (24, 172), cv2.FONT_HERSHEY_DUPLEX, 0.8, (80, 220, 140), 2)

    bar_x, bar_y, bar_w = 300, 156, frame.shape[1] - 340
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 18), (60, 70, 85), 1)
    if target:
        filled = int(bar_w * min(1.0, collected / target))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + 18), (80, 220, 140), -1)

    if ear is not None:
        state = "OLHO FECHADO" if is_closed else f"EAR {ear:.3f}"
        color = (80, 160, 255) if is_closed else (170, 170, 170)
        cv2.putText(frame, state, (frame.shape[1] - 260, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)
    else:
        cv2.putText(frame, "SEM ROSTO", (frame.shape[1] - 260, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (80, 80, 255), 2)

    cv2.putText(frame, "ESC para abortar  |  ENTER para encerrar a rodada",
                (24, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    return frame


def run_round(gaze, webcam, window, title, label, lines):
    """Coleta piscadas de uma rodada. Devolve lista de (features, label)."""
    tracker = BlinkTracker()
    collected = []
    start = time.monotonic()

    while len(collected) < TARGET_PER_ROUND:
        ret, frame = webcam.read()
        if not ret or frame is None:
            sys.exit("Perdemos o sinal da webcam.")

        gaze.refresh(frame)
        now = time.monotonic() - start

        ear = gaze.eye_aspect_ratio()
        ear_right = ear_left = ear
        if gaze.pupils_located:
            ear_right = gaze._eye_aspect_ratio(gaze.RIGHT_EYE_EAR)
            ear_left = gaze._eye_aspect_ratio(gaze.LEFT_EYE_EAR)

        blink = None
        if ear is not None and ear_right is not None and ear_left is not None:
            blink = tracker.update(now, ear, ear_right, ear_left)

        if blink is not None:
            vector = extract_features(blink)
            if vector is not None:
                collected.append((vector.tolist(), label))
                print(f"  {title}: piscada {len(collected)}/{TARGET_PER_ROUND} "
                      f"(duracao {vector[0]:.2f}s, EAR min {vector[1]:.3f})")

        panel = draw_panel(gaze.annotated_frame(), title, lines,
                           len(collected), TARGET_PER_ROUND, ear, tracker.is_closed)
        cv2.imshow(window, panel)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            sys.exit("Coleta abortada.")
        if key in (13, 10):  # ENTER: encerra a rodada com o que já tem
            break

    return collected


def main():
    gaze = MediaPipeGazeTracking()
    webcam = cv2.VideoCapture(0)
    if not webcam.isOpened():
        sys.exit("Nao foi possivel abrir a webcam.")
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)

    window = "Coleta de piscadas"
    cv2.namedWindow(window)

    # Reaproveita coleta anterior, para dar para acumular dado em sessões
    # diferentes em vez de precisar fazer tudo de uma vez.
    samples = []
    if Path(DATA_FILE).exists():
        try:
            samples = json.loads(Path(DATA_FILE).read_text(encoding="utf-8"))
            print(f"Reaproveitando {len(samples)} piscadas de '{DATA_FILE}'.")
        except (OSError, json.JSONDecodeError):
            samples = []

    print()
    print("Duas rodadas. Sente como você usa o computador normalmente.")
    print()

    for title, label, lines in ROUNDS:
        print(f"--- RODADA {title} ---")
        for line in lines:
            print(f"    {line}")
        print("    (a janela de video mostra o progresso; ENTER encerra a rodada)")
        samples.extend(run_round(gaze, webcam, window, title, label, lines))
        print()

    webcam.release()
    cv2.destroyAllWindows()
    gaze.close()

    Path(DATA_FILE).write_text(json.dumps(samples), encoding="utf-8")
    print(f"{len(samples)} piscadas salvas em '{DATA_FILE}'.")

    vectors = [np.array(v, dtype=np.float64) for v, _ in samples]
    labels = [lab for _, lab in samples]
    naturais = labels.count(0)
    deliberadas = labels.count(1)
    print(f"  naturais: {naturais} | deliberadas: {deliberadas}")

    model = BlinkIntentClassifier()
    if not model.train(vectors, labels):
        sys.exit(
            "Nao foi possivel treinar: precisa de pelo menos 3 exemplos de cada tipo "
            "(e ao menos 6 no total). Rode de novo para coletar mais."
        )

    model.save(MODEL_FILE)
    print()
    print(f"Modelo treinado e salvo em '{MODEL_FILE}'.")
    print(f"  acerto no proprio treino: {model.training_accuracy * 100:.1f}%")
    print(f"  pesos aprendidos (features padronizadas, maior modulo = mais peso):")
    print(f"    {model.weights_report()}")
    print()
    print("Atencao: 'acerto no treino' sempre superestima. O teste honesto e")
    print("usar o cursor_poc.py e ver se cliques involuntarios diminuiram.")
    print()
    print("O cursor_poc.py carrega esse modelo automaticamente na proxima execucao.")


if __name__ == "__main__":
    main()
