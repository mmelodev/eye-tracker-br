"""Classificador de intenção de piscada: deliberada (clique) vs. natural.

O problema
----------
Medido no Campo de Prova: 6 de 12 cliques dispararam em menos de 1.5s do
alvo aparecer -- rápido demais até para localizar o alvo. Eram piscadas
involuntárias virando clique. É o "problema de Midas": usar como comando um
gesto que a pessoa faz o tempo todo sem querer.

A solução atual, e seu limite
-----------------------------
Hoje `cursor_poc.py` exige olho fechado por 0.4s. Funciona, mas é um limiar
único fixo para todo mundo: quem pisca devagar dispara cliques sem querer,
quem pisca rápido tem que forçar um fechamento desconfortável. E para o
público-alvo declarado no pré-projeto -- pessoas com espasmos -- um limiar
de duração é justamente o critério mais frágil.

Um classificador aprende o gesto DA PESSOA, a partir de exemplos que ela
mesma rotula. E usa mais evidência que só a duração.

Por que isso é viável
---------------------
Este é o raro caso em que os dados de treino são triviais de obter: a
pessoa sabe se a piscada foi intencional, então ela mesma rotula. Dez
minutos de coleta dão centenas de exemplos rotulados -- e é dado dela, na
iluminação dela, com a webcam dela.

Modelo: regressão logística sobre 7 features do formato da piscada. Simples
de propósito -- com dado pequeno, um modelo pequeno generaliza melhor, e
regressão logística deixa inspecionar o peso de cada feature (dá para ver
o que o modelo aprendeu, o que um classificador opaco não permite).
"""

import json
from pathlib import Path

import numpy as np

FEATURE_NAMES = (
    "duracao",            # quanto tempo o olho ficou fechado (s)
    "ear_minimo",         # quão fechado chegou a ficar
    "ear_queda",          # amplitude do fechamento (aberto -> mínimo)
    "velocidade_fechar",   # rapidez do fechamento (EAR/s)
    "velocidade_abrir",    # rapidez da abertura (EAR/s)
    "assimetria",          # diferença entre os dois olhos (pega piscada de um olho só)
    "planalto",            # fração do tempo em que ficou perto do mínimo
)


def extract_features(samples):
    """Extrai o vetor de features de uma piscada.

    `samples` é a sequência [(timestamp, ear_medio, ear_direito, ear_esquerdo)]
    cobrindo a piscada, de preferência com alguns frames antes e depois.
    Retorna None se a janela é curta demais para descrever o gesto.
    """
    if samples is None or len(samples) < 4:
        return None

    times = np.array([s[0] for s in samples], dtype=np.float64)
    ears = np.array([s[1] for s in samples], dtype=np.float64)
    right = np.array([s[2] for s in samples], dtype=np.float64)
    left = np.array([s[3] for s in samples], dtype=np.float64)

    duration = float(times[-1] - times[0])
    if duration <= 0:
        return None

    ear_min = float(ears.min())
    ear_open = float(max(ears[0], ears[-1]))  # referência de olho aberto
    drop = max(0.0, ear_open - ear_min)

    bottom = int(ears.argmin())
    # Velocidades de fechamento e abertura. O sinal de uma piscada
    # involuntária é um movimento balístico rápido nos dois sentidos; um
    # fechamento deliberado costuma ser mais controlado e sustentado.
    closing_time = float(times[bottom] - times[0])
    opening_time = float(times[-1] - times[bottom])
    closing_speed = drop / closing_time if closing_time > 1e-6 else 0.0
    opening_speed = drop / opening_time if opening_time > 1e-6 else 0.0

    asymmetry = float(np.abs(right - left).max())

    # Fração do tempo "no fundo": distingue um fechamento SUSTENTADO de um
    # pulso rápido, mesmo quando as duas piscadas têm duração parecida.
    if drop > 1e-6:
        near_bottom = ears < (ear_min + 0.2 * drop)
        plateau = float(near_bottom.sum()) / len(ears)
    else:
        plateau = 0.0

    return np.array(
        [duration, ear_min, drop, closing_speed, opening_speed, asymmetry, plateau],
        dtype=np.float64,
    )


class BlinkIntentClassifier:
    """Regressão logística treinada com gradiente, sem dependências extras.

    Scikit-learn faria isto em uma linha, mas o projeto não depende dele
    ainda e o modelo é pequeno o bastante para não justificar a dependência
    só por isso. A implementação é padrão: descida de gradiente com
    regularização L2 sobre features padronizadas.
    """

    FORMAT_VERSION = 1
    LEARNING_RATE = 0.5
    ITERATIONS = 4000
    L2 = 0.01

    # Abaixo desta confiança o classificador se abstém e o chamador usa o
    # limiar de duração como reserva. Errar um clique é pior que não clicar.
    DEFAULT_CONFIDENCE_THRESHOLD = 0.65

    def __init__(self):
        self._mean = None
        self._scale = None
        self._weights = None
        self._bias = 0.0
        self.training_accuracy = None
        self.sample_counts = (0, 0)  # (naturais, deliberadas)

    @property
    def is_trained(self):
        return self._weights is not None

    def train(self, vectors, labels):
        """Treina com vetores de features e rótulos (1 = deliberada).

        Retorna True se treinou. Exige exemplos das DUAS classes: um
        classificador treinado só com um rótulo não classifica nada, e
        aceitar isso em silêncio produziria um modelo que sempre concorda.
        """
        if len(vectors) < 6 or len(vectors) != len(labels):
            return False

        matrix = np.array(vectors, dtype=np.float64)
        target = np.array(labels, dtype=np.float64)
        positives = int(target.sum())
        negatives = len(target) - positives
        if positives < 3 or negatives < 3:
            return False

        self._mean = matrix.mean(axis=0)
        self._scale = matrix.std(axis=0)
        self._scale[self._scale < 1e-12] = 1.0
        standardized = (matrix - self._mean) / self._scale

        n_samples, n_features = standardized.shape
        weights = np.zeros(n_features, dtype=np.float64)
        bias = 0.0

        for _ in range(self.ITERATIONS):
            logits = standardized @ weights + bias
            predicted = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
            error = predicted - target
            weights -= self.LEARNING_RATE * ((standardized.T @ error) / n_samples + self.L2 * weights)
            bias -= self.LEARNING_RATE * error.mean()

        self._weights = weights
        self._bias = bias
        self.sample_counts = (negatives, positives)

        predictions = self.probability_of_batch(matrix) >= 0.5
        self.training_accuracy = float((predictions == (target >= 0.5)).mean())
        return True

    def probability_of_batch(self, matrix):
        standardized = (np.asarray(matrix, dtype=np.float64) - self._mean) / self._scale
        logits = standardized @ self._weights + self._bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))

    def probability(self, vector):
        """Probabilidade de a piscada ser deliberada, ou None se não treinado."""
        if not self.is_trained or vector is None:
            return None
        return float(self.probability_of_batch(np.array([vector]))[0])

    def weights_report(self):
        """Peso de cada feature, para inspecionar o que o modelo aprendeu.

        Features estão padronizadas, então os pesos são comparáveis entre si:
        o de maior módulo é o que mais pesa na decisão.
        """
        if not self.is_trained:
            return "não treinado"
        pairs = sorted(zip(FEATURE_NAMES, self._weights, strict=False), key=lambda p: -abs(p[1]))
        return " | ".join(f"{name}={weight:+.2f}" for name, weight in pairs)

    # ------------------------------------------------------------------
    def to_dict(self):
        return {
            "format_version": self.FORMAT_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "mean": self._mean.tolist(),
            "scale": self._scale.tolist(),
            "weights": self._weights.tolist(),
            "bias": float(self._bias),
            "training_accuracy": self.training_accuracy,
            "sample_counts": list(self.sample_counts),
        }

    def save(self, path):
        if not self.is_trained:
            raise ValueError("classificador não treinado")
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Carrega um classificador salvo, ou None se ausente/incompatível."""
        path = Path(path)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if data.get("format_version") != cls.FORMAT_VERSION:
            return None
        # Um modelo treinado com outro conjunto de features não pode ser
        # avaliado com o atual: os pesos não correspondem às colunas.
        if tuple(data.get("feature_names", ())) != FEATURE_NAMES:
            return None

        model = cls()
        try:
            model._mean = np.array(data["mean"], dtype=np.float64)
            model._scale = np.array(data["scale"], dtype=np.float64)
            model._weights = np.array(data["weights"], dtype=np.float64)
            model._bias = float(data["bias"])
        except (KeyError, TypeError, ValueError):
            return None
        model.training_accuracy = data.get("training_accuracy")
        model.sample_counts = tuple(data.get("sample_counts", (0, 0)))
        return model


class BlinkTracker:
    """Acompanha o EAR quadro a quadro e entrega piscadas completas.

    Mantém uma janela dos frames recentes para que a piscada entregue
    inclua alguns frames antes do fechamento -- sem eles não há referência
    de "olho aberto" e as features de amplitude e velocidade ficam erradas.
    """

    def __init__(self, closed_threshold=0.20, context_frames=6):
        self.closed_threshold = closed_threshold
        self.context_frames = context_frames
        self._recent = []       # janela de contexto antes da piscada
        self._current = None    # frames da piscada em andamento
        self.last_blink = None  # amostras da última piscada concluída

    def update(self, timestamp, ear, ear_right, ear_left):
        """Alimenta um frame. Devolve as amostras da piscada quando ela
        termina (o olho reabre), ou None."""
        if ear is None:
            return None

        sample = (timestamp, ear, ear_right, ear_left)
        closed = ear < self.closed_threshold

        if closed:
            if self._current is None:
                # Começa a piscada já com o contexto de olho aberto.
                self._current = list(self._recent[-self.context_frames:])
            self._current.append(sample)
            return None

        self._recent.append(sample)
        if len(self._recent) > self.context_frames * 3:
            self._recent = self._recent[-self.context_frames * 2:]

        if self._current is not None:
            # Olho reabriu: fecha a piscada incluindo este frame, para que a
            # velocidade de abertura possa ser medida.
            blink = self._current + [sample]
            self._current = None
            self.last_blink = blink
            return blink
        return None

    @property
    def closed_duration(self):
        """Quanto tempo o olho está fechado agora, em segundos. 0 se aberto."""
        if not self._current or len(self._current) < 2:
            return 0.0
        return float(self._current[-1][0] - self._current[0][0])

    @property
    def is_closed(self):
        return self._current is not None
