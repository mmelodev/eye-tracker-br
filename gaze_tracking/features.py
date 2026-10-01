"""Construção do vetor de entrada do modelo de calibração.

Separação de responsabilidades: o rastreador produz MEDIDAS brutas (razões
de olhar, ângulos de cabeça, tamanho da íris); este módulo monta a matriz
de projeto que o modelo consome (termos polinomiais, interações,
normalização). São coisas diferentes e mudam por motivos diferentes.

Por que mais features
---------------------
O modelo anterior recebia 2 números: a razão horizontal e a vertical, já
médias dos dois olhos. Isso descarta quase tudo o que o MediaPipe entrega
(478 landmarks e a matriz de pose de cabeça) e, pior, embute uma suposição
falsa: que a relação olhar->tela não depende da posição da cabeça.

Ela depende, e muito. A literatura mede o erro subindo de ~50mm para ~80mm
quando a cabeça se move (Falch & Lohan, 2024). Enquanto a pose de cabeça
fica FORA do modelo, esse efeito é ruído irredutível. Virando ENTRADA, o
modelo pode aprender a compensá-la -- é a diferença entre o mapa errar
quando você se mexe e o mapa saber o que fazer quando você se mexe.

Grupos de features
------------------
Cada grupo pode ser ligado/desligado para medir sua contribuição de fato,
em vez de assumir que ajuda. `DEFAULT_GROUPS` reflete o que ficou melhor na
validação.
"""

import math

import numpy as np

# Diâmetro físico médio da íris humana, em milímetros. É notavelmente
# constante entre pessoas adultas (~±0.5mm), o que é justamente o princípio
# que o MediaPipe usa para estimar distância a partir de uma câmera só.
IRIS_DIAMETER_MM = 11.7

ALL_GROUPS = ("gaze", "gaze_poly", "per_eye", "head_pose", "distance", "head_pos", "compensation")

# Definido após a validação empírica (ver testes): os grupos que de fato
# reduziram o erro em pontos não vistos, e não só o erro de ajuste.
DEFAULT_GROUPS = ("gaze", "gaze_poly", "per_eye", "head_pose", "distance", "compensation")


def euler_from_matrix(matrix):
    """Extrai (pitch, yaw, roll) em radianos de uma matriz de transformação
    4x4 (ou rotação 3x3), na convenção ZYX.

    Usada só como feature, então o que importa é ser consistente e contínua,
    não casar com alguma definição externa de ângulo.
    """
    rotation = np.asarray(matrix, dtype=np.float64)[:3, :3]
    sy = math.hypot(rotation[0, 0], rotation[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        # Configuração degenerada (gimbal lock): roll e yaw se confundem.
        pitch = math.atan2(-rotation[1, 2], rotation[1, 1])
        yaw = math.atan2(-rotation[2, 0], sy)
        roll = 0.0
    return pitch, yaw, roll


def build_vector(measurements, groups=DEFAULT_GROUPS):
    """Monta o vetor numérico de entrada a partir do dicionário de medidas.

    `measurements` é o que `MediaPipeGazeTracking.gaze_measurements()`
    devolve. Retorna None se faltar alguma medida essencial -- melhor não
    produzir amostra do que produzir uma com buraco.
    """
    if measurements is None:
        return None

    h = measurements.get("h")
    v = measurements.get("v")
    if h is None or v is None:
        return None

    values = []

    if "gaze" in groups:
        values += [h, v]

    if "gaze_poly" in groups:
        # Os mesmos termos do polinômio quadrático anterior, que já
        # provaram valer: acoplamento (h·v) e curvatura.
        values += [h * v, h * h, v * v]

    if "per_eye" in groups:
        # Os dois olhos separados, em vez da média. Um olho pode estar mais
        # ocluído ou mal detectado que o outro, e o modelo pode aprender a
        # pesá-los de forma diferente -- o que a média impede.
        for key in ("h_right", "v_right", "h_left", "v_left"):
            values.append(measurements.get(key, 0.0) or 0.0)

    if "head_pose" in groups:
        values += [
            measurements.get("pitch", 0.0) or 0.0,
            measurements.get("yaw", 0.0) or 0.0,
            measurements.get("roll", 0.0) or 0.0,
        ]

    if "distance" in groups:
        # Distância estimada pelo tamanho aparente da íris. Entra como
        # inverso porque é assim que escala geometricamente: o tamanho
        # aparente é inversamente proporcional à distância.
        depth = measurements.get("depth_mm")
        values.append(1000.0 / depth if depth else 0.0)

    if "head_pos" in groups:
        values += [
            measurements.get("face_x", 0.0) or 0.0,
            measurements.get("face_y", 0.0) or 0.0,
        ]

    if "compensation" in groups:
        # O coração da correção de pose: termos cruzados entre olhar e
        # cabeça. Sem eles o modelo só pode deslocar o mapa conforme a
        # cabeça; com eles pode mudar a ESCALA do mapa conforme a cabeça,
        # que é o que de fato acontece (virar a cabeça encurta a projeção
        # do movimento do olho na tela).
        pitch = measurements.get("pitch", 0.0) or 0.0
        yaw = measurements.get("yaw", 0.0) or 0.0
        roll = measurements.get("roll", 0.0) or 0.0
        values += [h * yaw, v * pitch, h * roll, v * roll, h * pitch, v * yaw]

    return np.array(values, dtype=np.float64)


def vector_size(groups=DEFAULT_GROUPS):
    """Quantas features o vetor terá para os grupos dados."""
    dummy = {
        "h": 0.5, "v": 0.5,
        "h_right": 0.5, "v_right": 0.5, "h_left": 0.5, "v_left": 0.5,
        "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
        "depth_mm": 600.0, "face_x": 0.5, "face_y": 0.5,
    }
    return len(build_vector(dummy, groups))


def describe_groups(groups=DEFAULT_GROUPS):
    return f"{len(groups)} grupos ({', '.join(groups)}) -> {vector_size(groups)} features"
