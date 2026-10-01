"""Rastreamento de olhar sobre o MediaPipe Face Landmarker.

Substitui a base de detecção do `GazeTracking` (dlib + limiarização de
contorno) mantendo exatamente a mesma interface pública, de modo que
`cursor_poc.py` e o `ScreenCalibration` funcionem sem alteração.

Por que trocar
--------------
Medição feita no Campo de Prova com a base antiga, em 12 alvos:

    correlação alvo x clique:  horizontal r=+0.11   vertical r=-0.000
    cobertura vertical do cursor: 33% do alcance pedido
    erro médio: 493 px, contra ~139 px do estado da arte com webcam

Ou seja: o sinal praticamente não carregava informação sobre a direção do
olhar, e nenhum ajuste de suavização ou ganho recupera isso. As duas
causas estruturais, e o que muda aqui:

1. A base antiga media a pupila relativa a um RECORTE da imagem. O recorte
   se desloca quando a cabeça se move, quando a pálpebra desce e quando a
   distância à câmera muda, então a mesma direção de olhar produzia
   valores diferentes. Aqui a íris é medida relativa aos CANTOS DO OLHO,
   que são referência anatômica estável -- é o vetor íris/canto que a
   literatura de gaze estimation usa justamente por isso.

2. O eixo vertical estava morto porque `vertical_ratio` dividia a posição
   da pupila pela ALTURA do olho, e a altura do olho colapsa quando a
   pessoa olha para baixo ou semicerra os olhos: a própria referência
   encolhia junto com o sinal. Aqui o deslocamento vertical é normalizado
   pela LARGURA do olho (canto a canto), que não muda com a pálpebra.
"""

import math

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from pathlib import Path

from .features import IRIS_DIAMETER_MM, euler_from_matrix


class MediaPipeGazeTracking:
    """Mesma interface pública de `GazeTracking`, outra base de detecção."""

    # Índices do Face Mesh (478 landmarks, com refinamento de íris).
    #
    # ATENÇÃO ao eixo de cada olho: os dois vão do canto mais à ESQUERDA da
    # imagem para o canto mais à DIREITA da imagem -- e não do canto interno
    # para o externo de cada olho. Se usássemos a convenção anatômica, o
    # "externo" apontaria para lados opostos nos dois olhos, e a média dos
    # dois cancelaria justamente o sinal que queremos medir.
    RIGHT_EYE_AXIS = (33, 133)  # olho que aparece à esquerda da imagem
    LEFT_EYE_AXIS = (362, 263)  # olho que aparece à direita da imagem

    RIGHT_IRIS_RING = (469, 470, 471, 472)
    LEFT_IRIS_RING = (474, 475, 476, 477)

    # Pontos para o Eye Aspect Ratio, na ordem do artigo de Soukupová &
    # Čech: [canto, pálpebra sup. 1, pálpebra sup. 2, canto oposto,
    # pálpebra inf. 2, pálpebra inf. 1].
    RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
    LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)

    # EAR abaixo disso conta como olho fechado. Olho aberto fica tipicamente
    # entre 0.25 e 0.35; fechado cai para perto de zero.
    EAR_CLOSED_THRESHOLD = 0.20

    # Escala que converte o deslocamento vertical (medido em larguras de
    # olho) para a faixa nominal 0..1 de `vertical_ratio()`. Um olhar para
    # cima/baixo desloca a íris por uma fração pequena da largura do olho,
    # então a escala precisa ser generosa para não saturar.
    VERTICAL_SPAN_IN_EYE_WIDTHS = 0.45

    def __init__(self, mirrored=False, num_faces=1, model_path=None):
        """
        Arguments:
            mirrored (bool): igual ao GazeTracking original -- inverte o
                que `is_left()`/`is_right()` reportam, para casar com uma
                prévia espelhada. Não afeta os ratios nem a calibração.
            num_faces (int): quantos rostos procurar. Com mais de um, o
                maior (mais próximo da câmera) é usado, como na base
                anterior.
            model_path (str): caminho do `face_landmarker.task`.
        """
        self.frame = None
        self.mirrored = mirrored
        self._landmarks = None  # landmarks do rosto escolhido, em pixels
        self._transform = None  # matriz 4x4 de pose de cabeça do rosto escolhido
        self._frame_index = 0

        if model_path is None:
            model_path = Path(__file__).parent / "trained_models" / "face_landmarker.task"
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modelo do MediaPipe não encontrado em '{model_path}'. "
                "Baixe face_landmarker.task de "
                "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            )

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            # VIDEO já faz rastreamento entre frames internamente, que era
            # o papel do correlation_tracker na base anterior.
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max(1, num_faces),
            # Matriz de pose de cabeça, calculada pelo próprio MediaPipe
            # contra o modelo canônico de face. Preferível a estimar ângulos
            # por proxy geométrico (inclinação da linha dos olhos etc.):
            # é métrica e não depende de eu escolher bem os landmarks.
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    # ------------------------------------------------------------------
    # Ciclo de vida
    # ------------------------------------------------------------------
    def refresh(self, frame):
        """Recebe um frame BGR (como o do OpenCV) e o analisa."""
        self.frame = frame
        self._landmarks = None
        self._transform = None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # O timestamp precisa ser estritamente crescente no modo VIDEO.
        self._frame_index += 1
        result = self._landmarker.detect_for_video(image, self._frame_index)

        if not result.face_landmarks:
            return

        height, width = frame.shape[:2]
        faces = [
            np.array([(lm.x * width, lm.y * height) for lm in face], dtype=np.float64)
            for face in result.face_landmarks
        ]
        chosen = self._select_face(faces)
        self._landmarks = chosen

        # A matriz de pose vem na mesma ordem dos rostos, então precisa ser
        # pareada com o rosto que foi escolhido, não com o primeiro.
        matrices = getattr(result, "facial_transformation_matrixes", None)
        if matrices:
            index = next((i for i, f in enumerate(faces) if f is chosen), 0)
            if index < len(matrices):
                self._transform = np.asarray(matrices[index], dtype=np.float64)

    def close(self):
        """Libera o modelo. Opcional: o processo saindo já resolve."""
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @staticmethod
    def _select_face(faces):
        """Escolhe o rosto mais proeminente (maior caixa delimitadora)
        quando há mais de um em cena, como fazia a base anterior."""
        def area(points):
            spread = points.max(axis=0) - points.min(axis=0)
            return float(spread[0] * spread[1])

        return max(faces, key=area)

    # ------------------------------------------------------------------
    # Geometria do olhar
    # ------------------------------------------------------------------
    def _iris_center(self, ring_indices):
        return self._landmarks[list(ring_indices)].mean(axis=0)

    def _eye_frame(self, axis_indices, ring_indices):
        """Devolve (t, d) para um olho.

        `t` é a posição da íris ao longo do eixo canto-a-canto: 0 no canto
        mais à esquerda da imagem, 1 no mais à direita.
        `d` é o deslocamento perpendicular a esse eixo, em larguras de
        olho, positivo para baixo na imagem.

        Projetar sobre o eixo dos cantos, em vez de usar x/y direto, deixa
        a medida imune à inclinação da cabeça (roll) e à escala -- girar a
        cabeça de lado não muda `t` se o olhar não mudou.
        """
        start = self._landmarks[axis_indices[0]]
        end = self._landmarks[axis_indices[1]]
        iris = self._iris_center(ring_indices)

        axis = end - start
        width_sq = float(axis @ axis)
        if width_sq == 0:
            return None, None

        relative = iris - start
        t = float(relative @ axis) / width_sq

        # Normal do eixo, apontando para baixo na imagem.
        width = math.sqrt(width_sq)
        normal = np.array([-axis[1], axis[0]]) / width
        d = float(relative @ normal) / width
        return t, d

    def _both_eyes(self):
        """Média dos dois olhos, ou None se não houver rosto."""
        if self._landmarks is None:
            return None, None

        right_t, right_d = self._eye_frame(self.RIGHT_EYE_AXIS, self.RIGHT_IRIS_RING)
        left_t, left_d = self._eye_frame(self.LEFT_EYE_AXIS, self.LEFT_IRIS_RING)
        if right_t is None or left_t is None:
            return None, None

        return (right_t + left_t) / 2, (right_d + left_d) / 2

    @property
    def pupils_located(self):
        """True quando há um rosto com íris detectadas neste frame."""
        return self._landmarks is not None

    def horizontal_ratio(self):
        """Posição horizontal do olhar, crescendo para a direita da imagem.

        Ao contrário da base anterior, isto é a posição da íris entre os
        dois cantos do olho, não dentro de um recorte arbitrário. O valor
        fica tipicamente entre 0.3 e 0.7 -- a calibração de tela mede a
        faixa real de cada pessoa, então a escala absoluta não importa.
        """
        t, _ = self._both_eyes()
        return t

    def vertical_ratio(self):
        """Posição vertical do olhar, crescendo para baixo.

        O deslocamento perpendicular ao eixo dos cantos é normalizado pela
        LARGURA do olho, e não pela altura: a largura canto-a-canto não
        muda quando a pálpebra desce, enquanto a altura colapsa junto com
        o olhar -- foi o que matou este eixo na base anterior.

        Pode passar levemente de 0..1 em olhares extremos; isso é
        deliberado, porque cortar a faixa destruiria alcance que a
        calibração sabe aproveitar.
        """
        _, d = self._both_eyes()
        if d is None:
            return None
        return 0.5 + d / self.VERTICAL_SPAN_IN_EYE_WIDTHS

    def head_pose(self):
        """(pitch, yaw, roll) da cabeça em radianos, ou None.

        Vem da matriz de transformação facial que o próprio MediaPipe
        calcula contra seu modelo canônico de face -- métrica, e sem
        depender de eu escolher bem landmarks para estimar o ângulo.
        """
        if self._transform is None:
            return None
        return euler_from_matrix(self._transform)

    def iris_diameter_px(self):
        """Diâmetro aparente da íris em pixels (média dos dois olhos).

        Serve como medida de distância: o diâmetro físico da íris é
        notavelmente constante entre pessoas (~11.7 mm), então o tamanho
        aparente é essencialmente uma leitura de profundidade.
        """
        if self._landmarks is None:
            return None
        diameters = []
        for ring in (self.RIGHT_IRIS_RING, self.LEFT_IRIS_RING):
            points = self._landmarks[list(ring)]
            center = points.mean(axis=0)
            diameters.append(2.0 * float(np.linalg.norm(points - center, axis=1).mean()))
        return float(np.mean(diameters))

    def depth_mm(self, focal_length_px=None):
        """Distância estimada do rosto à câmera, em milímetros.

        Usa a relação de pinhole entre tamanho físico e tamanho aparente da
        íris. Sem a distância focal real da webcam, assume um valor típico
        proporcional à largura do frame -- o que é suficiente aqui, porque
        esta medida entra como FEATURE de um modelo calibrado por pessoa: um
        erro de escala constante é absorvido pelo próprio ajuste.
        """
        diameter = self.iris_diameter_px()
        if not diameter or self.frame is None:
            return None
        if focal_length_px is None:
            # Aproximação comum para webcams: distância focal ~ largura do
            # frame (campo de visão horizontal de ~53 graus).
            focal_length_px = float(self.frame.shape[1])
        return focal_length_px * IRIS_DIAMETER_MM / diameter

    def gaze_measurements(self):
        """Todas as medidas brutas do frame atual, num dicionário.

        É a entrada do construtor de features (`features.build_vector`).
        Retorna None se não há rosto detectado.
        """
        if self._landmarks is None:
            return None

        right_t, right_d = self._eye_frame(self.RIGHT_EYE_AXIS, self.RIGHT_IRIS_RING)
        left_t, left_d = self._eye_frame(self.LEFT_EYE_AXIS, self.LEFT_IRIS_RING)
        if right_t is None or left_t is None:
            return None

        pose = self.head_pose()
        pitch, yaw, roll = pose if pose else (None, None, None)

        height, width = self.frame.shape[:2]
        face_center = self._landmarks.mean(axis=0)

        def to_vertical(d):
            return 0.5 + d / self.VERTICAL_SPAN_IN_EYE_WIDTHS

        return {
            "h": (right_t + left_t) / 2,
            "v": to_vertical((right_d + left_d) / 2),
            "h_right": right_t,
            "v_right": to_vertical(right_d),
            "h_left": left_t,
            "v_left": to_vertical(left_d),
            "pitch": pitch,
            "yaw": yaw,
            "roll": roll,
            "depth_mm": self.depth_mm(),
            # Posição do rosto no frame, normalizada: captura translação da
            # cabeça, que a pose angular não descreve.
            "face_x": float(face_center[0]) / width,
            "face_y": float(face_center[1]) / height,
            "ear": self.eye_aspect_ratio(),
        }

    def pupil_left_coords(self):
        """Coordenadas (x, y) da íris que aparece à esquerda da imagem."""
        if self._landmarks is None:
            return None
        x, y = self._iris_center(self.RIGHT_IRIS_RING)
        return (x, y)

    def pupil_right_coords(self):
        """Coordenadas (x, y) da íris que aparece à direita da imagem."""
        if self._landmarks is None:
            return None
        x, y = self._iris_center(self.LEFT_IRIS_RING)
        return (x, y)

    # ------------------------------------------------------------------
    # Direção e piscada
    # ------------------------------------------------------------------
    def is_right(self):
        """True se o olhar está deslocado para um lado.

        Segue a mesma convenção da base anterior: por padrão descreve a
        direção como vista no frame cru da câmera. Passe `mirrored=True`
        se a sua prévia for espelhada. Para mover cursor, prefira
        `horizontal_ratio()` com calibração -- ela mede a direção real sem
        depender desta convenção.
        """
        ratio = self.horizontal_ratio()
        if ratio is None:
            return None
        return ratio >= 0.60 if self.mirrored else ratio <= 0.40

    def is_left(self):
        """True se o olhar está deslocado para o outro lado. Ver `is_right()`."""
        ratio = self.horizontal_ratio()
        if ratio is None:
            return None
        return ratio <= 0.40 if self.mirrored else ratio >= 0.60

    def is_center(self):
        """True se o olhar não está deslocado para nenhum dos lados."""
        if not self.pupils_located:
            return None
        return self.is_right() is not True and self.is_left() is not True

    def _eye_aspect_ratio(self, indices):
        p = [self._landmarks[i] for i in indices]
        horizontal = np.linalg.norm(p[0] - p[3])
        if horizontal == 0:
            return None
        vertical = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
        return float(vertical / (2 * horizontal))

    def is_blinking(self):
        """True quando os olhos estão fechados.

        Usa o Eye Aspect Ratio (razão entre abertura vertical e largura do
        olho), que vem só da geometria das pálpebras -- continua valendo
        com o olho fechado, quando a íris não é visível. Esse era o bug da
        base anterior, que exigia a pupila localizada justamente no
        momento em que ela não pode estar.
        """
        if self._landmarks is None:
            return False

        right = self._eye_aspect_ratio(self.RIGHT_EYE_EAR)
        left = self._eye_aspect_ratio(self.LEFT_EYE_EAR)
        if right is None or left is None:
            return False

        return ((right + left) / 2) < self.EAR_CLOSED_THRESHOLD

    def eye_aspect_ratio(self):
        """EAR médio dos dois olhos, exposto para calibrar o limiar de
        piscada por pessoa. Retorna None sem rosto detectado."""
        if self._landmarks is None:
            return None
        right = self._eye_aspect_ratio(self.RIGHT_EYE_EAR)
        left = self._eye_aspect_ratio(self.LEFT_EYE_EAR)
        if right is None or left is None:
            return None
        return (right + left) / 2

    # ------------------------------------------------------------------
    # Visualização
    # ------------------------------------------------------------------
    def annotated_frame(self):
        """Frame com as íris e o eixo canto-a-canto de cada olho marcados.

        O eixo é desenhado de propósito: é a referência de medida, então
        vê-lo grudado nos cantos do olho enquanto a cabeça se mexe é a
        confirmação visual de que a medida está estável.
        """
        frame = self.frame.copy()
        if self._landmarks is None:
            return frame

        iris_color = (0, 255, 0)
        axis_color = (255, 176, 0)

        for axis_indices, ring in (
            (self.RIGHT_EYE_AXIS, self.RIGHT_IRIS_RING),
            (self.LEFT_EYE_AXIS, self.LEFT_IRIS_RING),
        ):
            start = self._landmarks[axis_indices[0]]
            end = self._landmarks[axis_indices[1]]
            cv2.line(frame, tuple(np.round(start).astype(int)), tuple(np.round(end).astype(int)), axis_color, 1)

            ring_points = self._landmarks[list(ring)]
            center = ring_points.mean(axis=0)
            radius = float(np.linalg.norm(ring_points - center, axis=1).mean())
            center_int = tuple(np.round(center).astype(int))
            cv2.circle(frame, center_int, max(1, int(round(radius))), iris_color, 1)
            cv2.drawMarker(frame, center_int, iris_color, cv2.MARKER_CROSS, 8, 1)

        return frame
