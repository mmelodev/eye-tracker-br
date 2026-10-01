"""Mapeia medidas de olhar para coordenadas absolutas de tela.

Isto é separado de `calibration.py` (que calibra o limiar de binarização da
íris na base antiga): esta camada calibra o mapeamento de "para onde o olho
aponta" para "que ponto do monitor é esse" -- algo específico de cada
pessoa, cada posição de webcam e cada monitor.

Modelo: regressão ridge
-----------------------
Duas regressões lineares regularizadas (uma para x, uma para y) sobre o
vetor de features de `features.py`, que inclui razões de olhar, termos
polinomiais, pose de cabeça e interações entre olhar e cabeça.

Por que ridge, e não mínimos quadrados puro: com mais features que as 2
originais, mínimos quadrados sobreajusta -- isso não é hipótese, foi medido
neste projeto. Ao testar uma base polinomial cúbica (9 termos contra 6), o
erro nos pontos de calibração caiu de 38px para 28px e o erro EM USO subiu
de 29px para 33px. O ajuste ficou melhor onde não importa e pior onde
importa.

Ridge penaliza coeficientes grandes, o que faz o modelo preferir
explicações suaves em vez de passar exatamente por cada amostra. O peso
dessa penalidade (alpha) não é escolhido a dedo: é selecionado por
validação cruzada, ou seja, medindo o desempenho em amostras que aquele
ajuste não viu.

Features precisam ser padronizadas antes: pose de cabeça está em radianos
(~0.1), razões de olhar em ~0.5, profundidade inversa em ~1.7. Sem
padronizar, a penalidade do ridge recairia desproporcionalmente sobre quem
tem escala pequena, que não tem nada a ver com importância.
"""

import json
from pathlib import Path

import numpy as np

from .features import DEFAULT_GROUPS, build_vector


class ScreenCalibration:
    """Mapeamento de medidas de olhar para pixels da tela, via ridge."""

    # Versão do formato salvo. Um arquivo de versão diferente é recusado no
    # load, forçando recalibração, em vez de produzir um mapa errado sem
    # aviso nenhum.
    FORMAT_VERSION = 4

    MIN_SAMPLES = 12

    # Acima deste desvio em relação à pose de cabeça vista na calibração, o
    # modelo está extrapolando: ele nunca viu a cabeça nessa posição e não
    # tem como saber o que fazer. Vale avisar em vez de errar em silêncio.
    POSE_DRIFT_WARNING = 2.5

    # Valores de alpha testados na validação cruzada. A faixa é ampla de
    # propósito: o melhor valor depende de quantas amostras existem e de
    # quão ruidosas são, e isso varia por pessoa e por sessão.
    ALPHA_CANDIDATES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    CV_FOLDS = 5

    # --- Rejeição de amostra ruim ---------------------------------------
    # Uma amostra pode sair errada por motivos banais: a pessoa piscou no
    # meio da coleta, desviou o olhar, ou a detecção falhou. Ridge é mais
    # robusto que mínimos quadrados puro, mas ainda deforma o mapa para
    # acomodar um desvio grosseiro. Com amostras de sobra, vale mais
    # descartá-la.
    OUTLIER_RESIDUAL_MULTIPLE = 3.0
    OUTLIER_MIN_SCREEN_FRACTION = 0.04
    MAX_OUTLIER_FRACTION = 0.25

    def __init__(self, screen_width, screen_height, groups=DEFAULT_GROUPS):
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.groups = tuple(groups)
        self._vectors = []  # features de cada amostra
        self._targets = []  # (x_tela, y_tela) de cada amostra
        # Pose de cabeça crua de cada amostra, guardada em paralelo. Está
        # embutida no vetor de features, mas em posições que dependem dos
        # grupos ativos -- guardar separado deixa o diagnóstico de pose
        # funcionar independente da configuração do modelo.
        self._poses = []
        self._mean = None
        self._scale = None
        self._coef_x = None
        self._coef_y = None
        self._alpha = None
        self._used = []
        self._discarded = []

    # ------------------------------------------------------------------
    # Coleta
    # ------------------------------------------------------------------
    def add_measurement(self, measurements, screen_x, screen_y):
        """Registra uma amostra a partir das medidas brutas do rastreador.

        Devolve True se a amostra foi aceita. Amostras sem as medidas
        essenciais são recusadas em silêncio -- é normal acontecer em frames
        onde a detecção falhou, e não é motivo para interromper a coleta.
        """
        vector = build_vector(measurements, self.groups)
        if vector is None or not np.all(np.isfinite(vector)):
            return False
        self._vectors.append(vector)
        self._targets.append((float(screen_x), float(screen_y)))
        self._poses.append((
            measurements.get("pitch") or 0.0,
            measurements.get("yaw") or 0.0,
            measurements.get("roll") or 0.0,
        ))
        return True

    @property
    def sample_count(self):
        return len(self._vectors)

    @property
    def is_calibrated(self):
        return self._coef_x is not None and self._coef_y is not None

    @property
    def discarded_count(self):
        return len(self._discarded)

    @property
    def alpha(self):
        return self._alpha

    # ------------------------------------------------------------------
    # Ajuste
    # ------------------------------------------------------------------
    def _standardize_params(self, matrix):
        mean = matrix.mean(axis=0)
        scale = matrix.std(axis=0)
        # Feature constante (desvio zero) não carrega informação; manter a
        # escala em 1 evita divisão por zero e a deixa virar zero após
        # centrar, que é o efeito correto.
        scale[scale < 1e-12] = 1.0
        return mean, scale

    @staticmethod
    def _ridge(matrix, target, alpha):
        """Resolve ridge em forma fechada, com intercepto separado.

        O intercepto não é penalizado (entra como média do alvo sobre dados
        centrados), porque penalizá-lo empurraria as previsões para zero em
        vez de para a média -- que é o comportamento desejado.
        """
        n_features = matrix.shape[1]
        gram = matrix.T @ matrix + alpha * np.eye(n_features)
        return np.linalg.solve(gram, matrix.T @ target)

    def _fit_subset(self, indices, alpha):
        """Ajusta com as amostras dadas e um alpha dado.

        Devolve (mean, scale, coef_x, coef_y, intercept_x, intercept_y).
        """
        matrix = np.array([self._vectors[i] for i in indices], dtype=np.float64)
        targets = np.array([self._targets[i] for i in indices], dtype=np.float64)

        mean, scale = self._standardize_params(matrix)
        standardized = (matrix - mean) / scale

        intercepts = targets.mean(axis=0)
        centered = targets - intercepts

        coef_x = self._ridge(standardized, centered[:, 0], alpha)
        coef_y = self._ridge(standardized, centered[:, 1], alpha)
        return mean, scale, coef_x, coef_y, intercepts[0], intercepts[1]

    def _cv_error(self, indices, alpha):
        """Erro médio de validação cruzada para um alpha.

        Divide as amostras em blocos, ajusta sem cada bloco e mede nele.
        É o que distingue "o modelo decorou as amostras" de "o modelo
        aprendeu o mapeamento".
        """
        folds = min(self.CV_FOLDS, len(indices))
        if folds < 2:
            return float("inf")

        # Embaralhamento determinístico: o resultado da seleção de alpha não
        # deve variar entre execuções com os mesmos dados.
        order = np.random.RandomState(0).permutation(len(indices))
        shuffled = [indices[i] for i in order]
        errors = []

        for fold in range(folds):
            validation = shuffled[fold::folds]
            training = [i for i in shuffled if i not in set(validation)]
            if len(training) <= 1 or not validation:
                continue
            try:
                params = self._fit_subset(training, alpha)
            except np.linalg.LinAlgError:
                return float("inf")
            for i in validation:
                px, py = self._predict_with(params, self._vectors[i])
                tx, ty = self._targets[i]
                errors.append(float(np.hypot(px - tx, py - ty)))

        return float(np.mean(errors)) if errors else float("inf")

    def _predict_with(self, params, vector):
        mean, scale, coef_x, coef_y, intercept_x, intercept_y = params
        standardized = (vector - mean) / scale
        return (
            float(standardized @ coef_x) + intercept_x,
            float(standardized @ coef_y) + intercept_y,
        )

    def fit(self):
        """Ajusta o modelo: escolhe alpha por validação cruzada, descarta
        amostras grosseiramente erradas e reajusta.

        Retorna True se o ajuste foi possível.
        """
        if self.sample_count < self.MIN_SAMPLES:
            return False

        indices = list(range(self.sample_count))

        # 1. Escolhe alpha medindo em amostras não vistas por cada ajuste.
        best_alpha, best_error = None, float("inf")
        for alpha in self.ALPHA_CANDIDATES:
            error = self._cv_error(indices, alpha)
            if error < best_error:
                best_alpha, best_error = alpha, error
        if best_alpha is None:
            return False

        try:
            params = self._fit_subset(indices, best_alpha)
        except np.linalg.LinAlgError:
            return False

        # 2. Descarta amostras com desvio grosseiro e reajusta sem elas.
        max_discards = int(self.sample_count * self.MAX_OUTLIER_FRACTION)
        absolute_floor = self.screen_width * self.OUTLIER_MIN_SCREEN_FRACTION
        discarded = []

        while len(discarded) < max_discards and len(indices) > self.MIN_SAMPLES:
            residuals = {}
            for i in indices:
                px, py = self._predict_with(params, self._vectors[i])
                tx, ty = self._targets[i]
                residuals[i] = float(np.hypot(px - tx, py - ty))

            worst = max(residuals, key=residuals.get)
            worst_residual = residuals[worst]
            median_residual = float(np.median(list(residuals.values())))
            if not (
                worst_residual > absolute_floor
                and worst_residual > median_residual * self.OUTLIER_RESIDUAL_MULTIPLE
            ):
                break

            candidate = [i for i in indices if i != worst]
            try:
                refitted = self._fit_subset(candidate, best_alpha)
            except np.linalg.LinAlgError:
                break

            indices = candidate
            discarded.append((worst, worst_residual))
            params = refitted

        self._mean, self._scale, self._coef_x, self._coef_y, self._intercept_x, self._intercept_y = params
        self._alpha = best_alpha
        self._used = indices
        self._discarded = discarded
        return True

    # ------------------------------------------------------------------
    # Uso
    # ------------------------------------------------------------------
    def map_measurements(self, measurements):
        """Converte medidas brutas no ponto (x, y) da tela, ou None.

        O resultado é limitado às bordas da tela: fora da região amostrada
        na calibração o modelo extrapola, e sem esse limite um olhar um
        pouco além da borda jogaria o cursor longe demais.
        """
        if not self.is_calibrated:
            return None
        vector = build_vector(measurements, self.groups)
        if vector is None or not np.all(np.isfinite(vector)):
            return None

        params = (self._mean, self._scale, self._coef_x, self._coef_y, self._intercept_x, self._intercept_y)
        x, y = self._predict_with(params, vector)
        x = min(float(self.screen_width), max(0.0, x))
        y = min(float(self.screen_height), max(0.0, y))
        return (x, y)

    def residuals(self):
        """Erro do modelo nas amostras que ele usou, em pixels.

        Devolve (médio, máximo). Atenção: isto NÃO é a precisão esperada em
        uso -- é o erro nos dados de treino, que sempre subestima. Use
        `cross_validation_error()` para a estimativa honesta.
        """
        if not self.is_calibrated or not self._used:
            return None, None
        params = (self._mean, self._scale, self._coef_x, self._coef_y, self._intercept_x, self._intercept_y)
        errors = []
        for i in self._used:
            px, py = self._predict_with(params, self._vectors[i])
            tx, ty = self._targets[i]
            errors.append(float(np.hypot(px - tx, py - ty)))
        return float(np.mean(errors)), float(np.max(errors))

    def cross_validation_error(self):
        """Erro estimado em dados NÃO vistos, via validação cruzada.

        É a estimativa honesta da precisão em uso. Bem mais informativa que
        o resíduo de treino, e é o número que deve ser comparado entre
        configurações diferentes do modelo.
        """
        if not self.is_calibrated or not self._used:
            return None
        return self._cv_error(self._used, self._alpha)

    def region_report(self):
        """Erro médio por região da tela, numa grade 3x3.

        Um erro médio único esconde o que importa: quase sempre a precisão
        não é uniforme. Saber QUE região está ruim é o que diz o que fazer
        -- erro só nas bordas aponta faixa de olhar insuficiente na
        calibração; erro só de um lado aponta iluminação assimétrica ou
        webcam descentralizada; erro uniforme aponta ruído de detecção.
        """
        if not self.is_calibrated or not self._used:
            return None

        params = (self._mean, self._scale, self._coef_x, self._coef_y, self._intercept_x, self._intercept_y)
        buckets = {}
        for i in self._used:
            tx, ty = self._targets[i]
            col = min(2, int(tx / (self.screen_width / 3)))
            row = min(2, int(ty / (self.screen_height / 3)))
            px, py = self._predict_with(params, self._vectors[i])
            buckets.setdefault((row, col), []).append(float(np.hypot(px - tx, py - ty)))

        return {key: float(np.mean(values)) for key, values in buckets.items()}

    def format_region_report(self):
        """Desenha o erro por região como uma grade de texto, em pixels."""
        report = self.region_report()
        if not report:
            return "sem dados por região"

        labels = ("esq", "centro", "dir")
        rows = ("topo ", "meio ", "base ")
        lines = ["          " + "".join(f"{label:>9}" for label in labels)]
        for row in range(3):
            cells = []
            for col in range(3):
                error = report.get((row, col))
                cells.append(f"{error:>8.0f}p" if error is not None else f"{'--':>9}")
            lines.append(f"    {rows[row]} " + "".join(cells))
        return "\n".join(lines)

    def pose_envelope(self):
        """Faixa de pose de cabeça observada durante a calibração.

        Devolve (média, desvio-padrão) por ângulo, em radianos, ou None.
        """
        if not self._poses:
            return None
        poses = np.array([self._poses[i] for i in (self._used or range(len(self._poses)))], dtype=np.float64)
        std = poses.std(axis=0)
        # Piso no desvio: com a cabeça muito parada na calibração, o desvio
        # tende a zero e qualquer movimento viraria "deriva infinita".
        std[std < 1e-3] = 1e-3
        return poses.mean(axis=0), std

    def pose_drift(self, measurements):
        """Quão longe a pose de cabeça atual está da vista na calibração.

        Devolve o maior afastamento entre os três ângulos, em desvios-padrão
        (0 = exatamente na média da calibração). Acima de
        POSE_DRIFT_WARNING o modelo está extrapolando: ele nunca viu a
        cabeça assim, e o erro cresce sem que nada o avise.
        """
        envelope = self.pose_envelope()
        if envelope is None or measurements is None:
            return None
        mean, std = envelope
        current = np.array([
            measurements.get("pitch") or 0.0,
            measurements.get("yaw") or 0.0,
            measurements.get("roll") or 0.0,
        ], dtype=np.float64)
        return float(np.max(np.abs(current - mean) / std))

    def describe(self):
        """Resumo textual da qualidade do ajuste, para log."""
        if not self.is_calibrated:
            return f"sem calibração ({self.sample_count} amostras)"
        mean_error, max_error = self.residuals()
        cv_error = self.cross_validation_error()
        text = (
            f"{len(self._used)} de {self.sample_count} amostras | "
            f"{len(self._vectors[0])} features | alpha={self._alpha:g} | "
            f"treino: {mean_error:.0f} px (pior {max_error:.0f}) | "
            f"validação cruzada: {cv_error:.0f} px"
        )
        if self._discarded:
            text += f" | {len(self._discarded)} amostras descartadas por desvio grosseiro"
        return text

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------
    def to_dict(self):
        return {
            "format_version": self.FORMAT_VERSION,
            "screen_width": self.screen_width,
            "screen_height": self.screen_height,
            "groups": list(self.groups),
            # Guarda as AMOSTRAS, não os coeficientes: assim uma mudança no
            # modelo (features, alpha, regularização) reaproveita a
            # calibração já feita em vez de exigir que a pessoa refaça.
            "vectors": [v.tolist() for v in self._vectors],
            "targets": [list(t) for t in self._targets],
            "poses": [list(p) for p in self._poses],
        }

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path, screen_width, screen_height, groups=DEFAULT_GROUPS):
        """Carrega uma calibração salva, ou None.

        Recusa (devolvendo None, o que faz o chamador recalibrar) quando o
        arquivo não existe, está ilegível, é de outra versão do formato, foi
        salvo para outra resolução, usa outro conjunto de features, ou não
        reajusta. Qualquer um desses casos daria um mapeamento errado
        silencioso.
        """
        path = Path(path)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if data.get("format_version") != cls.FORMAT_VERSION:
            return None
        if data.get("screen_width") != screen_width or data.get("screen_height") != screen_height:
            return None
        if tuple(data.get("groups", ())) != tuple(groups):
            return None

        calibration = cls(screen_width, screen_height, groups)
        try:
            calibration._vectors = [np.array(v, dtype=np.float64) for v in data["vectors"]]
            calibration._targets = [tuple(t) for t in data["targets"]]
            calibration._poses = [tuple(p) for p in data["poses"]]
        except (KeyError, TypeError, ValueError):
            return None
        if len(calibration._poses) != len(calibration._vectors):
            return None

        if not calibration.fit():
            return None
        return calibration
