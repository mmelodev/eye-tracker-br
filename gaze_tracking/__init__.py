from .blink_intent import BlinkIntentClassifier, BlinkTracker, extract_features
from .mediapipe_tracking import MediaPipeGazeTracking
from .screen_calibration import ScreenCalibration

__all__ = [
    "MediaPipeGazeTracking",
    "GazeTracking",
    "ScreenCalibration",
    "BlinkIntentClassifier",
    "BlinkTracker",
    "extract_features",
]


def __getattr__(name):
    """Importa a base antiga (dlib) só quando alguém pede por ela.

    `GazeTracking` depende do dlib, cuja instalação é o maior atrito do
    projeto (compilação via CMake, sem wheel para versões recentes do
    Python). Como o MediaPipe passou a ser a base padrão, carregar o dlib
    na importação do pacote faria todo mundo pagar esse custo sem usar.
    """
    if name == "GazeTracking":
        from .gaze_tracking import GazeTracking

        return GazeTracking
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
