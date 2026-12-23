"""
inference_worker.py
====================
Etapa 8.3 - Hilo que, cada INFERENCE_INTERVAL_SEC, toma una copia del
buffer de camera_stream.py, muestrea 16 frames uniformemente (mismo
criterio que video_dataset.py/np.linspace), corre el detector, y aplica
suavizado por voto de las últimas SMOOTHING_WINDOW predicciones para
evitar que la alerta "parpadee" entre frame y frame.

Corre en un hilo independiente del capturador y del servidor web: si una
inferencia tarda, el video en vivo no se congela (lo sirve server.py aparte,
como passthrough directo desde la cámara).
"""

import threading
import time
from collections import deque

import numpy as np


def sample_frame_indices(total_frames, num_frames):
    """
    Debe coincidir EXACTAMENTE con el muestreo usado en video_dataset.py
    (Etapa 2) e inference.py (Etapa 7), para que el modelo vea el mismo
    tipo de entrada en vivo que en entrenamiento/evaluación: muestreo
    uniforme de `num_frames` índices a lo largo de todo el material
    disponible (si hay menos frames que num_frames, algunos se repiten).
    """
    indices = np.linspace(0, max(total_frames - 1, 0), num_frames)
    return indices.astype(int).tolist()


class InferenceWorker:
    def __init__(
        self,
        camera_stream,
        detector,
        num_frames=16,
        inference_interval_sec=2.0,
        smoothing_window=3,
        confidence_threshold=0.6,
    ):
        self.camera_stream = camera_stream
        self.detector = detector
        self.num_frames = num_frames
        self.inference_interval_sec = inference_interval_sec
        self.confidence_threshold = confidence_threshold

        # Historial de (label_index, confidence) de las últimas N inferencias,
        # para el voto de suavizado.
        self._history = deque(maxlen=smoothing_window)

        self._state_lock = threading.Lock()
        self._state = {
            "status": "warming_up",  # warming_up | ok | no_camera | error
            "display_label": None,  # "violence" | "non_violence" | "uncertain" | None
            "display_label_es": None,
            "confidence": None,
            "raw_label": None,
            "raw_confidence": None,
            "votes_window": [],
            "inference_time_sec": None,
            "last_update_ts": None,
        }

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=self.inference_interval_sec + 5.0)

    def get_state(self):
        with self._state_lock:
            return dict(self._state)

    def _set_state(self, **kwargs):
        with self._state_lock:
            self._state.update(kwargs)

    def _run(self):
        while not self._stop_event.is_set():
            loop_start = time.monotonic()
            try:
                self._tick()
            except Exception as e:
                # Un error puntual de inferencia no debe matar el hilo: se
                # reporta en el estado y se sigue intentando en el próximo ciclo.
                print(f"⚠️  Error en inference_worker: {e}")
                self._set_state(status="error", last_update_ts=time.time())

            elapsed = time.monotonic() - loop_start
            sleep_for = max(0.0, self.inference_interval_sec - elapsed)
            self._stop_event.wait(sleep_for)

    def _tick(self):
        if not self.camera_stream.is_connected:
            self._set_state(
                status="no_camera",
                display_label=None,
                display_label_es=None,
                last_update_ts=time.time(),
            )
            return

        frames = self.camera_stream.get_recent_frames()
        if len(frames) == 0:
            # La cámara está "conectada" pero aún no llegó ningún frame.
            self._set_state(status="warming_up", last_update_ts=time.time())
            return

        indices = sample_frame_indices(len(frames), self.num_frames)
        sampled = [frames[i] for i in indices]

        result = self.detector.predict_from_frames(sampled)

        raw_label = result["label_index"]
        raw_confidence = result["confidence"]

        self._history.append((raw_label, raw_confidence))

        display_label, display_confidence = self._smooth()

        display_label_es = {
            "violence": "Violencia",
            "non_violence": "No violencia",
            "uncertain": "Incierto",
        }.get(display_label)

        self._set_state(
            status="ok",
            display_label=display_label,
            display_label_es=display_label_es,
            confidence=display_confidence,
            raw_label=result["predicted_class"],
            raw_confidence=raw_confidence,
            votes_window=[label for label, _ in self._history],
            inference_time_sec=result["inference_time_sec"],
            last_update_ts=time.time(),
        )

    def _smooth(self):
        """
        Voto de mayoría sobre self._history (ej. 2 de las últimas 3
        predicciones dicen "violence" -> se muestra "violence"). La
        confianza mostrada es el promedio de confianza de las predicciones
        que coinciden con la etiqueta ganadora. Si esa confianza promedio
        queda por debajo de CONFIDENCE_THRESHOLD, se muestra "uncertain"
        en vez de forzar una alerta poco confiable.

        NOTA: esta fórmula exacta es un punto de partida razonable; la
        sub-etapa 8.7 (ajuste fino) es precisamente para calibrarla
        observando el comportamiento real del prototipo.
        """
        votes = [label for label, _ in self._history]
        violence_votes = sum(1 for v in votes if v == 1)
        majority_label = 1 if violence_votes * 2 > len(votes) else 0

        agreeing_confidences = [
            conf for label, conf in self._history if label == majority_label
        ]
        avg_confidence = (
            round(sum(agreeing_confidences) / len(agreeing_confidences), 4)
            if agreeing_confidences
            else 0.0
        )

        if avg_confidence < self.confidence_threshold:
            return "uncertain", avg_confidence

        return ("violence" if majority_label == 1 else "non_violence"), avg_confidence
