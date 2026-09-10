"""
camera_stream.py
=================
Etapa 8.2 - Hilo de captura de video + buffer circular en memoria.

Abre el stream MJPEG de la cámara (app "IP Webcam" en Android, o cualquier
URL/índice que acepte cv2.VideoCapture) en un hilo dedicado que corre en
loop continuo. Cada frame leído se guarda junto a su timestamp; el buffer
se recorta por VENTANA DE TIEMPO (no por cantidad fija de frames), porque
el frame rate real de un stream MJPEG por Wi-Fi es variable (compresión,
congestión de red, etc.) y un maxlen fijo de frames no garantiza cubrir
siempre BUFFER_DURATION_SEC de video real.

Se prueba primero contra un archivo de video local (cv2.VideoCapture acepta
tanto una URL http como una ruta de archivo) antes de usar la IP cam real,
tal como indica el plan de la etapa (8.2 antes de 8.6).
"""

import threading
import time
from collections import deque

import cv2


class CameraStream:
    def __init__(self, source, buffer_duration_sec=6.0, reconnect_delay_sec=2.0):
        """
        source: URL del stream MJPEG (ej. "http://192.168.1.100:8080/video")
                o ruta a un archivo de video local (para probar sin la
                cámara real, ver sub-etapa 8.2) o índice de webcam (0, 1, ...).
        buffer_duration_sec: cuántos segundos de video mantener en memoria.
        reconnect_delay_sec: espera antes de reintentar si se pierde la
                             conexión con la cámara (no debe matar el hilo).
        """
        self.source = source
        self.buffer_duration_sec = buffer_duration_sec
        self.reconnect_delay_sec = reconnect_delay_sec

        # Cada elemento: (timestamp_monotonic, frame_rgb_numpy)
        self._buffer = deque()
        self._lock = threading.Lock()

        self._connected = False
        self._last_frame_time = None
        self._frame_count_total = 0

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    # -- Ciclo de vida del hilo ------------------------------------------------

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=5.0)

    def _run(self):
        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                self._connected = False
                print(
                    f"⚠️  No se pudo abrir el stream de cámara ({self.source}). "
                    f"Reintentando en {self.reconnect_delay_sec}s..."
                )
                time.sleep(self.reconnect_delay_sec)
                continue

            self._connected = True
            print(f"✅ Conectado a la cámara: {self.source}")

            while not self._stop_event.is_set():
                ok, frame_bgr = cap.read()
                if not ok:
                    # Se cortó el stream (celular se durmió, Wi-Fi cayó, etc.)
                    self._connected = False
                    print("⚠️  Se perdió la conexión con la cámara. Reconectando...")
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                now = time.monotonic()

                with self._lock:
                    self._buffer.append((now, frame_rgb))
                    self._frame_count_total += 1
                    self._prune_locked(now)

                self._last_frame_time = now

            cap.release()
            if not self._stop_event.is_set():
                time.sleep(self.reconnect_delay_sec)

    # -- Acceso al buffer (thread-safe) ---------------------------------------

    def _prune_locked(self, now):
        """Descarta frames más viejos que buffer_duration_sec. Llamar con
        self._lock ya tomado."""
        cutoff = now - self.buffer_duration_sec
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    def get_recent_frames(self, seconds=None):
        """
        Devuelve una lista de frames (arrays numpy RGB), ordenados de más
        viejo a más nuevo, dentro de los últimos `seconds` (por defecto
        buffer_duration_sec completo). Es una copia: no bloquea al hilo
        de captura mientras el worker de inferencia la procesa.
        """
        window = self.buffer_duration_sec if seconds is None else seconds
        with self._lock:
            now = time.monotonic()
            cutoff = now - window
            return [frame for ts, frame in self._buffer if ts >= cutoff]

    @property
    def is_connected(self):
        return self._connected

    def get_status(self):
        with self._lock:
            buffered_frames = len(self._buffer)
            oldest_ts = self._buffer[0][0] if self._buffer else None
            newest_ts = self._buffer[-1][0] if self._buffer else None
        span = (newest_ts - oldest_ts) if (oldest_ts and newest_ts) else 0.0
        return {
            "connected": self._connected,
            "buffered_frames": buffered_frames,
            "buffer_span_sec": round(span, 2),
            "total_frames_captured": self._frame_count_total,
        }
