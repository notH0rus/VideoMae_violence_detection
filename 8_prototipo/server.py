"""
server.py
=========
Etapa 8.4 - Backend FastAPI.

Expone:
  GET /            -> sirve static/index.html
  GET /static/*     -> app.js y otros estáticos
  GET /video_feed   -> reenvía el stream MJPEG de la cámara al navegador,
                       en passthrough (no se reprocesa cada frame: los bytes
                       que llegan de la app IP Webcam se reenvían tal cual,
                       para no sumarle latencia ni carga de CPU extra al
                       video que ve el usuario).
  GET /status       -> último resultado de inference_worker.py, en JSON.

Al arrancar (startup):
  - Carga el modelo una sola vez (ViolenceDetector).
  - Arranca el hilo de captura (CameraStream).
  - Arranca el hilo de inferencia (InferenceWorker), que lee del buffer
    de CameraStream y escribe su resultado en estado compartido.
Los tres (captura, inferencia, servidor web) corren en paralelo.

Uso:
    uvicorn server:app --host 0.0.0.0 --port 8000
    (o simplemente: python server.py)
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

# inference.py (Etapa 7), predict.py y video_dataset.py viven en la raíz
# del proyecto — un nivel arriba de esta carpeta (8_prototipo/). Python
# solo busca módulos en la carpeta del script que corre, así que hay que
# agregar esa raíz al sys.path ANTES de importar inference.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from camera_stream import CameraStream
from inference import ViolenceDetector
from inference_worker import InferenceWorker

# Estado global de los componentes en vivo (se llenan en el lifespan/startup).
_app_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Cargando modelo (esto puede tardar unos segundos)...")
    detector = ViolenceDetector(
        checkpoint_path=config.CHECKPOINT_PATH,
        model_name=config.MODEL_NAME,
        num_frames=config.NUM_FRAMES,
        device=config.DEVICE,
    )
    print(f"✅ Modelo cargado en device={detector.device}")

    camera = CameraStream(
        source=config.CAMERA_URL,
        buffer_duration_sec=config.BUFFER_DURATION_SEC,
    ).start()

    worker = InferenceWorker(
        camera_stream=camera,
        detector=detector,
        num_frames=config.NUM_FRAMES,
        inference_interval_sec=config.INFERENCE_INTERVAL_SEC,
        smoothing_window=config.SMOOTHING_WINDOW,
        confidence_threshold=config.CONFIDENCE_THRESHOLD,
    ).start()

    _app_state["detector"] = detector
    _app_state["camera"] = camera
    _app_state["worker"] = worker

    yield

    print("🛑 Deteniendo hilos...")
    worker.stop()
    camera.stop()


app = FastAPI(
    title="Detección de violencia en tiempo real - Etapa 8", lifespan=lifespan
)
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(config.STATIC_DIR / "index.html"))


@app.get("/status")
async def status():
    worker: InferenceWorker = _app_state["worker"]
    camera: CameraStream = _app_state["camera"]

    payload = worker.get_state()
    payload["camera"] = camera.get_status()
    return JSONResponse(payload)


@app.get("/video_feed")
async def video_feed():
    """
    Passthrough del stream MJPEG de la cámara. Se abre una conexión HTTP
    aparte hacia la IP Webcam (independiente del hilo de captura de
    camera_stream.py, que decodifica frames para el buffer/inferencia) y
    se reenvían los bytes tal cual llegan, sin decodificar ni recodificar,
    para no agregarle latencia al video que ve el usuario en el navegador.
    """

    client = httpx.AsyncClient(timeout=None)
    req = client.build_request("GET", config.CAMERA_URL)
    upstream = await client.send(req, stream=True)

    # Se toma el boundary real que reporta la app IP Webcam en su propio
    # header (varía según versión/configuración de la app), en vez de
    # asumir uno fijo — así el navegador puede separar los frames del
    # multipart correctamente.
    media_type = upstream.headers.get(
        "content-type", "multipart/x-mixed-replace; boundary=--BoundaryString"
    )

    async def proxy_stream():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(proxy_stream(), media_type=media_type)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host=config.HOST, port=config.PORT, reload=False)
