// app.js
// Etapa 8.5 - Consulta /status cada segundo y actualiza el badge visual
// y el panel de detalle. Usa polling simple (fetch) en vez de WebSocket:
// a esta frecuencia (1/s) el overhead es despreciable y es más simple de
// depurar; si más adelante se necesita menor latencia, este bloque es el
// que habría que reemplazar por un WebSocket hacia /ws.

const POLL_INTERVAL_MS = 1000;

const badgeEl = document.getElementById("badge");
const badgeLabelEl = document.getElementById("badge-label");
const cameraStatusEl = document.getElementById("camera-status");
const confidenceEl = document.getElementById("confidence");
const votesEl = document.getElementById("votes");
const inferenceTimeEl = document.getElementById("inference-time");

const LABELS = {
  violence: "Violencia detectada",
  non_violence: "Sin incidentes",
  uncertain: "Incierto",
};

function applyState(data) {
  const displayLabel = data.display_label; // "violence" | "non_violence" | "uncertain" | null

  badgeEl.className = "badge" + (displayLabel ? ` state-${displayLabel}` : "");

  if (data.status === "no_camera") {
    badgeLabelEl.textContent = "Sin señal de cámara";
  } else if (data.status === "warming_up") {
    badgeLabelEl.textContent = "Iniciando buffer…";
  } else if (data.status === "error") {
    badgeLabelEl.textContent = "Error de inferencia";
  } else if (displayLabel) {
    badgeLabelEl.textContent = LABELS[displayLabel] || displayLabel;
  } else {
    badgeLabelEl.textContent = "Sin datos";
  }

  cameraStatusEl.textContent = data.camera && data.camera.connected
    ? `conectada (${data.camera.buffer_span_sec}s en buffer)`
    : "desconectada";

  confidenceEl.textContent = data.confidence != null
    ? `${(data.confidence * 100).toFixed(1)}%`
    : "—";

  votesEl.textContent = Array.isArray(data.votes_window) && data.votes_window.length
    ? data.votes_window.map((v) => (v === 1 ? "V" : "N")).join(" ")
    : "—";

  inferenceTimeEl.textContent = data.inference_time_sec != null
    ? `${data.inference_time_sec.toFixed(3)}s`
    : "—";
}

async function pollStatus() {
  try {
    const res = await fetch("/status", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    applyState(data);
  } catch (err) {
    badgeLabelEl.textContent = "Sin conexión con el servidor";
    badgeEl.className = "badge";
    console.error("Error consultando /status:", err);
  }
}

pollStatus();
setInterval(pollStatus, POLL_INTERVAL_MS);
