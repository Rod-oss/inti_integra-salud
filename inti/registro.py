"""Monitoreo básico: registro estructurado por turno (JSON Lines) y métricas agregadas en memoria.

Por minimización de datos no se registra el texto del paciente ni la imagen: solo la longitud del mensaje,
la decisión, el componente que respondió, la confianza, la latencia y los errores.
"""
import hashlib
import json
import logging
import os
import threading
import time
from collections import Counter, deque

logger = logging.getLogger("inti")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


def seudonimo(session_id):
    return hashlib.sha256(f"inti:{session_id}".encode()).hexdigest()[:10]


class Monitor:
    def __init__(self, ruta_archivo=None, ventana=500):
        self.ruta = ruta_archivo
        self.inicio = time.time()
        self.lock = threading.Lock()
        self.contadores = Counter()
        self.latencias = deque(maxlen=ventana)
        self.confianzas_vision = deque(maxlen=ventana)
        self.ultimos_errores = deque(maxlen=20)
        if self.ruta:
            os.makedirs(os.path.dirname(self.ruta), exist_ok=True)

    def registrar_turno(self, session_id, resultado, latencia_ms):
        evento = {
            "ts": round(time.time(), 3), "sesion": seudonimo(session_id), "modalidad": resultado.get("modalidad"),
            "longitud_texto": resultado.get("longitud_texto", 0), "intencion": resultado.get("intencion"),
            "accion": resultado.get("accion"), "componente": resultado.get("componente"),
            "confianza": resultado.get("confianza"), "clase_imagen": resultado.get("clase_imagen"),
            "latencia_ms": round(latencia_ms, 1), "error": resultado.get("error"),
        }
        with self.lock:
            self.contadores["turnos"] += 1
            self.contadores[f"accion:{evento['accion']}"] += 1
            self.contadores[f"modalidad:{evento['modalidad']}"] += 1
            if evento["error"]:
                self.contadores["errores"] += 1
                self.ultimos_errores.append({"ts": evento["ts"], "error": evento["error"]})
            self.latencias.append(latencia_ms)
            if resultado.get("clase_imagen") and resultado.get("confianza") is not None:
                self.confianzas_vision.append(resultado["confianza"])
            if self.ruta:
                with open(self.ruta, "a", encoding="utf-8") as f:
                    f.write(json.dumps(evento, ensure_ascii=False) + "\n")
        logger.info(json.dumps({"evento": "turno", **evento}, ensure_ascii=False))

    def registrar_http(self, ruta, codigo):
        with self.lock:
            self.contadores[f"http:{ruta}:{codigo}"] += 1
            if codigo >= 500:
                self.contadores["http_5xx"] += 1
            elif codigo >= 400:
                self.contadores["http_4xx"] += 1

    def resumen(self):
        with self.lock:
            lat = sorted(self.latencias)
            pct = lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 1) if lat else None
            turnos = self.contadores["turnos"]
            return {
                "tiempo_activo_s": round(time.time() - self.inicio),
                "turnos": turnos,
                "errores": self.contadores["errores"],
                "tasa_error": round(self.contadores["errores"] / turnos, 4) if turnos else 0.0,
                "latencia_ms": {"p50": pct(0.5), "p95": pct(0.95), "max": round(lat[-1], 1) if lat else None},
                "confianza_media_vision": (round(sum(self.confianzas_vision) / len(self.confianzas_vision), 3)
                                           if self.confianzas_vision else None),
                "acciones": {k.split(":", 1)[1]: v for k, v in self.contadores.items() if k.startswith("accion:")},
                "modalidades": {k.split(":", 1)[1]: v for k, v in self.contadores.items() if k.startswith("modalidad:")},
                "http_4xx": self.contadores["http_4xx"], "http_5xx": self.contadores["http_5xx"],
                "ultimos_errores": list(self.ultimos_errores),
            }
