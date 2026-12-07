"""API REST de Inti con Flask.

Endpoints
  GET  /health                 estado del servicio y de los modelos
  POST /agente/turno           turno completo del agente (texto, imagen u opción elegida)
  POST /clasificar-texto       solo el componente de NLP con su compuerta de dominio
  POST /clasificar-imagen      solo el componente de visión con su control de calidad
  POST /sesion/reiniciar       borra la memoria de una sesión
  GET  /metricas               métricas de monitoreo agregadas

Todas las respuestas son JSON. Los errores siguen el formato {"error": {"codigo": ..., "mensaje": ...}}.
"""
import os
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict, defaultdict, deque

import joblib
from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

from inti import conocimiento as kb  # noqa: E402
from inti.agente import AgenteInti, crear_sesion  # noqa: E402
from inti.nlp import ClasificadorIntenciones  # noqa: E402
from inti.registro import Monitor  # noqa: E402
from inti.vision import ClasificadorDocumentos, ImagenInvalida, abrir_imagen, evaluar_calidad  # noqa: E402

VERSION = "1.0.0"
RUTA_TEXTO = os.environ.get("INTI_MODELO_TEXTO", os.path.join(RAIZ, "modelos", "clasificador_texto.joblib"))
RUTA_VISION = os.environ.get("INTI_MODELO_VISION", os.path.join(RAIZ, "modelos", "clasificador_vision.onnx"))
RUTA_CONFIG_VISION = os.path.join(RAIZ, "modelos", "clasificador_vision.json")
TTL_SESION = 30 * 60
MAX_SESIONES = 1000
LIMITE_POR_MINUTO = 60


class AlmacenSesiones:
    """Memoria de sesiones en el servidor, aislada por identificador y con caducidad de 30 minutos."""

    def __init__(self):
        self.datos, self.lock = OrderedDict(), threading.Lock()

    def obtener(self, session_id):
        with self.lock:
            self._purgar()
            if session_id and session_id in self.datos:
                self.datos.move_to_end(session_id)
                return session_id, self.datos[session_id]
            sesion = crear_sesion()
            sid = session_id if session_id and len(session_id) <= 64 else sesion["id"]
            self.datos[sid] = sesion
            while len(self.datos) > MAX_SESIONES:
                self.datos.popitem(last=False)
            return sid, sesion

    def borrar(self, session_id):
        with self.lock:
            return self.datos.pop(session_id, None) is not None

    def _purgar(self):
        ahora = time.time()
        for sid in [s for s, v in self.datos.items() if ahora - v["actualizada"] > TTL_SESION]:
            del self.datos[sid]

    def __len__(self):
        return len(self.datos)


class LimitadorTasa:
    def __init__(self, limite=LIMITE_POR_MINUTO):
        self.limite, self.eventos, self.lock = limite, defaultdict(deque), threading.Lock()

    def permitir(self, clave):
        ahora = time.time()
        with self.lock:
            q = self.eventos[clave]
            while q and ahora - q[0] > 60:
                q.popleft()
            if len(q) >= self.limite:
                return False
            q.append(ahora)
            return True


def cargar_componentes():
    import json
    paquete = joblib.load(RUTA_TEXTO)
    nlp = ClasificadorIntenciones(paquete["pipeline"], paquete["config"], paquete.get("detector"))
    cfg_v = json.load(open(RUTA_CONFIG_VISION)) if os.path.exists(RUTA_CONFIG_VISION) else {}
    vision = ClasificadorDocumentos(RUTA_VISION, umbral=cfg_v.get("umbral", 0.60), temperatura=cfg_v.get("temperatura", 1.0),
                                    vistas=tuple(cfg_v.get("vistas", ("estirar", "recorte"))))
    return AgenteInti(nlp, vision), {"texto": paquete.get("version"), "vision": cfg_v.get("version", "vision")}


def error(codigo_http, codigo, mensaje):
    r = jsonify({"error": {"codigo": codigo, "mensaje": mensaje, "solicitud": getattr(g, "solicitud", None)}})
    r.status_code = codigo_http
    return r


def crear_app(agente=None, versiones=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024
    app.json.ensure_ascii = False
    if agente is None:
        agente, versiones = cargar_componentes()
    app.agente, app.versiones = agente, versiones or {}
    app.sesiones, app.limitador = AlmacenSesiones(), LimitadorTasa()
    app.monitor = Monitor(os.environ.get("INTI_REGISTRO", os.path.join(RAIZ, "registros", "turnos.jsonl")))

    @app.before_request
    def antes():
        g.inicio, g.solicitud = time.perf_counter(), uuid.uuid4().hex[:8]

    @app.after_request
    def despues(resp):
        app.monitor.registrar_http(request.path, resp.status_code)
        resp.headers["X-Solicitud"] = g.get("solicitud", "")
        return resp

    @app.errorhandler(RequestEntityTooLarge)
    def demasiado_grande(_):
        return error(413, "archivo_grande", "El archivo supera el límite de 5 MB.")

    @app.errorhandler(HTTPException)
    def http(e):
        return error(e.code, "http", e.description)

    @app.errorhandler(Exception)
    def inesperado(e):
        app.monitor.contadores["excepciones"] += 1
        app.logger.error("Error %s: %s", g.get("solicitud"), traceback.format_exc())
        return error(500, "error_interno", "Ocurrió un error interno. Intente de nuevo.")

    def leer_entrada():
        if request.content_type and request.content_type.startswith("multipart/form-data"):
            datos = request.form
            archivo = request.files.get("imagen")
            imagen = archivo.read() if archivo and archivo.filename else None
            return datos.get("session_id"), datos.get("texto", ""), datos.get("opcion") or None, imagen
        datos = request.get_json(silent=True)
        if datos is None:
            raise ValueError("Envíe JSON o multipart/form-data.")
        return datos.get("session_id"), datos.get("texto", ""), datos.get("opcion") or None, None

    @app.get("/")
    def inicio():
        return jsonify({"servicio": "API de Inti, Consultorio Integra Salud", "version": VERSION,
                        "endpoints": ["/health", "/agente/turno", "/clasificar-texto", "/clasificar-imagen",
                                      "/sesion/reiniciar", "/metricas"]})

    @app.get("/health")
    def salud():
        return jsonify({"estado": "ok", "version": VERSION, "modelos": app.versiones, "sesiones_activas": len(app.sesiones),
                        "tiempo_activo_s": app.monitor.resumen()["tiempo_activo_s"]})

    @app.post("/agente/turno")
    def turno():
        try:
            session_id, texto, opcion, imagen = leer_entrada()
        except ValueError as e:
            return error(400, "entrada_invalida", str(e))
        if not isinstance(texto, str):
            return error(400, "entrada_invalida", "El campo texto debe ser una cadena.")
        if opcion is not None and opcion not in kb.DESCRIPCION_INTENCION:
            return error(400, "opcion_invalida", "La opción elegida no existe.")
        sid, sesion = app.sesiones.obtener(session_id)
        if not app.limitador.permitir(sid):
            return error(429, "demasiadas_solicitudes", "Demasiados mensajes en poco tiempo. Espere un minuto.")
        t0 = time.perf_counter()
        try:
            resultado = app.agente.turno(sesion, texto=texto, imagen_bytes=imagen, opcion=opcion)
        except Exception:
            # El agente falló: se responde con un mensaje seguro en lugar de una respuesta equivocada
            app.logger.error("Fallo del agente %s: %s", g.solicitud, traceback.format_exc())
            resultado = {"respuesta": kb.RESPUESTAS["error_interno"].format(contacto=kb.DATOS_CONTACTO), "botones": [],
                         "intencion": "error", "accion": "error_interno", "componente": "api", "confianza": None,
                         "modalidad": "texto", "error": "excepcion_agente", "traza": [], "objetivo": None,
                         "longitud_texto": len(texto)}
        latencia = (time.perf_counter() - t0) * 1000
        app.monitor.registrar_turno(sid, resultado, latencia)
        resultado.pop("longitud_texto", None)
        resultado["session_id"], resultado["latencia_ms"] = sid, round(latencia, 1)
        return jsonify(resultado)

    @app.post("/clasificar-texto")
    def clasificar_texto():
        datos = request.get_json(silent=True) or {}
        texto = datos.get("texto")
        if not isinstance(texto, str) or not texto.strip():
            return error(400, "texto_vacio", "Envíe el campo texto con contenido.")
        if len(texto) > 500:
            return error(400, "texto_largo", "El texto supera 500 caracteres.")
        d = app.agente.nlp.decidir(texto)
        return jsonify({"texto": texto, **d})

    @app.post("/clasificar-imagen")
    def clasificar_imagen():
        archivo = request.files.get("imagen")
        if archivo is None or not archivo.filename:
            return error(400, "sin_imagen", "Envíe la imagen en el campo 'imagen' (multipart/form-data).")
        try:
            img = abrir_imagen(archivo.read())
        except ImagenInvalida as e:
            return error(415, "imagen_invalida", f"No se pudo procesar la imagen: {e}.")
        return jsonify({"archivo": os.path.basename(archivo.filename), **app.agente.vision.clasificar(img),
                        "calidad": evaluar_calidad(img), "umbral": app.agente.vision.umbral})

    @app.post("/sesion/reiniciar")
    def reiniciar():
        datos = request.get_json(silent=True) or {}
        return jsonify({"borrada": app.sesiones.borrar(datos.get("session_id", ""))})

    @app.get("/metricas")
    def metricas():
        return jsonify({**app.monitor.resumen(), "sesiones_activas": len(app.sesiones), "version": VERSION})

    return app


app = None
if __name__ == "__main__":
    app = crear_app()
    app.run(host=os.environ.get("INTI_HOST", "0.0.0.0"), port=int(os.environ.get("INTI_PUERTO", 5000)), threaded=True)
