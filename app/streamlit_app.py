"""Interfaz web de Inti con Streamlit.

La interfaz no contiene lógica de IA: envía cada mensaje a la API Flask y muestra la respuesta, la traza de
decisión del agente y el estado del objetivo de la sesión.

Modos de conexión con la API (secreto o variable de entorno API_URL):
1. Sin API_URL o con una dirección local: la aplicación inicia la API Flask en un hilo del mismo contenedor
   y la consume por HTTP en 127.0.0.1. Es el modo de Streamlit Community Cloud.
2. Con una URL pública (por ejemplo, un túnel de Cloudflare hacia la API en Colab): consume esa API remota.
"""
import os
import sys
import threading
import time
import uuid

import pandas as pd
import requests
import streamlit as st

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUERTO_LOCAL = 5055


def leer_api_url():
    try:
        valor = st.secrets.get("API_URL", "")
    except Exception:
        valor = ""
    return (valor or os.environ.get("API_URL", "")).rstrip("/")


@st.cache_resource(show_spinner="Iniciando los modelos de Inti...")
def iniciar_api_local():
    """Inicia la API Flask una sola vez por contenedor, en un hilo, con un servidor WSGI multihilo."""
    sys.path.insert(0, RAIZ)
    from werkzeug.serving import make_server
    from api.app import crear_app
    servidor = make_server("127.0.0.1", PUERTO_LOCAL, crear_app(), threaded=True)
    threading.Thread(target=servidor.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{PUERTO_LOCAL}"
    for _ in range(50):
        try:
            if requests.get(f"{url}/health", timeout=2).ok:
                break
        except requests.RequestException:
            time.sleep(0.2)
    return url


API_REMOTA = leer_api_url()
API_URL = API_REMOTA if API_REMOTA and "127.0.0.1" not in API_REMOTA and "localhost" not in API_REMOTA else None

st.set_page_config(page_title="Inti, Consultorio Integra Salud", page_icon="🌿", layout="wide")
st.markdown("""
<style>
:root { --salvia: #5E7D6A; --terracota: #C0703F; }
.inti-titulo { font-size: 2rem; font-weight: 700; color: var(--salvia); margin-bottom: 0; }
.inti-sub { color: #555; margin-top: 0.2rem; }
.inti-aviso { background: #F3F6F2; border-left: 5px solid var(--salvia); padding: 0.7rem 1rem; border-radius: 8px; font-size: 0.92rem; }
.inti-alerta { background: #FBF1EA; border-left: 5px solid var(--terracota); padding: 0.7rem 1rem; border-radius: 8px; font-size: 0.92rem; }
</style>""", unsafe_allow_html=True)

if API_URL is None:
    try:
        API_URL = iniciar_api_local()
        MODO = "API Flask local en el mismo despliegue"
    except Exception as e:  # el error se comunica sin detener la interfaz
        API_URL, MODO = None, f"no disponible ({e.__class__.__name__})"
else:
    MODO = "API Flask remota"

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
    st.session_state.mensajes = []
    st.session_state.objetivo = None
    st.session_state.ultimo_error = None


def llamar_api(ruta, metodo="post", **kwargs):
    """Llamada a la API con manejo de errores: devuelve (datos, mensaje_de_error)."""
    if API_URL is None:
        return None, "El servicio de Inti no está disponible en este momento."
    try:
        r = requests.request(metodo, f"{API_URL}{ruta}", timeout=kwargs.pop("timeout", 30), **kwargs)
    except requests.Timeout:
        return None, "El servicio tardó demasiado en responder. Intente de nuevo."
    except requests.RequestException:
        return None, "No pude comunicarme con el servicio de Inti. Revise su conexión e intente de nuevo."
    try:
        datos = r.json()
    except ValueError:
        return None, f"El servicio respondió de forma inesperada (código {r.status_code})."
    if r.status_code >= 400:
        return None, datos.get("error", {}).get("mensaje", f"Error {r.status_code}.")
    return datos, None


def enviar(texto="", imagen=None, opcion=None, etiqueta=None):
    st.session_state.mensajes.append({"rol": "user", "texto": etiqueta or texto, "imagen": imagen.getvalue() if imagen else None})
    datos = {"session_id": st.session_state.session_id, "texto": texto or ""}
    if opcion:
        datos["opcion"] = opcion
    with st.spinner("Inti está analizando la imagen..." if imagen else "Inti está escribiendo..."):
        if imagen is not None:
            res, err = llamar_api("/agente/turno", data=datos,
                                  files={"imagen": (imagen.name, imagen.getvalue(), imagen.type or "image/jpeg")}, timeout=60)
        else:
            res, err = llamar_api("/agente/turno", json=datos, timeout=30)
    if err:
        st.session_state.ultimo_error = err
        st.session_state.mensajes.append({"rol": "assistant", "texto": err, "error": True})
        return
    st.session_state.ultimo_error = None
    st.session_state.session_id = res["session_id"]
    st.session_state.objetivo = res.get("objetivo")
    st.session_state.mensajes.append({"rol": "assistant", "texto": res["respuesta"], "botones": res.get("botones", []),
                                      "traza": res.get("traza", []), "accion": res.get("accion"),
                                      "componente": res.get("componente"), "latencia": res.get("latencia_ms")})


NOMBRE_COMPONENTE = {"nlp": "lenguaje natural", "vision": "visión", "seguridad": "capa de seguridad",
                     "validacion": "validación", "agente": "agente"}
NOMBRE_CLASE = {"estudio_laboratorio": "estudio de laboratorio", "identificacion": "identificación",
                "receta_previa": "receta previa", "otro": "otro documento"}
NOMBRE_DECISION = {"aceptar": "aceptada", "aclarar": "pide aclaración", "fuera_dominio": "fuera de dominio",
                   "fallback": "sin intención clara"}


def mostrar_traza(traza):
    filas = []
    for paso in traza:
        c = paso.get("componente")
        if c == "validacion":
            filas.append(("Validación de la entrada", paso["resultado"]))
        elif c == "seguridad":
            filas.append(("Capa reactiva de seguridad", paso["resultado"] + (f" ({paso['regla']})" if paso.get("regla") else "")))
        elif c == "nlp":
            ev = paso["evidencia"]
            intencion = paso["intencion"] or "ninguna"
            filas.append(("Clasificador de intenciones", f"decisión: {NOMBRE_DECISION.get(paso['decision'], paso['decision'])}; "
                          f"intención: {intencion}; confianza {paso['confianza']:.2f}"))
            filas.append(("Compuerta de dominio", f"motivo: {paso['motivo']}; raíces fuera del vocabulario: "
                          f"{', '.join(ev['desconocidos']) or 'ninguna'}"))
            if paso.get("entidades"):
                filas.append(("Entidades", ", ".join(f"{k}={v}" for k, v in paso["entidades"].items())))
        elif c == "vision":
            if "clase" in paso:
                filas.append(("Clasificador visual", f"{NOMBRE_CLASE.get(paso['clase'], paso['clase'])}, confianza {paso['confianza']:.2f}"))
                filas.append(("Calidad de la foto", f"brillo {paso['calidad']['brillo']}, nitidez {paso['calidad']['nitidez']}"
                              + (f", problemas: {', '.join(paso['calidad']['problemas'])}" if paso['calidad']['problemas'] else "")))
            else:
                filas.append(("Clasificador visual", f"imagen inválida: {paso.get('detalle')}"))
        elif c == "agente":
            filas.append(("Agente: acción elegida", f"{paso['accion']} ({paso['razon']})"))
    st.table(pd.DataFrame(filas, columns=["Componente", "Resultado"]))


# ------------------------------------------------------------------ encabezado y barra lateral
st.markdown('<p class="inti-titulo">🌿 Inti, asistente del Consultorio Integra Salud</p>', unsafe_allow_html=True)
st.markdown('<p class="inti-sub">Información del consultorio, citas de prueba y recepción de documentos antes de su consulta.</p>',
            unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Su consulta")
    obj = st.session_state.objetivo or {}
    st.markdown(f"{'✅' if obj.get('cita_registrada') else '⬜'} Cita registrada")
    st.markdown(f"{'✅' if obj.get('identificacion_recibida') else '⬜'} Identificación recibida")
    if obj.get("documentos"):
        st.caption("Documentos recibidos: " + ", ".join(NOMBRE_CLASE.get(d, d.replace("_", " ")) for d in obj["documentos"]))
    st.divider()
    mostrar = st.toggle("Mostrar cómo decide Inti", value=True,
                        help="Muestra qué componente respondió cada mensaje y con qué confianza.")
    if st.button("Nueva conversación", width="stretch"):
        llamar_api("/sesion/reiniciar", json={"session_id": st.session_state.session_id}, timeout=10)
        for k in ("session_id", "mensajes", "objetivo", "ultimo_error"):
            st.session_state.pop(k, None)
        st.rerun()
    st.divider()
    st.subheader("Pruebe con")
    ejemplos = ["¿Cuál es su horario?", "¿Cuánto cuesta la homeopatía?", "Quiero una cita de medicina general el jueves a las 11",
                "Quiero enviar mi identificación", "¿Cuánto cuesta la gasolina?", "Tengo fiebre, ¿qué me tomo?"]
    for e in ejemplos:
        if st.button(e, key=f"ej_{e}", width="stretch"):
            enviar(e)
            st.rerun()
    st.divider()
    salud, err_salud = llamar_api("/health", metodo="get", timeout=5)
    st.caption(f"Estado del servicio: {'🟢 en línea' if salud else '🔴 sin conexión'}  \nModo: {MODO}")
    if salud:
        st.caption(f"Modelos: texto {salud['modelos'].get('texto')}, visión {salud['modelos'].get('vision')}")

tab_chat, tab_como, tab_monitor, tab_etica = st.tabs(["Conversación", "Cómo funciona", "Monitoreo", "Uso responsable"])

with tab_chat:
    st.markdown('<div class="inti-aviso">Versión académica de prueba. Inti es un asistente automatizado: no diagnostica, '
                'no interpreta síntomas ni resultados y no recomienda tratamientos. Use solo datos y documentos ficticios. '
                'Las imágenes se analizan en memoria y no se guardan. Ante una urgencia llame al 911.</div>', unsafe_allow_html=True)
    if not st.session_state.mensajes:
        with st.chat_message("assistant", avatar="🌿"):
            st.write("Hola, soy Inti. Puedo darle información del consultorio, orientarle sobre la consulta de homeopatía, "
                     "registrar una cita de prueba, consultar una cita o recibir la foto de un documento (identificación, receta "
                     "previa o estudios). Para enviar una foto use el clip 📎 junto al cuadro de texto.")
    for i, m in enumerate(st.session_state.mensajes):
        with st.chat_message(m["rol"], avatar="🌿" if m["rol"] == "assistant" else None):
            if m.get("imagen"):
                st.image(m["imagen"], width=220)
            if m.get("texto"):
                (st.error if m.get("error") else st.write)(m["texto"])
            if m["rol"] == "assistant" and m.get("botones") and i == len(st.session_state.mensajes) - 1:
                cols = st.columns(len(m["botones"]))
                for col, b in zip(cols, m["botones"]):
                    if col.button(b["etiqueta"], key=f"op_{i}_{b['intencion']}"):
                        enviar(opcion=b["intencion"], etiqueta=b["etiqueta"])
                        st.rerun()
            if m["rol"] == "assistant" and mostrar and m.get("traza"):
                with st.expander(f"Cómo decidió Inti: {NOMBRE_COMPONENTE.get(m.get('componente'), m.get('componente'))}, {m.get('latencia')} ms"):
                    mostrar_traza(m["traza"])
    if st.session_state.ultimo_error:
        if st.button("Reintentar conexión"):
            st.session_state.ultimo_error = None
            st.rerun()
    entrada = st.chat_input("Escriba su mensaje o adjunte una foto", accept_file=True, file_type=["jpg", "jpeg", "png"],
                            max_chars=500)
    if entrada:
        archivos = entrada.files or []
        if archivos and archivos[0].size > 5 * 1024 * 1024:
            st.session_state.mensajes.append({"rol": "assistant", "texto": "La imagen supera 5 MB. Envíe una foto más ligera.", "error": True})
        else:
            enviar(texto=entrada.text or "", imagen=archivos[0] if archivos else None)
        st.rerun()

with tab_como:
    st.subheader("Arquitectura")
    ruta_diag = os.path.join(RAIZ, "docs", "arquitectura_final.png")
    if os.path.exists(ruta_diag):
        st.image(ruta_diag, width="stretch")
    st.markdown("""
**Flujo de cada mensaje**

1. La interfaz (Streamlit) envía el texto, la foto o la opción elegida a la API REST (Flask), endpoint `/agente/turno`.
2. El **agente híbrido** valida la entrada y aplica primero su **capa reactiva**: reglas de emergencia, encuadre clínico y contención. Si alguna se activa, responde de inmediato y no procesa la imagen.
3. Si hay una foto, usa el **clasificador visual** (EfficientNet-B0 en ONNX) con control de calidad y umbral de abstención.
4. Si hay texto, usa el **clasificador de intenciones** (TF-IDF y SVM lineal) con la **compuerta de dominio**, que acepta, pide aclarar, rechaza lo que no corresponde al consultorio o cae en fallback.
5. La **capa deliberativa** consulta la memoria de la sesión (cita en curso, documentos recibidos, aclaraciones) y el objetivo (cita registrada e identificación recibida), elige la herramienta (base de conocimiento, agenda, derivación) y propone el siguiente paso.
6. La API devuelve la respuesta, la traza de decisión y el estado del objetivo, y registra métricas sin guardar el texto del paciente.
""")

with tab_monitor:
    st.subheader("Monitoreo del servicio")
    met, err = llamar_api("/metricas", metodo="get", timeout=5)
    if err:
        st.warning(err)
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Turnos atendidos", met["turnos"])
        c2.metric("Tasa de error", f"{met['tasa_error']:.1%}")
        c3.metric("Latencia p50 / p95", f"{met['latencia_ms']['p50'] or 0:.0f} / {met['latencia_ms']['p95'] or 0:.0f} ms")
        c4.metric("Confianza media de visión", f"{met['confianza_media_vision']:.2f}" if met["confianza_media_vision"] else "sin datos")
        if met["acciones"]:
            st.caption("Acciones del agente desde el último reinicio")
            st.bar_chart(pd.Series(met["acciones"]).sort_values(ascending=False))
        st.caption(f"Sesiones activas: {met['sesiones_activas']}. Errores HTTP 4xx: {met['http_4xx']}. 5xx: {met['http_5xx']}. "
                   f"Tiempo activo: {met['tiempo_activo_s']} s")

with tab_etica:
    st.subheader("Uso responsable")
    st.markdown('<div class="inti-alerta">Inti no sustituye la atención médica. Ante síntomas intensos o una urgencia, llame al 911 '
                'o acuda al servicio de urgencias. Si está en riesgo de hacerse daño, llame a la Línea de la Vida al 800 911 2000.</div>',
                unsafe_allow_html=True)
    st.markdown("""
1. **Datos ficticios.** El consultorio, los costos, las citas y los documentos de esta versión son de prueba.
2. **Minimización.** Las fotos se clasifican en memoria y se descartan; la sesión solo guarda el tipo de documento. El registro de monitoreo no guarda el texto de los mensajes.
3. **Límites clínicos.** Inti no lee el contenido de recetas ni estudios, no diagnostica y no recomienda tratamientos. Describe la homeopatía sin atribuirle eficacia terapéutica.
4. **Transparencia.** Inti se presenta como asistente automatizado y muestra con qué confianza decidió cada respuesta.
5. **Supervisión humana.** Siempre puede pedir hablar con una persona del consultorio; Inti la ofrece cuando no entiende dos veces seguidas o detecta frustración.
""")
