"""Preprocesamiento de texto y extracción de entidades (Avances 1 y 2, sin cambios de lógica).

La lista de stopwords de NLTK se incluye en el repositorio (stopwords_es_nltk.txt) para que la
aplicación no dependa de descargas en tiempo de ejecución.
"""
import os
import re
import unicodedata

from nltk.metrics.distance import edit_distance
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer

tokenizer = RegexpTokenizer(r"\w+")
stemmer = SnowballStemmer("spanish")


def quitar_acentos(texto):
    texto = unicodedata.normalize("NFD", texto)
    return texto.encode("ascii", "ignore").decode("utf-8")


def normalizar_texto(texto):
    """Minúsculas, sin acentos, sin signos de puntuación y con espacios simples."""
    texto = quitar_acentos(texto.lower())
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


with open(os.path.join(os.path.dirname(__file__), "stopwords_es_nltk.txt"), encoding="utf-8") as f:
    _STOP_NLTK = [l.strip() for l in f if l.strip()]

# Avance 1: stopwords del clasificador por raíces y de la entidad tema
CONSERVAR = {"cuando", "donde", "todo"}
AGREGAR = {"quiero", "quisiera", "gustaria", "necesito", "favor", "podria", "puedo", "puede",
           "pueden", "saber", "usted", "ustedes", "inti", "consultorio", "debo"}
STOPWORDS = ({normalizar_texto(p) for p in _STOP_NLTK} - CONSERVAR) | AGREGAR

# Avance 2: stopwords del clasificador de intenciones
STOP_ESTANDAR = {normalizar_texto(p) for p in _STOP_NLTK}
CONSERVAR_ML = {"cuando", "donde", "todo", "no", "mi", "mis"}
AGREGAR_ML = {"quiero", "quisiera", "gustaria", "necesito", "favor", "porfa", "podria", "usted", "ustedes", "inti"}
STOP_PERSONALIZADA = (STOP_ESTANDAR - CONSERVAR_ML) | AGREGAR_ML


def preprocesar(texto):
    """Avance 1: tokens, palabras de contenido y raíces."""
    tokens = tokenizer.tokenize(normalizar_texto(texto))
    contenido = [t for t in tokens if t not in STOPWORDS]
    return {"tokens": tokens, "contenido": contenido, "raices": [stemmer.stem(t) for t in contenido]}


def preprocesar_ml(texto, stop="personalizada", reduccion="stem"):
    """Avance 2: términos del mensaje según la configuración (la seleccionada es personalizada + stem)."""
    lista = {"ninguna": set(), "estandar": STOP_ESTANDAR, "personalizada": STOP_PERSONALIZADA}[stop]
    tokens = [t for t in tokenizer.tokenize(normalizar_texto(texto)) if t not in lista]
    if reduccion == "stem":
        tokens = [stemmer.stem(t) for t in tokens]
    return tokens


class Analizador:
    """Analizador serializable para los vectorizadores de scikit-learn (sustituye a la lambda del cuaderno)."""

    def __init__(self, stop="personalizada", reduccion="stem"):
        self.stop, self.reduccion = stop, reduccion

    def __call__(self, texto):
        return preprocesar_ml(texto, self.stop, self.reduccion)


# Catálogo del Avance 1: vocabulario de raíces por intención y palabras clave por tema
INTENCIONES_REGLAS = {
    "saludo": ["hola", "buenos dias", "buenas tardes", "buenas noches", "que tal", "hola inti",
               "me podria apoyar", "necesito ayuda"],
    "consultar_informacion": [
        "cual es el horario", "horario de atencion", "a que hora abren", "a que hora cierran",
        "trabajan los sabados", "abren el domingo", "cuando atienden", "donde estan ubicados",
        "cual es la direccion", "como llego al consultorio", "cual es su telefono", "como los contacto",
        "tienen correo", "que servicios ofrecen", "que especialidades tienen", "cuanto cuesta la consulta",
        "cual es el precio", "costo de la consulta", "aceptan tarjeta", "formas de pago",
        "puedo pagar con transferencia", "que documentos debo llevar", "requisitos para la consulta"],
    "orientacion_homeopatia": ["que es la homeopatia", "en que consiste la consulta de homeopatia",
                               "como es la primera consulta homeopatica", "como funciona la homeopatia",
                               "diferencia entre homeopatia y alopatia", "el doctor es homeopata"],
    "agendar_cita": ["quiero agendar una cita", "agendar cita", "agendame una cita",
                     "me gustaria reservar una consulta", "como pido una cita", "quiero sacar una cita",
                     "apartar una cita", "programar una cita"],
    "consultar_cita": ["quiero ver mi cita", "consultar mi cita", "cuando es mi cita", "revisa mi cita",
                       "ya tengo cita", "datos de mi cita", "a que hora es mi cita", "estado de mi cita"],
    "derivar_humano": ["quiero hablar con una persona", "necesito atencion humana", "pasame con recepcion",
                       "comunicame con alguien", "prefiero hablar con alguien", "no quiero hablar con un bot",
                       "hablar con un asesor", "quiero cancelar mi cita", "necesito reagendar mi cita",
                       "cambiar mi cita"],
    "despedida": ["gracias", "muchas gracias", "hasta luego", "adios", "nos vemos", "eso es todo", "bye"],
}
PRIORIDAD_REGLAS = ["derivar_humano", "consultar_cita", "agendar_cita", "orientacion_homeopatia",
                    "consultar_informacion", "despedida", "saludo"]

TEMAS = {
    "metodos_pago": ["tarjeta", "efectivo", "transferencia", "pago", "pagar", "credito", "debito", "aceptan"],
    "costos":       ["cuesta", "costo", "precio", "cuanto", "tarifa", "cobran"],
    "documentos":   ["documentos", "llevar", "requisitos", "identificacion", "estudios", "papeles"],
    "horarios":     ["horario", "hora", "abren", "cierran", "abierto", "sabado", "domingo", "atienden", "trabajan"],
    "ubicacion":    ["direccion", "ubicados", "ubicacion", "donde", "llego", "llegar", "encuentran", "mapa"],
    "contacto":     ["telefono", "correo", "contacto", "contactar", "llamar", "numero", "whatsapp", "email"],
    "servicios":    ["servicios", "ofrecen", "especialidades", "especialidad"],
}
RAICES_TEMA = {tema: {stemmer.stem(normalizar_texto(p)) for p in palabras} for tema, palabras in TEMAS.items()}
VOCABULARIO_REGLAS = {nombre: {r for frase in frases for r in preprocesar(frase)["raices"]}
                      for nombre, frases in INTENCIONES_REGLAS.items()}
VOCABULARIO_REGLAS["consultar_informacion"] |= set().union(*RAICES_TEMA.values())


def clasificar_por_raices(raices, umbral=1):
    """Capa 4 del Avance 1, conservada para comparar contra el modelo."""
    conjunto = set(raices)
    puntajes = {i: len(conjunto & VOCABULARIO_REGLAS[i]) for i in PRIORIDAD_REGLAS}
    mejor = max(PRIORIDAD_REGLAS, key=lambda i: puntajes[i])
    return ("fallback", puntajes) if puntajes[mejor] < umbral else (mejor, puntajes)


# Extracción de entidades (Avance 1)
DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
PATRON_HORA = re.compile(
    r"\b(?:a las|a la|las)\s+(\d{1,2})(?::(\d{2}))?\b"
    r"|\b(\d{1,2}):(\d{2})\b"
    r"|\b(\d{1,2})\s*(am|pm|a m|p m|hrs|horas|h)\b"
)
PATRON_ID = re.compile(r"\bis\s?(\d{3})\b")


def texto_para_entidades(texto):
    texto = quitar_acentos(texto.lower())
    texto = re.sub(r"[^a-z0-9:\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def extraer_hora(texto):
    m = PATRON_HORA.search(texto)
    if not m:
        return None
    hora = int(m.group(1) or m.group(3) or m.group(5))
    minutos = int(m.group(2) or m.group(4) or 0)
    sufijo = (m.group(6) or "").replace(" ", "")
    if (sufijo == "pm" or "de la tarde" in texto) and hora < 12:
        hora += 12
    elif sufijo != "am" and 1 <= hora <= 7:
        hora += 12
    if hora > 23 or minutos > 59:
        return None
    return (hora, minutos)


def extraer_servicio(texto):
    seguimiento = re.search(r"\b(seguimiento|subsecuente|control|segunda vez|segunda consulta)\b", texto)
    if re.search(r"\bcertificado", texto):
        return "certificado_medico", False
    if re.search(r"\bhomeopat", texto):
        modalidad = "homeopatia"
    elif re.search(r"\b(medicina general|medico general|consulta general|medicina)\b", texto):
        modalidad = "medicina_general"
    else:
        return None, False
    if seguimiento:
        return f"{modalidad}_subsecuente", False
    explicito = re.search(r"\bprimera\b", texto) is not None
    return f"{modalidad}_primera", not explicito


def extraer_tema(raices):
    puntajes = {tema: len(set(raices) & r) for tema, r in RAICES_TEMA.items()}
    mejor = max(puntajes, key=puntajes.get)
    return mejor if puntajes[mejor] > 0 else None


def tema_difuso(raices):
    """Avance 2: tolera un error ortográfico en la entidad tema con distancia de edición."""
    mejor, dist_min = None, 99
    for r in raices:
        for tema, raices_tema in RAICES_TEMA.items():
            for rt in raices_tema:
                limite = 2 if len(rt) >= 8 else (1 if len(rt) >= 5 else 0)
                d = edit_distance(r, rt)
                if 0 < d <= limite and d < dist_min:
                    mejor, dist_min = tema, d
    return mejor


def extraer_entidades(texto, raices):
    t = texto_para_entidades(texto)
    servicio, tipo_asumido = extraer_servicio(t)
    dia = next((d for d in DIAS if re.search(rf"\b{d}\b", t)), None)
    id_match = PATRON_ID.search(t)
    entidades = {
        "tema": extraer_tema(raices) or tema_difuso(raices),
        "servicio": servicio,
        "tipo_asumido": tipo_asumido,
        "dia": dia,
        "hora": extraer_hora(t),
        "id_cita": f"IS{id_match.group(1)}" if id_match else None,
    }
    return {k: v for k, v in entidades.items() if v not in (None, False)}
