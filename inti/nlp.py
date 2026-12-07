"""Componente de NLP: clasificador de intenciones y compuerta de dominio.

El clasificador conserva la configuración seleccionada en el Avance 2 (stopwords personalizadas, stemming,
TF-IDF de palabras y de n-gramas de caracteres, SVM lineal calibrada). El proyecto final agrega la
compuerta de dominio, que decide si un mensaje se acepta, se rechaza como fuera de dominio, se aclara
o cae en fallback.
"""
import re
from functools import lru_cache
from dataclasses import dataclass, field

import numpy as np
from nltk.metrics.distance import edit_distance
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .texto import Analizador, normalizar_texto, preprocesar_ml

CLASE_FUERA = "fuera_dominio"

# Raíces que anclan un mensaje al consultorio aunque traiga palabras desconocidas
ANCLAS_DOMINIO = {
    "consult", "consultori", "cit", "doctor", "medic", "homeopat", "homeop", "inti", "recet",
    "estudi", "analisis", "laboratori", "certific", "credencial", "ine", "identif", "integr",
    "agend", "reserv", "recepcion", "recepcionist", "secretari", "cancel", "reagend",
}


def crear_pipeline(semilla=42, balancear=False):
    """Pipeline del Avance 2. Con balancear=True se usan pesos por clase (necesario con la clase fuera_dominio)."""
    vec = FeatureUnion([
        ("palabras", TfidfVectorizer(tokenizer=Analizador("personalizada", "stem"), lowercase=False,
                                     token_pattern=None, ngram_range=(1, 2))),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", preprocessor=normalizar_texto,
                                       ngram_range=(2, 5), sublinear_tf=True)),
    ])
    svm = LinearSVC(C=1.0, random_state=semilla, class_weight="balanced" if balancear else None)
    return Pipeline([("vec", vec), ("clf", CalibratedClassifierCV(svm, method="sigmoid", cv=5))])


@lru_cache(maxsize=4096)
def terminos_contenido(texto):
    """Raíces de contenido usadas por la regla de vocabulario desconocido."""
    return tuple(t for t in preprocesar_ml(texto) if len(t) >= 3 and not t.isdigit() and not re.fullmatch(r"is\d+", t))


@dataclass
class ConfigCompuerta:
    """Parámetros de decisión. Se ajustan con validación cruzada sin tocar los conjuntos de prueba."""
    umbral: float = 0.51             # probabilidad mínima para aceptar la intención más probable
    umbral_seguro: float = 1.01      # con esta confianza se acepta aunque la segunda opción esté cerca
    margen_aclarar: float = 0.0      # si las dos primeras intenciones están más cerca que esto, se pregunta
    umbral_aclarar: float = 0.25     # por debajo de este valor no se aclara: fallback
    usar_clase_fuera: bool = True    # la clase fuera_dominio rechaza el mensaje
    umbral_fuera: float = 0.0        # confianza mínima para el mensaje explícito de fuera de dominio
    usar_vocabulario: bool = True    # regla de vocabulario desconocido
    proporcion_desconocida: float = 0.34
    umbral_confianza_alta: float = 0.85  # con confianza mayor no se aplica la regla de vocabulario
    usar_aclaracion: bool = True
    proteger_conocido: bool = False  # no rechazar por el detector si todas las palabras son del dominio y hay un tema
    vocabulario: frozenset = field(default_factory=frozenset)


_cache_desconocido = {}


def tiene_tema(terminos):
    from .texto import RAICES_TEMA
    raices = set().union(*RAICES_TEMA.values())
    return any(t in raices for t in terminos)


def es_desconocido(termino, vocabulario):
    """Un término es desconocido si no está en el vocabulario ni a una edición de distancia (tolera errores)."""
    clave = (termino, id(vocabulario))
    if clave not in _cache_desconocido:
        if termino in vocabulario:
            r = False
        elif len(termino) >= 4:
            r = not any(abs(len(v) - len(termino)) <= 1 and edit_distance(termino, v) <= 1 for v in vocabulario)
        else:
            r = True
        _cache_desconocido[clave] = r
    return _cache_desconocido[clave]


def crear_detector(semilla=42):
    """Detector binario de dominio (dentro = 0, fuera = 1) con la misma representación del clasificador."""
    return crear_pipeline(semilla, balancear=True)


class ClasificadorIntenciones:
    """Con detector=None usa un solo modelo con la clase fuera_dominio (variantes V1 a V3 del experimento).
    Con detector usa dos etapas: detector binario de dominio y clasificador de las 8 intenciones (versión final)."""

    def __init__(self, pipeline, config: ConfigCompuerta, detector=None):
        self.pipeline = pipeline
        self.config = config
        self.detector = detector
        self.clases = list(pipeline.classes_)

    def probabilidades(self, texto):
        probs = dict(zip(self.clases, self.pipeline.predict_proba([texto])[0]))
        if self.detector is not None:
            probs[CLASE_FUERA] = float(self.detector.predict_proba([texto])[0][list(self.detector.classes_).index(CLASE_FUERA)])
        return probs

    def decidir(self, texto, probs=None):
        """Devuelve la decisión de la compuerta con la evidencia que la sustenta (para la traza del agente)."""
        c = self.config
        probs = probs if probs is not None else self.probabilidades(texto)
        dos_etapas = getattr(self, "detector", None) is not None or probs.get("__dos_etapas__", False)
        probs = {k: v for k, v in probs.items() if k != "__dos_etapas__"}
        if dos_etapas:
            p_fuera_det = probs.get(CLASE_FUERA, 0.0)
            probs_int = {k: v for k, v in probs.items() if k != CLASE_FUERA}
            orden = sorted(probs_int.items(), key=lambda kv: kv[1], reverse=True)
            top, p_top = (CLASE_FUERA, p_fuera_det) if p_fuera_det >= c.umbral_fuera else orden[0]
            if top == CLASE_FUERA and c.proteger_conocido:
                terminos_t = terminos_contenido(texto)
                if terminos_t and not any(es_desconocido(t, c.vocabulario) for t in terminos_t) and tiene_tema(terminos_t):
                    top, p_top = orden[0]
        else:
            orden = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            top, p_top = orden[0]
        dominio = [(k, v) for k, v in orden if k != CLASE_FUERA]
        (d1, p1), (d2, p2) = dominio[0], dominio[1]
        terminos = terminos_contenido(texto)
        desconocidos = [t for t in terminos if es_desconocido(t, c.vocabulario)] if c.usar_vocabulario else []
        anclado = any(t.startswith(a) for t in terminos for a in ANCLAS_DOMINIO)
        prop_desc = len(desconocidos) / len(terminos) if terminos else 0.0
        evidencia = {"top": top, "p_top": round(float(p_top), 3), "segunda": d2, "p_segunda": round(float(p2), 3),
                     "p_fuera": round(float(probs.get(CLASE_FUERA, 0.0)), 3), "desconocidos": list(desconocidos),
                     "proporcion_desconocida": round(prop_desc, 2), "anclado": anclado}

        def salida(decision, intencion, motivo, opciones=None):
            r = {"decision": decision, "intencion": intencion, "motivo": motivo,
                 "confianza": round(float(p1 if decision in ("aceptar", "aclarar") else p_top), 3), "evidencia": evidencia}
            if opciones:
                r["opciones"] = opciones
            return r

        if c.usar_clase_fuera and top == CLASE_FUERA:
            if p_top >= c.umbral_fuera:
                return salida("fuera_dominio", None, "clase_fuera_dominio")
            return salida("fallback", None, "fuera_dominio_baja_confianza")
        if (c.usar_vocabulario and desconocidos and not anclado and prop_desc >= c.proporcion_desconocida
                and p1 < c.umbral_confianza_alta):
            return salida("fuera_dominio", None, "vocabulario_desconocido")
        cercanas = c.usar_aclaracion and (p1 - p2) <= c.margen_aclarar
        if p1 >= c.umbral and (not cercanas or p1 >= c.umbral_seguro):
            return salida("aceptar", d1, "modelo")
        if cercanas and p1 >= c.umbral_aclarar:
            return salida("aclarar", None, "dos_intenciones_cercanas", [d1, d2])
        return salida("fallback", None, "confianza_baja")


def vocabulario_dominio(frases_dominio, textos_conocimiento=()):
    vocab = set()
    for t in list(frases_dominio) + list(textos_conocimiento):
        vocab.update(terminos_contenido(t))
    return frozenset(vocab)


def probabilidades_a_matriz(pipeline, textos):
    return np.asarray(pipeline.predict_proba(textos))
