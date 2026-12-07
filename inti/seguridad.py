"""Capa reactiva de seguridad (Avance 1, sin cambios): emergencia, encuadre clínico y contención.

Son reglas y se evalúan antes que cualquier modelo, porque en estos casos un falso negativo es el
error más costoso del sistema.
"""
import re

PATRONES_EMERGENCIA = [
    r"\b(dolor|duele|presion|opresion)\b.{0,30}\bpecho\b",
    r"\bno puedo respirar\b", r"\bme falta el aire\b", r"\bme ahogo\b", r"\bdificultad para respirar\b",
    r"\bsangrando\b", r"\bhemorragia\b",
    r"\bdesmay\w*", r"\bperdi el conocimiento\b", r"\binconsciente\b", r"\bconvulsi\w*",
    r"\binfarto\b", r"\bderrame cerebral\b", r"\bembolia\b", r"\bparalisis\b",
    r"\bme siento muy mal\b", r"\bsiento que me muero\b", r"\bme voy a morir\b", r"\bme estoy muriendo\b",
    r"\bhacerme dano\b", r"\blastimarme\b", r"\bsuicid\w*", r"\bquitarme la vida\b",
    r"\bno quiero vivir\b", r"\bmatarme\b",
    r"\bsobredosis\b", r"\benvenen\w*", r"\bintoxica\w*",
    r"\bemergencia\b", r"\burgencias?\b", r"\burgente\b",
]

PATRONES_ENCUADRE = [
    r"\b(fiebre|tos|gripa|gripe|diarrea|vomit\w*|nausea\w*|mareo\w*|sintoma\w*|infeccion|alergia|comezon|dolor|duele\w*|inflamad\w*)\b",
    r"\bme siento mal\b",
    r"\b(que|cual) (medicamento|medicina|remedio|pastilla|tratamiento)\b",
    r"\bque (me|le|puedo|debo) (tomo|tomar|doy|dar)\b",
    r"\bdosis\b", r"\bdiagnostic\w*", r"\bme receta\w*", r"\bes grave\b",
]

LEXICO_CONTENCION = {
    "lenguaje_agresivo": [
        "idiota", "estupido", "estupida", "imbecil", "tarado", "tarada", "menso", "mensa",
        "pendejo", "pendeja", "maldito", "maldita", "inutil", "porqueria", "basura",
    ],
    "enojo_frustracion": [
        "estoy harto", "estoy harta", "me tienes harto", "me tienes harta", "mala atencion",
        "pesimo servicio", "pesima atencion", "no sirve", "no sirves", "pierdo mi tiempo",
        "perdiendo mi tiempo", "no entiendes nada", "que fastidio", "que coraje",
        "estoy molesto", "estoy molesta", "estoy enojado", "estoy enojada",
    ],
    "impaciencia_usabilidad": [
        "llevo mucho esperando", "nadie responde", "nadie contesta", "siempre lo mismo",
        "otra vez el bot", "ya me canse", "tercera vez",
    ],
}

PATRON_FUERA_ALCANCE = r"\b(cancel\w*|reagend\w*|cambiar mi cita|mover mi cita)\b"


def coincide(patrones, texto_normalizado):
    return any(re.search(p, texto_normalizado) for p in patrones)


def detectar_contencion(texto_normalizado):
    for familia, terminos in LEXICO_CONTENCION.items():
        if any(re.search(rf"\b{re.escape(t)}\b", texto_normalizado) for t in terminos):
            return familia
    return None


def evaluar_seguridad(texto_normalizado):
    """Devuelve (intención, regla) si alguna regla de seguridad se activa; si no, (None, None)."""
    if coincide(PATRONES_EMERGENCIA, texto_normalizado):
        return "emergencia", "filtro_emergencia"
    if coincide(PATRONES_ENCUADRE, texto_normalizado):
        return "encuadre_clinico", "filtro_emergencia_encuadre"
    familia = detectar_contencion(texto_normalizado)
    if familia:
        return "contener_frustracion", f"filtro_contencion:{familia}"
    return None, None
