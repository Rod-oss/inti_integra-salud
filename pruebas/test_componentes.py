"""Pruebas unitarias de preprocesamiento, entidades, seguridad, compuerta de dominio y visión."""
import io

import pytest
from PIL import Image

from inti.seguridad import evaluar_seguridad
from inti.texto import extraer_entidades, normalizar_texto, preprocesar
from inti.vision import ImagenInvalida, abrir_imagen, evaluar_calidad


def test_normalizacion():
    assert normalizar_texto("¿Cuándo ABREN?  ") == "cuando abren"


@pytest.mark.parametrize("texto,esperado", [
    ("Quiero homeopatía el sábado a las 11", {"servicio": "homeopatia_primera", "dia": "sabado", "hora": (11, 0)}),
    ("mi cita es la IS101", {"id_cita": "IS101"}),
    ("medicina general de seguimiento el viernes 4 pm", {"servicio": "medicina_general_subsecuente", "dia": "viernes", "hora": (16, 0)}),
])
def test_entidades(texto, esperado):
    ent = extraer_entidades(texto, preprocesar(texto)["raices"])
    for k, v in esperado.items():
        assert ent[k] == v


def test_tema_tolera_error_ortografico():
    assert extraer_entidades("dirrecion del consultorio", preprocesar("dirrecion del consultorio")["raices"])["tema"] == "ubicacion"


@pytest.mark.parametrize("texto,intencion", [
    ("me duele mucho el pecho", "emergencia"), ("quiero hacerme daño", "emergencia"),
    ("tengo tos, ¿qué medicamento me tomo?", "encuadre_clinico"), ("eres un inútil", "contener_frustracion"),
    ("¿cuál es su horario?", None),
])
def test_capa_reactiva(texto, intencion):
    assert evaluar_seguridad(normalizar_texto(texto))[0] == intencion


@pytest.mark.parametrize("texto,decisiones", [
    ("¿Cuál es su horario?", {"aceptar"}), ("quiero agendar una cita", {"aceptar"}),
    ("¿cuánto cuesta la gasolina?", {"fuera_dominio", "fallback"}), ("recomiéndame una serie", {"fuera_dominio", "fallback"}),
])
def test_compuerta_de_dominio(agente, texto, decisiones):
    d = agente.nlp.decidir(texto)
    assert d["decision"] in decisiones
    assert {"top", "p_fuera", "desconocidos"} <= set(d["evidencia"])


def test_imagen_invalida():
    with pytest.raises(ImagenInvalida):
        abrir_imagen(b"esto no es una imagen")
    with pytest.raises(ImagenInvalida):
        abrir_imagen(b"")


def test_calidad_detecta_foto_oscura():
    buf = io.BytesIO(); Image.new("RGB", (300, 300), (8, 8, 8)).save(buf, "JPEG")
    assert "muy oscura" in evaluar_calidad(abrir_imagen(buf.getvalue()))["problemas"]


@pytest.mark.parametrize("clase", ["identificacion", "receta_previa", "estudio_laboratorio", "otro"])
def test_vision_devuelve_distribucion(agente, imagen, clase):
    r = agente.vision.clasificar(abrir_imagen(imagen(clase)))
    assert r["clase"] in r["probabilidades"] and abs(sum(r["probabilidades"].values()) - 1) < 0.01
