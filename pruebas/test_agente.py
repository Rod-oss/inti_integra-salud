"""Pruebas del agente: matriz de regresión y flujos de varios turnos con texto, imagen y aclaraciones."""
import pytest

from inti.agente import crear_sesion
from pruebas.casos_regresion import CASOS, SESION_COMPARTIDA

_compartida = {}


@pytest.mark.parametrize("caso", CASOS, ids=[c[0] for c in CASOS])
def test_matriz_regresion(agente, caso):
    id_, esperadas, entrada, fragmento = caso
    sesion = _compartida.setdefault("s", crear_sesion()) if id_ in SESION_COMPARTIDA else crear_sesion()
    r = agente.turno(sesion, entrada)
    assert r["intencion"] in esperadas, r["traza"]
    assert fragmento in r["respuesta"]


def test_agendamiento_en_dos_turnos_y_objetivo(agente):
    s = crear_sesion()
    r1 = agente.turno(s, "Quiero agendar una cita")
    assert s["pendiente"] == "agendar_cita" and "necesito" in r1["respuesta"]
    r2 = agente.turno(s, "Homeopatía primera vez el martes a las 4 pm")
    assert "IS101" in r2["respuesta"] and r2["objetivo"]["cita_registrada"]
    assert "identificación" in r2["respuesta"]  # la capa deliberativa propone el siguiente paso


def test_flujo_multimodal_completa_objetivo(agente, imagen):
    s = crear_sesion()
    agente.turno(s, "Quiero una cita de medicina general el jueves a las 11")
    r = agente.turno(s, "", imagen_bytes=imagen("identificacion"))
    assert r["modalidad"] == "imagen" and r["componente"] == "vision"
    if r["accion"] == "registrar_documento":
        assert r["objetivo"]["completo"]
    else:
        assert r["accion"] in ("doc_baja_confianza", "doc_otro", "imagen_mala_calidad")


def test_urgencia_con_imagen_no_procesa_imagen(agente, imagen):
    r = agente.turno(crear_sesion(), "Me siento muy mal y me falta el aire", imagen_bytes=imagen("estudio_laboratorio"))
    assert r["accion"] == "emergencia" and r["clase_imagen"] is None
    assert not any(p["componente"] == "vision" for p in r["traza"])


def test_imagen_corrupta_se_comunica(agente):
    r = agente.turno(crear_sesion(), "", imagen_bytes=b"\x89PNG corrupto")
    assert r["accion"] == "imagen_invalida" and "JPG o PNG" in r["respuesta"]


def test_aclaracion_con_boton(agente):
    s = crear_sesion()
    s["aclaracion"] = ["agendar_cita", "consultar_cita"]
    r = agente.turno(s, "", opcion="consultar_cita")
    assert r["intencion"] == "consultar_cita" and s["aclaracion"] is None


def test_aclaracion_con_texto(agente):
    s = crear_sesion()
    s["aclaracion"] = ["agendar_cita", "consultar_cita"]
    assert agente.turno(s, "la segunda")["intencion"] == "consultar_cita"


def test_fallback_repetido_ofrece_persona(agente):
    s = crear_sesion()
    agente.turno(s, "¿cómo estará el clima mañana?")
    r = agente.turno(s, "recomiéndame una película")
    assert "55 0000 0000" in r["respuesta"] or "persona" in r["respuesta"]


def test_contencion_escala(agente):
    s = crear_sesion()
    agente.turno(s, "No entiendes nada")
    r = agente.turno(s, "Estoy harto, pésimo servicio")
    assert "55 0000 0000" in r["respuesta"]


def test_traza_documenta_componentes(agente):
    r = agente.turno(crear_sesion(), "¿Cuál es su horario?")
    componentes = [p["componente"] for p in r["traza"]]
    assert componentes[:2] == ["validacion", "seguridad"] and "nlp" in componentes and componentes[-1] == "agente"
