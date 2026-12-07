"""Pruebas de los endpoints de la API Flask, incluidos los errores."""
import io


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200 and r.json["estado"] == "ok" and "texto" in r.json["modelos"]


def test_turno_texto_y_sesion(cliente):
    r = cliente.post("/agente/turno", json={"texto": "Quiero una cita de medicina general el jueves a las 11"})
    assert r.status_code == 200 and "IS101" in r.json["respuesta"]
    sid = r.json["session_id"]
    r2 = cliente.post("/agente/turno", json={"session_id": sid, "texto": "IS101"})
    assert "Encontré su cita" in r2.json["respuesta"]


def test_sesiones_aisladas(cliente):
    a = cliente.post("/agente/turno", json={"texto": "Quiero una cita de medicina general el jueves a las 11"}).json
    b = cliente.post("/agente/turno", json={"texto": "IS101"}).json
    assert a["session_id"] != b["session_id"] and "No encontré" in b["respuesta"]


def test_turno_con_imagen(cliente, imagen):
    r = cliente.post("/agente/turno", data={"texto": "", "imagen": (io.BytesIO(imagen("receta_previa")), "receta.jpg")},
                     content_type="multipart/form-data")
    assert r.status_code == 200 and r.json["modalidad"] == "imagen" and r.json["componente"] == "vision"


def test_turno_sin_json(cliente):
    r = cliente.post("/agente/turno", data="texto plano", content_type="text/plain")
    assert r.status_code == 400 and r.json["error"]["codigo"] == "entrada_invalida"


def test_opcion_invalida(cliente):
    assert cliente.post("/agente/turno", json={"texto": "", "opcion": "borrar_todo"}).status_code == 400


def test_archivo_demasiado_grande(cliente):
    grande = io.BytesIO(b"0" * (7 * 1024 * 1024))
    r = cliente.post("/agente/turno", data={"imagen": (grande, "grande.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 413 and r.json["error"]["codigo"] == "archivo_grande"


def test_clasificar_texto(cliente):
    assert cliente.post("/clasificar-texto", json={"texto": ""}).status_code == 400
    r = cliente.post("/clasificar-texto", json={"texto": "¿Aceptan tarjeta?"})
    assert r.status_code == 200 and r.json["decision"] in {"aceptar", "aclarar", "fallback", "fuera_dominio"}


def test_clasificar_imagen(cliente, imagen):
    assert cliente.post("/clasificar-imagen").status_code == 400
    malo = cliente.post("/clasificar-imagen", data={"imagen": (io.BytesIO(b"nada"), "x.jpg")}, content_type="multipart/form-data")
    assert malo.status_code == 415
    r = cliente.post("/clasificar-imagen", data={"imagen": (io.BytesIO(imagen("identificacion")), "id.jpg")},
                     content_type="multipart/form-data")
    assert r.status_code == 200 and {"clase", "confianza", "calidad", "umbral"} <= set(r.json)


def test_limite_de_tasa(cliente):
    sid = cliente.post("/agente/turno", json={"texto": "hola"}).json["session_id"]
    codigos = [cliente.post("/agente/turno", json={"session_id": sid, "texto": "hola"}).status_code for _ in range(65)]
    assert 429 in codigos


def test_metricas_y_reinicio(cliente):
    sid = cliente.post("/agente/turno", json={"texto": "hola"}).json["session_id"]
    m = cliente.get("/metricas").json
    assert m["turnos"] >= 1 and "p95" in m["latencia_ms"]
    assert cliente.post("/sesion/reiniciar", json={"session_id": sid}).json["borrada"] is True


def test_ruta_inexistente(cliente):
    r = cliente.get("/no-existe")
    assert r.status_code == 404 and "error" in r.json
