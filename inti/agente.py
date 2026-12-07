"""Agente híbrido de Inti: percibir, decidir y actuar.

Capa reactiva: validación de la entrada y reglas de seguridad (emergencia, encuadre clínico, contención).
Tienen prioridad absoluta y su respuesta es inmediata.

Capa deliberativa: el agente mantiene una memoria de sesión (cita en curso, citas registradas, documentos
recibidos, contadores y aclaración pendiente) y un objetivo, preparar la consulta del paciente, entendido como
tener una cita registrada y su identificación recibida. Con esa memoria decide qué herramienta usar (clasificador
de intenciones, clasificador visual, base de conocimiento, agenda o derivación) y propone el siguiente paso que
acerca al paciente al objetivo.

Cada turno devuelve la respuesta y una traza con lo que hizo cada componente, que la interfaz muestra y el
monitor registra.
"""
import re
import time
import uuid

from . import conocimiento as kb
from .nlp import ClasificadorIntenciones
from .seguridad import PATRON_FUERA_ALCANCE, evaluar_seguridad
from .texto import extraer_entidades, normalizar_texto, preprocesar
from .vision import ClasificadorDocumentos, ImagenInvalida, abrir_imagen, evaluar_calidad

LONGITUD_MAXIMA = 500
INTENCIONES_SEGURIDAD = ("emergencia", "encuadre_clinico", "contener_frustracion")
RESPUESTAS_OPCION = {
    0: {"1", "uno", "primera", "la primera", "a", "opcion 1", "la 1", "lo primero"},
    1: {"2", "dos", "segunda", "la segunda", "b", "opcion 2", "la 2", "lo segundo"},
}


def crear_sesion():
    return {
        "id": uuid.uuid4().hex,
        "agenda": kb.construir_agenda_base(),
        "citas": {},
        "siguiente_id": 101,
        "contador_frustracion": 0,
        "fallbacks_consecutivos": 0,
        "pendiente": None,
        "aclaracion": None,
        "documentos": {},
        "turnos": 0,
        "creada": time.time(),
        "actualizada": time.time(),
    }


class AgenteInti:
    def __init__(self, nlp: ClasificadorIntenciones, vision: ClasificadorDocumentos):
        self.nlp = nlp
        self.vision = vision

    # ------------------------------------------------------------------ percibir
    def percibir(self, sesion, texto, imagen_bytes, opcion):
        """Convierte la entrada en una percepción estructurada. La imagen solo se procesa si no hay alerta."""
        traza, t0 = [], time.perf_counter()
        texto = (texto or "")
        p = {"texto": texto, "norm": normalizar_texto(texto), "imagen": None, "opcion": opcion, "seguridad": None,
             "entidades": {}, "nlp": None, "vision": None, "calidad": None, "error_imagen": None}

        if len(texto) > LONGITUD_MAXIMA:
            p["validacion"] = "entrada_larga"
        elif imagen_bytes is None and not p["norm"] and opcion is None:
            p["validacion"] = "entrada_vacia"
        elif imagen_bytes is None and opcion is None and p["norm"] and not re.search(r"[aeiou]", p["norm"]):
            p["validacion"] = "entrada_sin_sentido"
        else:
            p["validacion"] = "ok"
        traza.append({"componente": "validacion", "resultado": p["validacion"]})
        if p["validacion"] != "ok":
            return p, traza

        intencion, regla = evaluar_seguridad(p["norm"])
        if intencion:
            p["seguridad"] = {"intencion": intencion, "regla": regla}
            traza.append({"componente": "seguridad", "resultado": intencion, "regla": regla})
            return p, traza
        traza.append({"componente": "seguridad", "resultado": "sin_alerta"})

        if imagen_bytes is not None:
            t = time.perf_counter()
            try:
                img = abrir_imagen(imagen_bytes)
                p["calidad"] = evaluar_calidad(img)
                p["vision"] = self.vision.clasificar(img)
                traza.append({"componente": "vision", "clase": p["vision"]["clase"], "confianza": p["vision"]["confianza"],
                              "calidad": p["calidad"], "ms": round((time.perf_counter() - t) * 1000, 1)})
            except ImagenInvalida as e:
                p["error_imagen"] = str(e)
                traza.append({"componente": "vision", "resultado": "imagen_invalida", "detalle": str(e)})
            return p, traza

        if p["norm"]:
            pre = preprocesar(texto)
            p["entidades"] = extraer_entidades(texto, pre["raices"])
            if opcion is None:
                t = time.perf_counter()
                p["nlp"] = self.nlp.decidir(texto)
                traza.append({"componente": "nlp", "decision": p["nlp"]["decision"], "intencion": p["nlp"]["intencion"],
                              "motivo": p["nlp"]["motivo"], "confianza": p["nlp"]["confianza"],
                              "evidencia": p["nlp"]["evidencia"], "entidades": p["entidades"],
                              "ms": round((time.perf_counter() - t) * 1000, 1)})
        traza.append({"componente": "percepcion", "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return p, traza

    # ------------------------------------------------------------------ decidir
    def decidir(self, p, sesion):
        """Elige la acción. Devuelve un plan con la acción, la intención y la razón de la decisión."""
        if p["validacion"] != "ok":
            return {"accion": p["validacion"], "intencion": p["validacion"], "razon": "validación de la entrada"}
        if p["seguridad"]:
            return {"accion": p["seguridad"]["intencion"], "intencion": p["seguridad"]["intencion"],
                    "razon": f"capa reactiva: {p['seguridad']['regla']}"}
        if p["error_imagen"]:
            return {"accion": "imagen_invalida", "intencion": "enviar_documento", "razon": p["error_imagen"]}
        if p["vision"]:
            v, cal = p["vision"], p["calidad"]
            if cal["problemas"] and not v["acepta"]:
                return {"accion": "imagen_mala_calidad", "intencion": "enviar_documento",
                        "razon": f"calidad: {', '.join(cal['problemas'])}"}
            if not v["acepta"]:
                return {"accion": "doc_baja_confianza", "intencion": "enviar_documento", "razon": "confianza bajo el umbral"}
            if v["clase"] == "otro":
                return {"accion": "doc_otro", "intencion": "enviar_documento", "razon": "la imagen no es un documento del consultorio"}
            return {"accion": "registrar_documento", "intencion": "enviar_documento", "razon": f"documento: {v['clase']}"}

        # Respuesta a una aclaración pendiente: botón de la interfaz o "la primera" / "la segunda"
        if sesion.get("aclaracion"):
            opciones = sesion["aclaracion"]
            elegida = p["opcion"] if p["opcion"] in opciones else None
            if elegida is None:
                for i, palabras in RESPUESTAS_OPCION.items():
                    if p["norm"] in palabras:
                        elegida = opciones[i]
            if elegida:
                sesion["aclaracion"] = None
                return self._plan_intencion(elegida, p, sesion, "el paciente eligió una opción de la aclaración")
        if p["opcion"]:
            return self._plan_intencion(p["opcion"], p, sesion, "opción elegida en la interfaz")
        sesion["aclaracion"] = None

        ent = p["entidades"]
        # Reglas de contexto del Avance 1
        if "id_cita" in ent:
            return self._plan_intencion("consultar_cita", p, sesion, "contexto: identificador de cita")
        if sesion["pendiente"] == "agendar_cita" and any(k in ent for k in ("servicio", "dia", "hora")):
            return self._plan_intencion("agendar_cita", p, sesion, "contexto: datos de una cita pendiente")
        if all(k in ent for k in ("servicio", "dia", "hora")):
            return self._plan_intencion("agendar_cita", p, sesion, "contexto: solicitud completa")

        d = p["nlp"]
        if d["decision"] == "aceptar":
            return self._plan_intencion(d["intencion"], p, sesion, f"modelo (p={d['confianza']:.2f})")
        if d["decision"] == "aclarar":
            elegida = self._desempatar(d["opciones"], ent)
            if elegida:
                return self._plan_intencion(elegida, p, sesion, f"aclaración resuelta con entidades ({elegida})")
            return {"accion": "aclarar", "intencion": "aclarar", "opciones": d["opciones"],
                    "razon": f"dos intenciones cercanas: {d['opciones'][0]} y {d['opciones'][1]}"}
        if d["decision"] == "fuera_dominio":
            return {"accion": "fuera_dominio", "intencion": "fuera_dominio", "razon": f"compuerta de dominio: {d['motivo']}"}
        return {"accion": "fallback", "intencion": "fallback", "razon": f"compuerta de dominio: {d['motivo']}"}

    @staticmethod
    def _desempatar(opciones, ent):
        """Capa deliberativa: si las entidades del mensaje apoyan una de las dos opciones, no hace falta preguntar."""
        apoyo = {"consultar_informacion": "tema" in ent, "agendar_cita": any(k in ent for k in ("servicio", "dia", "hora")),
                 "consultar_cita": "id_cita" in ent}
        con_apoyo = [o for o in opciones if apoyo.get(o)]
        return con_apoyo[0] if len(con_apoyo) == 1 else None

    def _plan_intencion(self, intencion, p, sesion, razon):
        ent = p["entidades"]
        # Razonamiento de dominio: una pregunta de precio sobre homeopatía se responde con los costos
        if intencion == "orientacion_homeopatia" and ent.get("tema") == "costos":
            ent["servicio"] = ent.get("servicio") or "homeopatia_primera"
            return {"accion": "consultar_informacion", "intencion": "consultar_informacion",
                    "razon": razon + "; la entidad tema=costos convierte la pregunta en consulta de costos"}
        if intencion == "derivar_humano" and re.search(PATRON_FUERA_ALCANCE, p["norm"]):
            return {"accion": "derivar_fuera_alcance", "intencion": intencion, "razon": razon + "; cancelar o reagendar está fuera del MVP"}
        return {"accion": intencion, "intencion": intencion, "razon": razon}

    # ------------------------------------------------------------------ actuar
    def actuar(self, plan, p, sesion):
        a, ent = plan["accion"], p["entidades"]
        R = kb.RESPUESTAS
        botones = []
        if a in ("entrada_vacia", "entrada_sin_sentido", "entrada_larga"):
            texto = R[a]
        elif a == "emergencia":
            sesion["pendiente"] = None
            texto = R["emergencia"]
        elif a == "encuadre_clinico":
            sesion["pendiente"] = None
            texto = R["encuadre_clinico"]
        elif a == "contener_frustracion":
            sesion["contador_frustracion"] += 1
            nivel = min(sesion["contador_frustracion"], 3)
            texto = R[f"contencion_{nivel}"].format(contacto=kb.DATOS_CONTACTO, telefono=kb.CONSULTORIO["telefono"])
        elif a == "imagen_invalida":
            texto = R["imagen_invalida"]
        elif a == "imagen_mala_calidad":
            texto = R["imagen_mala_calidad"].format(problema=" y ".join(p["calidad"]["problemas"]))
        elif a == "doc_baja_confianza":
            texto = R["doc_baja_confianza"].format(conf=f"{p['vision']['confianza']:.0%}")
        elif a == "doc_otro":
            texto = R["doc_otro"]
        elif a == "registrar_documento":
            clase = p["vision"]["clase"]
            sesion["documentos"][clase] = p["vision"]["confianza"]  # se registra el tipo, nunca la imagen
            sesion["pendiente"] = None
            texto = R[f"doc_{clase}"].format(conf=f"{p['vision']['confianza']:.0%}", faltan=self._siguiente_paso(sesion))
        elif a == "aclarar":
            o1, o2 = plan["opciones"]
            sesion["aclaracion"] = [o1, o2]
            texto = R["aclarar"].format(opcion_a=kb.DESCRIPCION_INTENCION[o1], opcion_b=kb.DESCRIPCION_INTENCION[o2])
            botones = [{"intencion": o, "etiqueta": kb.DESCRIPCION_INTENCION[o].capitalize()} for o in (o1, o2)]
        elif a == "fuera_dominio":
            texto = R["fuera_dominio"]
        elif a == "saludo":
            texto = R["saludo"]
        elif a == "consultar_informacion":
            texto = self._informacion(ent)
        elif a == "orientacion_homeopatia":
            texto = R["orientacion_homeopatia"]
        elif a == "agendar_cita":
            texto = self._agendar(ent, sesion)
        elif a == "consultar_cita":
            texto = self._consultar_cita(ent, sesion)
        elif a == "enviar_documento":
            sesion["pendiente"] = "enviar_documento"
            texto = R["enviar_documento_pide"]
        elif a == "derivar_humano":
            sesion["pendiente"] = None
            texto = R["derivar_humano"].format(contacto=kb.DATOS_CONTACTO)
        elif a == "derivar_fuera_alcance":
            sesion["pendiente"] = None
            texto = R["derivar_fuera_alcance"].format(contacto=kb.DATOS_CONTACTO)
        elif a == "despedida":
            texto = R["despedida"]
            sesion.update({"pendiente": None, "contador_frustracion": 0, "fallbacks_consecutivos": 0, "aclaracion": None})
        else:  # fallback
            sesion["fallbacks_consecutivos"] += 1
            clave = "fallback_derivacion" if sesion["fallbacks_consecutivos"] >= 2 else "fallback"
            texto = R[clave].format(contacto=kb.DATOS_CONTACTO)
        if a not in ("fallback", "fuera_dominio", "entrada_vacia", "entrada_sin_sentido", "aclarar"):
            sesion["fallbacks_consecutivos"] = 0
        if a == "fuera_dominio":
            sesion["fallbacks_consecutivos"] += 1
        return texto, botones

    # ------------------------------------------------------------------ herramientas
    def _informacion(self, ent):
        tema = ent.get("tema")
        if tema is None:
            return kb.RESPUESTAS["info_menu"]
        if tema == "costos":
            modalidad = kb.SERVICIOS[ent["servicio"]]["modalidad"] if "servicio" in ent else None
            return kb.RESPUESTAS["info_costos"].format(detalle=kb.texto_costos(modalidad))
        return kb.RESPUESTAS[f"info_{tema}"]

    def _agendar(self, ent, sesion):
        R = kb.RESPUESTAS
        faltantes = [n for c, n in [("servicio", "el servicio"), ("dia", "el día"), ("hora", "la hora")] if c not in ent]
        if faltantes:
            sesion["pendiente"] = "agendar_cita"
            return R["agendar_faltan"].format(faltantes=kb.formatear_lista(faltantes))
        dia, hora = ent["dia"], ent["hora"]
        if dia not in sesion["agenda"]:
            sesion["pendiente"] = "agendar_cita"
            return R["agendar_cerrado"].format(dia=kb.NOMBRE_DIA[dia])
        libres = sesion["agenda"][dia]
        if hora[1] != 0 or hora[0] not in libres:
            sesion["pendiente"] = "agendar_cita"
            texto_libres = kb.formatear_lista([f"{h:02d}:00" for h in libres]) if libres else "ninguno"
            return R["agendar_no_disponible"].format(dia=kb.NOMBRE_DIA[dia], hora=f"{hora[0]:02d}:{hora[1]:02d}", libres=texto_libres)
        id_cita = f"IS{sesion['siguiente_id']}"
        sesion["siguiente_id"] += 1
        libres.remove(hora[0])
        servicio = kb.SERVICIOS[ent["servicio"]]["nombre"]
        sesion["citas"][id_cita] = {"servicio": servicio, "dia": kb.NOMBRE_DIA[dia], "hora": f"{hora[0]:02d}:{hora[1]:02d}"}
        sesion["pendiente"] = None
        sesion["contador_frustracion"] = 0
        nota = "La registré como primera vez; si es de seguimiento, indíquelo al llegar. " if ent.get("tipo_asumido") else ""
        return R["agendar_exito"].format(servicio=servicio, dia=kb.NOMBRE_DIA[dia], hora=f"{hora[0]:02d}:{hora[1]:02d}",
                                         id_cita=id_cita, nota=nota, siguiente=self._siguiente_paso(sesion))

    def _consultar_cita(self, ent, sesion):
        R = kb.RESPUESTAS
        if "id_cita" not in ent:
            sesion["pendiente"] = "consultar_cita"
            return R["consultar_pide_id"]
        sesion["pendiente"] = None
        cita = sesion["citas"].get(ent["id_cita"])
        if cita is None:
            return R["consultar_no_encontrada"].format(id_cita=ent["id_cita"])
        return R["consultar_exito"].format(id_cita=ent["id_cita"], **cita)

    def _siguiente_paso(self, sesion):
        """Capa deliberativa: propone el paso que acerca al paciente al objetivo (cita + identificación)."""
        tiene_cita = bool(sesion["citas"])
        docs = sesion["documentos"]
        if tiene_cita and "identificacion" not in docs:
            return ("Para tener lista su consulta, si lo desea puede enviarme ahora una foto de su identificación "
                    "(use un documento ficticio en esta versión de prueba).")
        if not tiene_cita and docs:
            faltan = [kb.NOMBRE_DOCUMENTO[c] for c in kb.NOMBRE_DOCUMENTO if c not in docs]
            extra = f" También puede enviar {kb.formatear_lista(faltan)}." if faltan else ""
            return "Aún no tiene una cita registrada en esta conversación. ¿Quiere que la agendemos?" + extra
        faltan = [kb.NOMBRE_DOCUMENTO[c] for c in kb.NOMBRE_DOCUMENTO if c not in docs]
        if not faltan:
            return "Ya tengo los tres tipos de documento y su cita está registrada. ¿Le ayudo con algo más?"
        if tiene_cita:
            return f"Su consulta ya tiene cita e identificación. Si lo desea, también puede enviar {kb.formatear_lista(faltan)}."
        return "¿Le ayudo con algo más?"

    def estado_objetivo(self, sesion):
        return {"cita_registrada": bool(sesion["citas"]), "identificacion_recibida": "identificacion" in sesion["documentos"],
                "documentos": sorted(sesion["documentos"]),
                "completo": bool(sesion["citas"]) and "identificacion" in sesion["documentos"]}

    # ------------------------------------------------------------------ ciclo completo
    def turno(self, sesion, texto="", imagen_bytes=None, opcion=None):
        t0 = time.perf_counter()
        p, traza = self.percibir(sesion, texto, imagen_bytes, opcion)
        plan = self.decidir(p, sesion)
        respuesta, botones = self.actuar(plan, p, sesion)
        sesion["turnos"] += 1
        sesion["actualizada"] = time.time()
        modalidad = ("texto+imagen" if imagen_bytes is not None and (texto or "").strip()
                     else "imagen" if imagen_bytes is not None else "opcion" if opcion else "texto")
        componente = ("seguridad" if plan["accion"] in INTENCIONES_SEGURIDAD
                      else "validacion" if plan["accion"].startswith("entrada_")
                      else "vision" if p["vision"] is not None or p["error_imagen"] else
                      "contexto" if plan["razon"].startswith("contexto") else "nlp")
        confianza = (p["vision"]["confianza"] if p["vision"] else p["nlp"]["confianza"] if p["nlp"] else None)
        traza.append({"componente": "agente", "accion": plan["accion"], "razon": plan["razon"],
                      "objetivo": self.estado_objetivo(sesion)})
        return {
            "respuesta": respuesta, "botones": botones, "intencion": plan["intencion"], "accion": plan["accion"],
            "componente": componente, "confianza": confianza, "modalidad": modalidad,
            "clase_imagen": p["vision"]["clase"] if p["vision"] else None,
            "entidades": {k: v for k, v in p["entidades"].items() if k != "tipo_asumido"},
            "objetivo": self.estado_objetivo(sesion), "traza": traza,
            "longitud_texto": len(texto or ""), "latencia_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
