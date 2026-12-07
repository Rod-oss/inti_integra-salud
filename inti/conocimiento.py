"""Base de conocimiento de Inti: datos ficticios del consultorio y plantillas de respuesta.

Se conserva el contenido de los Avances 1 y 2. Los cambios del proyecto final están marcados
con el comentario "Proyecto final".
"""

CONSULTORIO = {
    "nombre": "Consultorio Integra Salud",
    "asistente": "Inti",
    "telefono": "55 0000 0000",
    "correo": "contacto@integrasalud.example",
    "direccion": "Av. Ejemplo 123, colonia Centro, Ciudad de México",
}

# Horario de atención: (hora de apertura, hora de cierre); None = cerrado
HORARIO = {
    "lunes": (10, 18), "martes": (10, 18), "miercoles": (10, 18),
    "jueves": (10, 18), "viernes": (10, 18), "sabado": (10, 14),
    "domingo": None,
}
NOMBRE_DIA = {"lunes": "lunes", "martes": "martes", "miercoles": "miércoles", "jueves": "jueves",
              "viernes": "viernes", "sabado": "sábado", "domingo": "domingo"}

SERVICIOS = {
    "medicina_general_primera":     {"nombre": "Consulta de medicina general, primera vez", "modalidad": "medicina_general", "duracion": 45, "costo": 800},
    "medicina_general_subsecuente": {"nombre": "Consulta de medicina general, seguimiento",  "modalidad": "medicina_general", "duracion": 30, "costo": 600},
    "homeopatia_primera":           {"nombre": "Consulta de homeopatía, primera vez",         "modalidad": "homeopatia",       "duracion": 60, "costo": 1000},
    "homeopatia_subsecuente":       {"nombre": "Consulta de homeopatía, seguimiento",          "modalidad": "homeopatia",       "duracion": 45, "costo": 700},
    "certificado_medico":           {"nombre": "Expedición de certificado médico",             "modalidad": "certificado",      "duracion": 30, "costo": 500},
}

METODOS_PAGO = ["efectivo", "tarjeta de débito o crédito en el consultorio", "transferencia electrónica"]
DOCUMENTOS = ["una identificación oficial", "la lista de medicamentos que toma actualmente"]
DOCUMENTOS_OPCIONALES = "Si tiene estudios, análisis o recetas previas, llévelos también."

NOMBRE_DOCUMENTO = {"identificacion": "su identificación", "receta_previa": "recetas previas",
                    "estudio_laboratorio": "estudios de laboratorio"}


def construir_agenda_base():
    """Agenda simulada: bloques de una hora; algunos bloques de prueba ya están ocupados."""
    agenda = {}
    for dia, horario in HORARIO.items():
        if horario:
            apertura, cierre = horario
            agenda[dia] = list(range(apertura, cierre))
    for dia, hora in [("lunes", 10), ("martes", 12), ("jueves", 16), ("sabado", 10)]:
        agenda[dia].remove(hora)
    return agenda


def formatear_lista(elementos):
    if len(elementos) == 1:
        return elementos[0]
    return ", ".join(elementos[:-1]) + " y " + elementos[-1]


def texto_costos(modalidad=None):
    lineas = [f"{s['nombre']}: ${s['costo']:,} MXN ({s['duracion']} minutos)"
              for s in SERVICIOS.values() if modalidad in (None, s["modalidad"])]
    return " ".join(f"{linea}." for linea in lineas)


def texto_horario():
    return "Lunes a viernes: 10:00 a 18:00 horas. Sábado: 10:00 a 14:00 horas. Domingo: cerrado."


DATOS_CONTACTO = (f"teléfono {CONSULTORIO['telefono']} o correo {CONSULTORIO['correo']}, "
                  "de lunes a viernes de 10:00 a 18:00 horas y sábados de 10:00 a 14:00 horas")

RESPUESTAS = {
    "saludo": (
        "Hola, soy Inti, asistente automatizada del Consultorio Integra Salud. "
        "Puedo darle información del consultorio (horarios, ubicación, contacto, servicios, costos, "
        "formas de pago y documentos), orientarle sobre la consulta de homeopatía, registrar una cita "
        "de prueba, consultar una cita registrada, recibir la foto de un documento o comunicarle con una persona. "
        "No puedo dar orientación médica. Esta es una versión de prueba con datos ficticios: por favor no comparta "
        "datos personales ni de salud. ¿En qué le puedo ayudar?"),
    "info_horarios": f"Nuestro horario es el siguiente. {texto_horario()} ¿Le gustaría agendar una cita?",
    "info_ubicacion": f"Estamos en {CONSULTORIO['direccion']} (dirección ficticia de prueba). ¿Necesita algo más?",
    "info_contacto": f"Puede comunicarse al {DATOS_CONTACTO}. ¿Le ayudo con algo más?",
    "info_servicios": (
        "Ofrecemos consulta de medicina general, consulta de homeopatía (primera vez y seguimiento) "
        "y expedición de certificado médico. Si quiere, le comparto los costos o le explico en qué "
        "consiste la consulta de homeopatía."),
    "info_costos": "Estos son los costos de prueba: {detalle} ¿Desea agendar una cita?",
    "info_metodos_pago": f"Aceptamos {formatear_lista(METODOS_PAGO)}. ¿Le ayudo con algo más?",
    "info_documentos": (f"Para su consulta le recomendamos llevar {formatear_lista(DOCUMENTOS)}. "
                        f"{DOCUMENTOS_OPCIONALES} Le pedimos llegar quince minutos antes para su registro."),
    "info_menu": (
        "Con gusto. Puedo informarle sobre horarios, ubicación, contacto, servicios, costos, "
        "formas de pago o documentos para la consulta. ¿Sobre cuál tema desea saber?"),
    "orientacion_homeopatia": (
        "La consulta de homeopatía es una valoración que realiza el médico del consultorio; la primera "
        "visita dura aproximadamente sesenta minutos e incluye una entrevista detallada sobre sus "
        "antecedentes y hábitos. Es una modalidad complementaria a la medicina general y la decisión "
        "sobre su pertinencia corresponde al profesional. ¿Le gustaría agendar una consulta o conocer los costos?"),
    "agendar_faltan": (
        "Para registrar su cita de prueba necesito {faltantes}. Escríbalo en un solo mensaje, por ejemplo: "
        "\"homeopatía primera vez el jueves a las 11\". Agendamos de lunes a viernes de 10:00 a 17:00 "
        "y sábados de 10:00 a 13:00."),
    "agendar_cerrado": "El consultorio no atiende en {dia}. Puede elegir de lunes a sábado. ¿Qué otro día le acomoda?",
    "agendar_no_disponible": (
        "El {dia} a las {hora} no hay espacio disponible. Los horarios libres ese día son: {libres}. "
        "Escriba de nuevo el servicio, el día y la hora que prefiera."),
    "agendar_exito": (
        "Su cita de prueba quedó registrada. Servicio: {servicio}. Día: {dia}. Hora: {hora}. "
        "Identificador: {id_cita}. {nota}Le pedimos llegar quince minutos antes y llevar una "
        "identificación oficial. Guarde su identificador para consultar la cita. {siguiente}"),
    "consultar_pide_id": "Con gusto la reviso. ¿Me comparte el identificador de su cita? Tiene el formato IS101.",
    "consultar_exito": (
        "Encontré su cita {id_cita}. Servicio: {servicio}. Día: {dia}. Hora: {hora}. En esta versión no es "
        "posible cancelar ni reagendar por este medio; para hacerlo comuníquese al consultorio."),
    "consultar_no_encontrada": (
        "No encontré una cita con el identificador {id_cita} en esta sesión. Puedo registrar una cita nueva "
        "o comunicarle con una persona del consultorio. ¿Qué prefiere?"),
    "derivar_humano": (
        "Entiendo, prefiere atención personal. Puede comunicarse al {contacto}. Tenga a la mano su nombre "
        "y, si ya tiene cita, su identificador."),
    "derivar_fuera_alcance": (
        "La cancelación y el reagendamiento de citas todavía no están disponibles en este asistente. "
        "Para hacerlo comuníquese al {contacto}."),
    "emergencia": (
        "Lo que describe puede requerir atención inmediata. Por favor llame ahora al 911 o acuda al servicio "
        "de urgencias más cercano. Si usted o alguien más está en riesgo de hacerse daño, también puede "
        "llamar a la Línea de la Vida al 800 911 2000, disponible las 24 horas. No espere a su próxima cita."),
    "encuadre_clinico": (
        "Como asistente automatizada no puedo valorar síntomas ni recomendar medicamentos o tratamientos; eso "
        "corresponde al médico. Puedo ayudarle a registrar una consulta. Si los síntomas son intensos, empeoran "
        "rápidamente o le preocupan, acuda a urgencias o llame al 911."),
    "contencion_1": (
        "Entiendo que esta situación es incómoda y lamento la molestia. Estoy aquí para ayudarle. ¿Quiere que "
        "lo intentemos de otra forma o prefiere que le comunique con una persona del consultorio?"),
    "contencion_2": (
        "Lamento mucho que la experiencia no haya sido la que esperaba. Para resolverlo mejor, puede comunicarse "
        "con una persona del consultorio al {contacto}."),
    "contencion_3": (
        "Entiendo su molestia y quiero que reciba la mejor atención. Por favor comuníquese al teléfono "
        "{telefono}. Aquí estaré si desea retomar la conversación más tarde."),
    "fallback": (
        "No estoy segura de haber entendido. Puedo ayudarle con información del consultorio, orientación sobre "
        "homeopatía, agendar una cita, consultar una cita registrada, recibir un documento o comunicarle con una "
        "persona. ¿Qué le gustaría hacer?"),
    "fallback_derivacion": (
        "Sigo sin entender su mensaje y no quiero hacerle perder tiempo. Puede escribirme de otra forma o "
        "comunicarse con una persona del consultorio al {contacto}."),
    "despedida": ("Gracias por escribir al Consultorio Integra Salud. Si necesita algo más, aquí estaré. "
                  "Que tenga un buen día."),
    "entrada_vacia": "No recibí ningún texto. Escriba su pregunta, por ejemplo: \"¿cuál es su horario?\"",
    # Avance 2: documentos
    "enviar_documento_pide": (
        "Con gusto. Puede enviarme una foto de su identificación, de una receta previa o de sus estudios de "
        "laboratorio con el botón para adjuntar imagen. Solo identifico el tipo de documento para tenerlo listo "
        "en su consulta: no leo ni interpreto su contenido. En esta versión de prueba use únicamente documentos ficticios."),
    "doc_identificacion": "Recibí una imagen que parece una identificación (confianza {conf}). La registré para su consulta. {faltan}",
    "doc_receta_previa": ("Recibí una imagen que parece una receta médica previa (confianza {conf}). El médico la revisará en la "
                          "consulta; yo no interpreto medicamentos ni indicaciones. {faltan}"),
    "doc_estudio_laboratorio": ("Recibí una imagen que parece un estudio de laboratorio (confianza {conf}). El médico lo revisará "
                                "en la consulta; no puedo interpretar valores ni resultados. {faltan}"),
    "doc_otro": ("La imagen no parece una identificación, una receta ni un estudio de laboratorio, así que no la registré. "
                 "Si es una foto de un síntoma o de una lesión, no puedo valorarla: le sugiero agendar una consulta o, si es "
                 "intenso, acudir a urgencias. ¿Quiere enviar otro documento?"),
    "doc_baja_confianza": ("No pude identificar con seguridad el tipo de documento (confianza {conf}). ¿Puede enviar otra foto "
                           "con buena luz, de frente y con el documento completo?"),
    # Proyecto final: compuerta de dominio, aclaraciones y calidad de imagen
    "fuera_dominio": (
        "Esa consulta no corresponde al Consultorio Integra Salud, así que no puedo ayudarle con ella. Puedo darle "
        "información del consultorio, orientarle sobre homeopatía, agendar o consultar una cita, recibir un "
        "documento o comunicarle con una persona. ¿Le ayudo con alguna de estas opciones?"),
    "aclarar": "Quiero asegurarme de entenderle bien. ¿Se refiere a {opcion_a} o a {opcion_b}?",
    "entrada_sin_sentido": ("No logré entender su mensaje. ¿Puede escribirlo con otras palabras? Por ejemplo: "
                            "\"¿cuál es su horario?\" o \"quiero agendar una cita\"."),
    "entrada_larga": ("Su mensaje es muy largo para procesarlo bien. ¿Puede escribirme su pregunta principal en una o dos "
                      "frases?"),
    "imagen_invalida": ("No pude abrir el archivo como imagen. Envíe una foto en formato JPG o PNG de menos de 5 MB."),
    "imagen_mala_calidad": ("La foto se ve {problema}, así que no puedo identificar el documento con seguridad. ¿Puede tomar "
                            "otra con buena luz, de frente y con el documento completo?"),
    "error_interno": ("Tuve un problema técnico al procesar su mensaje y no quiero darle una respuesta equivocada. "
                      "Intente de nuevo en un momento o comuníquese al {contacto}."),
}

# Descripción legible de cada intención para las preguntas de aclaración
DESCRIPCION_INTENCION = {
    "saludo": "iniciar la conversación",
    "consultar_informacion": "información del consultorio (horarios, costos, ubicación o documentos)",
    "orientacion_homeopatia": "cómo es la consulta de homeopatía",
    "agendar_cita": "agendar una cita nueva",
    "consultar_cita": "revisar una cita que ya tiene",
    "derivar_humano": "hablar con una persona, cancelar o cambiar una cita",
    "despedida": "terminar la conversación",
    "enviar_documento": "enviar la foto de un documento",
}
