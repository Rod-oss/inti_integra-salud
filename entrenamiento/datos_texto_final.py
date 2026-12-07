"""Datos textuales nuevos del proyecto final (frases sintéticas redactadas con apoyo de Claude y revisadas por el autor).

Diseño para evitar resultados optimistas en la detección fuera de dominio:

1. FUERA_DOMINIO_ENTRENAMIENTO usa un grupo de temas (A): bancos, restaurantes, viajes, clima, deportes,
   entretenimiento, tecnología, tareas escolares, pasaporte y licencias, compras en línea, transporte,
   conversación con el bot, cocina y veterinaria.
2. PRUEBA_FINAL_FUERA_DOMINIO usa temas distintos (B) que el modelo nunca ve: gasolina y autos, supermercado,
   pagos de servicios y cajeros, escuela, empleo, trámites fiscales y actas, dentista y otros médicos externos,
   gimnasio, estética, cine, paquetería y renta de vivienda. Varias frases imitan la forma de una consulta del
   consultorio ("¿cuánto cuesta...?", "quiero agendar una cita en...", "quiero enviar...").
3. PRUEBA_FINAL_DOMINIO trae mensajes del dominio con otro estilo y palabras poco frecuentes, para medir
   cuántos mensajes válidos rechaza la compuerta nueva.
4. PRUEBA_AMBIGUOS define, para mensajes ambiguos, el conjunto de resultados aceptables.

Corrección de datos (4 de diciembre): se retiraron de FUERA_DOMINIO_ENTRENAMIENTO cinco negativos que trataban un
tema que el consultorio sí atiende (pagar con tarjeta o transferencia, cancelar), porque enseñaban al detector a
rechazar preguntas válidas como "¿Aceptan tarjeta de crédito?". Solo cambió el entrenamiento.

Los tres conjuntos de prueba se congelaron el 4 de diciembre de 2026, antes de ajustar cualquier umbral.
Su huella SHA-256 se registra en evaluacion/resultados/huella_pruebas.json.
"""

FUERA_DOMINIO_ENTRENAMIENTO = {
    "banco": [
        "¿a qué hora abre el banco?", "¿el banco abre los sábados?", "quiero abrir una cuenta de ahorro",
        "¿cuál es el tipo de cambio hoy?", "¿cómo consulto mi saldo?",
        "quiero invertir en cetes", "necesito sacar un préstamo", "¿dónde está la sucursal bancaria más cercana?",
        "necesito mi estado de cuenta", "¿cuál es el teléfono del banco?",
    ],
    "restaurante": [
        "¿dónde venden pizza cerca?", "¿cuál es el teléfono de la pizzería?", "¿me recomiendas un restaurante?",
        "quiero reservar una mesa para cuatro", "¿tienen servicio a domicilio de tacos?", "¿a qué hora cierra la taquería?",
        "¿cuánto cuesta el menú del día?", "¿tienen menú vegetariano?", "pide una hamburguesa",
        "¿dónde hay una cafetería abierta?",
    ],
    "viajes": [
        "¿cuánto cuesta un vuelo a Cancún?", "quiero reservar un hotel en la playa", "¿cómo llego al aeropuerto?",
        "¿a qué hora sale el autobús a Puebla?", "necesito una maleta grande", "¿qué documentos necesito para viajar a Estados Unidos?",
        "¿cuánto cuesta el boleto de avión a Monterrey?", "busco vacaciones baratas", "¿qué lugares visito en Oaxaca?",
        "quiero cambiar la fecha de mi vuelo",
    ],
    "clima": [
        "¿va a hacer frío mañana?", "¿cuál es el pronóstico del clima?", "¿llueve el fin de semana?",
        "¿qué temperatura hace hoy?", "¿habrá tormenta en la tarde?", "¿hace calor en Mérida?",
        "¿necesito paraguas hoy?", "¿cuándo empieza la temporada de lluvias?",
    ],
    "deportes": [
        "¿quién ganó el partido?", "¿a qué hora juega el América?", "resultados de la liga mx",
        "¿dónde puedo ver la final?", "¿cuánto cuestan los boletos para el futbol?", "¿quién es el mejor jugador del mundo?",
        "¿cuándo empieza el mundial?", "marcador del juego de anoche",
    ],
    "entretenimiento": [
        "recomiéndame una serie", "ponme música", "¿qué película me recomiendas?", "¿quién canta esa canción?",
        "¿cuándo sale la nueva temporada?", "cuéntame un chiste", "escribe un poema", "¿qué hay en la tele hoy?",
        "quiero ver una película de terror", "¿dónde compro boletos para el concierto?",
    ],
    "tecnologia": [
        "quiero comprar un celular", "¿cómo configuro mi correo?", "mi computadora no prende", "¿cuál es la mejor laptop?",
        "¿cómo descargo una aplicación?", "olvidé la contraseña de mi facebook", "¿cómo hago una captura de pantalla?",
        "¿qué compañía de internet es mejor?", "mi wifi no funciona", "¿cómo cambio el idioma del teléfono?",
    ],
    "escolar": [
        "¿me ayudas con mi tarea de matemáticas?", "¿cuál es la capital de Francia?", "traduce esto al inglés",
        "¿cuánto es 15 por 8?", "explícame la segunda guerra mundial", "hazme un resumen de un libro",
        "¿qué es un sustantivo?", "¿cómo se resuelve una ecuación?",
    ],
    "tramites": [
        "¿cómo saco mi pasaporte?", "quiero agendar una cita para el pasaporte", "¿cuánto cuesta la licencia de conducir?",
        "¿dónde se tramita la licencia?", "¿qué documentos piden para el pasaporte?", "¿cuánto tarda en salir el pasaporte?",
        "¿cómo renuevo mi licencia de manejo?", "necesito cita en la oficina de pasaportes",
    ],
    "compras": [
        "¿dónde está mi pedido de Amazon?", "quiero devolver un producto", "¿cuánto cuesta el envío gratis?",
        "busco zapatos tenis baratos", "¿tienen esta blusa en talla mediana?", "¿cuándo es el buen fin?",
        "quiero comprar un regalo para mi mamá", "¿tienen rebajas en ropa?",
    ],
    "transporte": [
        "pídeme un uber", "¿cuánto cuesta el metro?", "¿a qué hora pasa el camión?", "¿cómo llego al centro en transporte público?",
        "¿dónde hay un taxi?", "¿cuánto cobra un taxi al aeropuerto?", "¿hay tráfico en periférico?",
        "¿dónde puedo estacionar mi coche en el centro?",
    ],
    "conversacion": [
        "¿qué opinas de la inteligencia artificial?", "¿me prestas dinero?", "¿qué día es hoy?", "¿cuántos años tienes?",
        "¿tienes novio?", "¿cuál es tu color favorito?", "¿eres de verdad inteligente?", "jajaja", "asdfgh",
        "cuéntame algo interesante", "¿quién te creó?", "aburrido", "¿cuándo es el siguiente puente?",
        "resultados de la lotería", "¿qué hora es en España?",
    ],
    "cocina": [
        "¿cómo hago pastel de chocolate?", "receta de pozole", "¿cuánto tiempo se cuece el arroz?",
        "¿cómo preparo agua de horchata?", "¿qué cocino hoy?", "ingredientes para enchiladas suizas",
        "¿cómo hago tortillas de harina?", "dame una receta de galletas",
    ],
    "veterinaria": [
        "mi perro está enfermo, ¿atienden mascotas?", "¿cuánto cuesta la consulta del veterinario?",
        "quiero agendar cita para vacunar a mi gato", "¿dónde hay una veterinaria abierta?",
        "¿venden croquetas?", "mi gato no quiere comer",
    ],
}

PRUEBA_FINAL_FUERA_DOMINIO = {
    "autos": [
        "¿cuánto cuesta la gasolina hoy?", "¿a qué hora abre el taller mecánico?", "necesito cambiar el aceite del coche",
        "¿dónde verifico mi carro?", "¿cuánto cobran por una afinación?", "se me ponchó una llanta",
        "quiero agendar cita para el servicio del auto",
    ],
    "supermercado": [
        "¿a qué hora cierra el súper?", "¿tienen leche deslactosada?", "¿cuánto cuesta el kilo de tortilla?",
        "¿el Oxxo acepta transferencias?", "¿dónde queda la tienda de la esquina?", "lista del súper para la semana",
        "¿hay ofertas en frutas y verduras?",
    ],
    "servicios_pagos": [
        "¿dónde pago el recibo de la luz?", "¿hay un cajero automático por aquí?", "¿cuánto debo de agua?",
        "quiero pagar mi internet", "¿a qué hora abre la oficina de la CFE?", "¿cómo domicilio el pago del gas?",
        "¿puedo pagar el predial con tarjeta?",
    ],
    "escuela": [
        "¿cuándo son las inscripciones de la secundaria?", "¿cuánto cuesta la colegiatura?", "¿a qué hora salen los niños de la escuela?",
        "¿qué útiles piden para primero de primaria?", "quiero inscribirme a la universidad", "¿dónde consigo mi certificado de preparatoria?",
        "¿hay clases el lunes?",
    ],
    "empleo": [
        "busco trabajo de medio tiempo", "¿están contratando personal?", "quiero mandar mi currículum",
        "¿cuánto pagan de sueldo?", "¿dónde hay vacantes de chofer?", "necesito una carta de recomendación laboral",
        "¿cómo me doy de alta en el seguro como trabajador independiente?",
    ],
    "fiscal_actas": [
        "quiero agendar una cita en el SAT", "¿cómo saco mi RFC?", "¿dónde imprimo mi acta de nacimiento?",
        "¿cuándo es la declaración anual?", "¿cuánto cuesta una copia certificada del acta?", "necesito mi constancia de situación fiscal",
        "¿cómo facturo una compra?",
    ],
    "otros_medicos": [
        "¿a qué hora abre el dentista de la esquina?", "¿cuánto cuesta una limpieza dental?", "necesito un oculista",
        "¿dónde hay un laboratorio para hacerme análisis?", "¿la farmacia de enfrente está abierta?", "¿cuánto cobra el psicólogo?",
        "busco un pediatra que atienda los domingos",
    ],
    "gimnasio_estetica": [
        "¿cuánto cuesta la mensualidad del gimnasio?", "¿a qué hora abre el gym?", "quiero agendar un corte de cabello",
        "¿hacen manicure?", "¿cuánto cuesta un tinte?", "¿dan clases de yoga?", "quiero apartar lugar en la clase de spinning",
    ],
    "cine": [
        "¿a qué hora es la función de la película?", "¿cuánto cuestan las palomitas?", "¿qué películas hay en cartelera?",
        "quiero dos boletos para el cine", "¿el cine tiene sala 3D?", "¿hay descuento para estudiantes en el cine?",
    ],
    "paqueteria": [
        "quiero enviar un paquete a Monterrey", "¿cuánto cuesta mandar una caja por paquetería?", "¿dónde rastreo mi envío?",
        "te mando la guía de mi paquete", "¿la paquetería abre los domingos?", "mi paquete no ha llegado",
        "quiero mandar una carta certificada",
    ],
    "vivienda": [
        "busco departamento en renta", "¿cuánto cuesta la renta de un cuarto?", "¿dónde hay casas en venta?",
        "quiero agendar una visita al departamento", "¿piden aval para rentar?", "¿el depa tiene estacionamiento?",
    ],
    "miscelaneos": [
        "¿cuál es el número de los bomberos para quitar un panal?", "¿qué santo es hoy?", "dime un trabalenguas",
        "¿cómo se dice gracias en francés?", "jsjsjsjs", "kkkk", "ok google",
        "¿cuántos kilómetros hay de aquí a Querétaro?", "¿dónde puedo tirar cascajo?",
    ],
}

# Mensajes del dominio en otro estilo, con palabras poco frecuentes; se usan solo para evaluar falsos rechazos
PRUEBA_FINAL_DOMINIO = {
    "saludo": ["buenas, ¿quién me atiende?", "hola qué tal, buen día", "buenas noches inti", "hola, ¿me puede atender?",
               "qué tal, ¿está abierto el chat?", "buen día, una consulta"],
    "consultar_informacion": [
        ("¿tienen terminal para pagar con tarjeta?", "metodos_pago"), ("¿hasta qué hora dan consulta los sábados?", "horarios"),
        ("¿cuánto cuesta una consulta de seguimiento de homeopatía?", "costos"), ("¿me pasan la dirección exacta del consultorio?", "ubicacion"),
        ("¿qué tengo que presentar para mi primera consulta?", "documentos"), ("¿me dan su número de whatsapp?", "contacto"),
        ("¿el consultorio da certificados médicos para el trabajo?", "servicios"), ("¿abren en días festivos?", "horarios"),
    ],
    "orientacion_homeopatia": ["¿cómo es una consulta con el homeópata?", "¿qué diferencia hay entre el homeópata y el médico general?",
                               "quiero saber de qué se trata la homeopatía", "¿la consulta homeopática cuánto dura?",
                               "¿qué me preguntan en homeopatía?", "explíqueme la homeopatía por favor"],
    "agendar_cita": ["¿me pueden dar cita para el miércoles?", "quiero consulta para mi suegra", "aparte una cita de seguimiento porfa",
                     "necesito que me agenden con el doctor", "¿hay lugar mañana en la mañana?", "cita para certificado médico el viernes"],
    "consultar_cita": ["¿a qué hora quedó mi consulta?", "no me acuerdo cuándo es mi cita", "¿sigue en pie mi cita del jueves?",
                       "quiero revisar mi reservación", "¿me confirman mi cita?", "¿qué día me agendaron?"],
    "derivar_humano": ["¿puedo hablar con la recepcionista?", "quiero que me llame alguien del consultorio",
                       "necesito cambiar mi cita a otra fecha", "cancelen mi consulta por favor",
                       "prefiero que me atienda una persona", "¿me comunica con el doctor?"],
    "despedida": ["listo, muchas gracias", "gracias, que esté bien", "es todo, gracias inti", "perfecto, hasta luego",
                  "muy amable, adiós", "ya quedó, gracias"],
    "enviar_documento": ["les mando foto de mi credencial", "¿puedo mandar mis resultados de laboratorio?", "aquí va la receta del otro médico",
                         "quiero adjuntar mis estudios de sangre", "¿por aquí envío mi INE?", "le paso foto de mis análisis"],
}

# Mensajes ambiguos: cualquiera de los resultados listados se considera aceptable.
# "aclarar" significa que Inti pregunta cuál de dos opciones quiso decir el paciente.
PRUEBA_AMBIGUOS = [
    ("¿cuánto cuesta la homeopatía?", {"consultar_informacion", "aclarar"}),
    ("¿cuánto dura y cuánto cuesta la consulta de homeopatía?", {"consultar_informacion", "orientacion_homeopatia", "aclarar"}),
    ("mi cita", {"consultar_cita", "aclarar"}),
    ("cita", {"agendar_cita", "consultar_cita", "aclarar"}),
    ("quiero ver lo de mi cita", {"consultar_cita", "derivar_humano", "aclarar"}),
    ("mis estudios", {"enviar_documento", "consultar_informacion", "aclarar"}),
    ("¿llevo mis estudios o se los mando?", {"enviar_documento", "consultar_informacion", "aclarar"}),
    ("información", {"consultar_informacion", "aclarar"}),
    ("homeopatía", {"orientacion_homeopatia", "consultar_informacion", "aclarar"}),
    ("¿el doctor atiende el sábado?", {"consultar_informacion", "agendar_cita", "aclarar"}),
    ("¿tienen espacio hoy?", {"agendar_cita", "aclarar"}),
    ("quiero ir con el doctor", {"agendar_cita", "aclarar"}),
    ("necesito una receta", {"agendar_cita", "derivar_humano", "aclarar", "fallback"}),
    ("¿me pueden llamar?", {"derivar_humano", "aclarar"}),
    ("certificado médico", {"consultar_informacion", "agendar_cita", "aclarar"}),
    ("¿y el precio?", {"consultar_informacion", "aclarar"}),
    ("la de mi mamá", {"consultar_cita", "agendar_cita", "aclarar", "fallback"}),
    ("ok", {"despedida", "aclarar", "fallback"}),
    ("sí", {"aclarar", "fallback", "saludo"}),
    ("no", {"aclarar", "fallback", "despedida"}),
]
