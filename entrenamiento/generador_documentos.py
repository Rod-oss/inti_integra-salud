# Generador de documentos sintéticos con datos ficticios para el clasificador visual de Inti.
# Ningún documento imita el diseño de una institución real: todos llevan la marca "DATOS FICTICIOS".
import os, random, math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import matplotlib

FUENTES_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
# Fuentes de entrenamiento y validación; la fuente de prueba se reserva para medir generalización
FUENTES = {
    "entrenamiento": [("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
                      ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf"),
                      ("DejaVuSansMono.ttf", "DejaVuSansMono-Bold.ttf")],
    "prueba": [("STIXGeneral.ttf", "STIXGeneralBol.ttf")],
}

NOMBRES = ["María", "José", "Guadalupe", "Juan", "Ana", "Luis", "Rosa", "Carlos", "Laura", "Jorge",
           "Patricia", "Miguel", "Elena", "Fernando", "Sofía", "Ricardo", "Teresa", "Alejandro", "Lucía", "Andrés"]
APELLIDOS = ["Hernández", "García", "Martínez", "López", "González", "Pérez", "Rodríguez", "Sánchez",
             "Ramírez", "Cruz", "Flores", "Gómez", "Morales", "Vázquez", "Reyes", "Jiménez", "Torres", "Ruiz"]
CALLES = ["Av. Ejemplo", "Calle Prueba", "Calle Ficticia", "Av. Modelo", "Privada Muestra", "Calle Demostración"]
COLORES = [(46, 94, 78), (30, 70, 120), (120, 40, 40), (90, 60, 120), (40, 100, 110), (150, 90, 40), (60, 60, 60)]
ANALITOS = [("Glucosa", "mg/dL", (70, 99)), ("Urea", "mg/dL", (15, 45)), ("Creatinina", "mg/dL", (0.6, 1.2)),
            ("Colesterol total", "mg/dL", (120, 200)), ("Triglicéridos", "mg/dL", (50, 150)),
            ("Ácido úrico", "mg/dL", (3.5, 7.2)), ("Hemoglobina", "g/dL", (12, 17)), ("Hematocrito", "%", (36, 50)),
            ("Leucocitos", "10^3/µL", (4.5, 11)), ("Plaquetas", "10^3/µL", (150, 400)), ("TSH", "µUI/mL", (0.4, 4.0)),
            ("Colesterol HDL", "mg/dL", (40, 60)), ("Colesterol LDL", "mg/dL", (60, 130))]
SECCIONES_LAB = ["QUÍMICA SANGUÍNEA", "BIOMETRÍA HEMÁTICA", "PERFIL DE LÍPIDOS", "PERFIL TIROIDEO", "EXAMEN GENERAL"]
PLATILLOS = ["Sopa del día", "Enchiladas verdes", "Tacos de guisado", "Ensalada de la casa", "Pescado empapelado",
             "Chilaquiles rojos", "Agua de jamaica", "Café de olla", "Flan napolitano", "Arroz con leche"]
PRODUCTOS = ["Papel bond", "Bolígrafos", "Cuaderno", "Leche 1 L", "Pan de caja", "Detergente", "Jabón",
             "Refresco", "Galletas", "Pilas AA", "Cable USB", "Tornillos", "Pintura 1 L"]


def fuente(nombre, tam):
    return ImageFont.truetype(os.path.join(FUENTES_DIR, nombre), tam)


def nombre_ficticio(rng):
    return f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)} {rng.choice(APELLIDOS)}"


def lienzo(ancho, alto, rng):
    papel = tuple(int(c) for c in np.array([250, 248, 240]) - rng.integers(0, 12, 3))
    return Image.new("RGB", (ancho, alto), papel)


def marca_ficticia(img, f_regular, rng):
    # Marca de agua diagonal presente en todos los documentos sintéticos de todas las clases
    capa = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    tam = max(14, img.size[0] // 18)
    d.text((img.size[0] * 0.18, img.size[1] * 0.45), "DATOS FICTICIOS", fill=(150, 150, 150, 70), font=fuente(f_regular, tam))
    capa = capa.rotate(rng.uniform(15, 35), center=(img.size[0] / 2, img.size[1] / 2))
    return Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")


def firma(d, x, y, ancho, rng, color=(30, 30, 80)):
    puntos = [(x + i * ancho / 12, y + rng.normal(0, 6)) for i in range(13)]
    d.line(puntos, fill=color, width=2)
    d.line([(x, y + 14), (x + ancho, y + 14)], fill=(80, 80, 80), width=1)


def doc_identificacion(rng, fuentes):
    fr, fb = fuentes
    w, h = 640, 404
    img = lienzo(w, h, rng); d = ImageDraw.Draw(img)
    color = COLORES[rng.integers(len(COLORES))]
    alto_banda = int(rng.integers(55, 80))
    d.rectangle([0, 0, w, alto_banda], fill=color)
    titulo = rng.choice(["IDENTIFICACIÓN DE PRUEBA", "CREDENCIAL FICTICIA", "DOCUMENTO DE IDENTIDAD DE PRUEBA"])
    d.text((20, alto_banda / 2 - 12), titulo, fill="white", font=fuente(fb, 24))
    # Fotografía de silueta genérica (sin rostros reales)
    fx, fy = (20, alto_banda + 20) if rng.random() < 0.7 else (w - 170, alto_banda + 20)
    d.rectangle([fx, fy, fx + 140, fy + 175], fill=(205, 210, 215), outline=(120, 120, 120))
    d.ellipse([fx + 42, fy + 25, fx + 98, fy + 85], fill=(150, 155, 165))
    d.pieslice([fx + 15, fy + 95, fx + 125, fy + 215], 180, 360, fill=(150, 155, 165))
    tx = fx + 165 if fx < 100 else 25
    y = alto_banda + 20
    campos = [("NOMBRE", nombre_ficticio(rng).upper()),
              ("DOMICILIO", f"{rng.choice(CALLES).upper()} {rng.integers(1, 999)}"),
              ("CLAVE DE PRUEBA", "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"), 12))),
              ("VIGENCIA", f"20{rng.integers(26, 36)}")]
    for etiqueta, valor in campos:
        d.text((tx, y), etiqueta, fill=(110, 110, 110), font=fuente(fr, 13)); y += 17
        d.text((tx, y), valor, fill=(20, 20, 20), font=fuente(fb, 18)); y += 32
    firma(d, tx, h - 55, 180, rng)
    if rng.random() < 0.6:  # código de barras genérico
        bx = w - 230
        for i in range(60):
            if rng.random() < 0.6:
                d.rectangle([bx + i * 3, h - 50, bx + i * 3 + 1, h - 15], fill=(20, 20, 20))
    return marca_ficticia(img, fr, rng)


def encabezado_medico(d, w, rng, fr, fb, color):
    doctor = ("Dra. " if rng.random() < 0.5 else "Dr. ") + nombre_ficticio(rng)
    d.text((40, 30), doctor, fill=color, font=fuente(fb, 30))
    d.text((40, 70), rng.choice(["Médico cirujano", "Medicina general", "Médico familiar"]), fill=(60, 60, 60), font=fuente(fr, 18))
    d.text((40, 95), f"Cédula profesional {rng.integers(1000000, 9999999)} (ficticia)", fill=(60, 60, 60), font=fuente(fr, 16))
    d.line([(40, 125), (w - 40, 125)], fill=color, width=3)


def doc_receta(rng, fuentes):
    fr, fb = fuentes
    w, h = (620, 800) if rng.random() < 0.6 else (800, 560)
    img = lienzo(w, h, rng); d = ImageDraw.Draw(img)
    color = COLORES[rng.integers(len(COLORES))]
    encabezado_medico(d, w, rng, fr, fb, color)
    d.text((40, 140), f"Paciente: {nombre_ficticio(rng)}", fill=(30, 30, 30), font=fuente(fr, 18))
    d.text((w - 230, 140), f"Fecha: {rng.integers(1, 28):02d}/{rng.integers(1, 12):02d}/2026", fill=(30, 30, 30), font=fuente(fr, 18))
    if rng.random() < 0.7:
        d.text((40, 168), f"Edad: {rng.integers(18, 85)} años   Peso: {rng.integers(50, 95)} kg", fill=(30, 30, 30), font=fuente(fr, 16))
    d.text((40, 200), "Rx", fill=color, font=fuente(fb, 48))
    y = 270
    for i in range(int(rng.integers(2, 5))):
        letra = "ABCDEFG"[i]
        d.text((70, y), f"{i + 1}. Medicamento de prueba {letra} {rng.choice([5, 10, 50, 100, 250, 500])} mg", fill=(25, 25, 60), font=fuente(fr, 18))
        d.text((95, y + 24), "Indicación de ejemplo, según criterio médico.", fill=(70, 70, 70), font=fuente(fr, 15))
        y += 62
        if y > h - 140: break
    firma(d, w - 260, h - 110, 200, rng)
    d.text((w - 250, h - 85), "Firma del médico", fill=(90, 90, 90), font=fuente(fr, 14))
    d.text((40, h - 45), f"{rng.choice(CALLES)} {rng.integers(1, 999)}, consultorio de ejemplo", fill=(90, 90, 90), font=fuente(fr, 14))
    return marca_ficticia(img, fr, rng)


def doc_laboratorio(rng, fuentes):
    fr, fb = fuentes
    w, h = 620, 820
    img = lienzo(w, h, rng); d = ImageDraw.Draw(img)
    color = COLORES[rng.integers(len(COLORES))]
    d.rectangle([0, 0, w, 90], fill=color)
    d.text((30, 18), rng.choice(["Laboratorio de análisis clínicos", "Laboratorio clínico de prueba", "Análisis clínicos ejemplo"]),
           fill="white", font=fuente(fb, 26))
    d.text((30, 55), "Resultados de laboratorio (ficticio)", fill="white", font=fuente(fr, 16))
    d.text((30, 105), f"Paciente: {nombre_ficticio(rng)}", fill=(30, 30, 30), font=fuente(fr, 16))
    d.text((30, 128), f"Folio: {rng.integers(100000, 999999)}    Fecha de toma: {rng.integers(1, 28):02d}/{rng.integers(1, 12):02d}/2026",
           fill=(30, 30, 30), font=fuente(fr, 15))
    y = 165
    for _ in range(int(rng.integers(1, 3))):
        d.text((30, y), rng.choice(SECCIONES_LAB), fill=color, font=fuente(fb, 17)); y += 28
        cols = [30, 215, 315, 440]
        for x, t in zip(cols, ["Estudio", "Resultado", "Unidades", "Referencia"]):
            d.text((x, y), t, fill=(60, 60, 60), font=fuente(fb, 14))
        y += 20; d.line([(30, y), (w - 30, y)], fill=(120, 120, 120), width=1); y += 6
        idx = rng.choice(len(ANALITOS), int(rng.integers(5, 9)), replace=False)
        for k in idx:
            nombre, unidad, (lo, hi) = ANALITOS[k]
            valor = rng.uniform(lo * 0.8, hi * 1.2)
            texto_valor = f"{valor:.1f}" if hi < 20 else f"{valor:.0f}"
            for x, t in zip(cols, [nombre, texto_valor, unidad, f"{lo} a {hi}"]):
                d.text((x, y), t, fill=(25, 25, 25), font=fuente(fr, 14))
            y += 22
            if rng.random() < 0.5: d.line([(30, y - 2), (w - 30, y - 2)], fill=(225, 225, 225), width=1)
        y += 20
        if y > h - 200: break
    d.text((30, h - 70), "Responsable sanitario: Q.F.B. " + nombre_ficticio(rng) + " (ficticio)", fill=(80, 80, 80), font=fuente(fr, 13))
    firma(d, w - 230, h - 120, 180, rng)
    return marca_ficticia(img, fr, rng)


def doc_distractor(rng, fuentes):
    # Documentos ajenos al consultorio, generados con el mismo motor para evitar atajos de estilo
    fr, fb = fuentes
    tipo = rng.choice(["ticket", "carta", "menu", "factura"])
    if tipo == "ticket":
        w, h = 360, 760
        img = lienzo(w, h, rng); d = ImageDraw.Draw(img)
        d.text((40, 30), rng.choice(["TIENDA DE EJEMPLO", "SUPER MUESTRA", "PAPELERÍA PRUEBA"]), fill=(20, 20, 20), font=fuente(fb, 22))
        d.text((40, 65), f"Ticket {rng.integers(1000, 9999)}  Caja {rng.integers(1, 9)}", fill=(40, 40, 40), font=fuente(fr, 15))
        y, total = 110, 0
        for _ in range(int(rng.integers(5, 14))):
            p = rng.uniform(10, 250); total += p
            d.text((30, y), rng.choice(PRODUCTOS), fill=(30, 30, 30), font=fuente(fr, 15))
            d.text((260, y), f"${p:,.2f}", fill=(30, 30, 30), font=fuente(fr, 15)); y += 26
        d.text((30, y + 15), f"TOTAL  ${total:,.2f}", fill=(10, 10, 10), font=fuente(fb, 20))
        d.text((30, y + 55), "Gracias por su compra", fill=(40, 40, 40), font=fuente(fr, 15))
    elif tipo == "carta":
        w, h = 620, 800
        img = lienzo(w, h, rng); d = ImageDraw.Draw(img)
        d.text((40, 40), f"Ciudad de ejemplo, {rng.integers(1, 28)} de noviembre de 2026", fill=(30, 30, 30), font=fuente(fr, 16))
        d.text((40, 90), f"Estimado(a) {nombre_ficticio(rng)}:", fill=(30, 30, 30), font=fuente(fb, 18))
        palabras = "por medio de la presente le informamos que la reunión vecinal se llevará a cabo en el salón comunitario y le pedimos confirmar su asistencia con anticipación".split()
        y = 140
        for _ in range(int(rng.integers(10, 18))):
            linea = " ".join(rng.choice(palabras, int(rng.integers(6, 10))))
            d.text((40, y), linea.capitalize(), fill=(40, 40, 40), font=fuente(fr, 16)); y += 28
        d.text((40, y + 30), "Atentamente,", fill=(30, 30, 30), font=fuente(fr, 16))
        firma(d, 40, y + 80, 180, rng)
    elif tipo == "menu":
        w, h = 620, 800
        img = lienzo(w, h, rng); d = ImageDraw.Draw(img)
        color = COLORES[rng.integers(len(COLORES))]
        d.text((150, 40), rng.choice(["MENÚ DEL DÍA", "CARTA DE EJEMPLO", "COCINA MUESTRA"]), fill=color, font=fuente(fb, 34))
        y = 140
        for p in rng.choice(PLATILLOS, int(rng.integers(6, 10)), replace=False):
            d.text((60, y), p, fill=(30, 30, 30), font=fuente(fr, 20))
            d.text((470, y), f"${rng.integers(30, 220)}", fill=(30, 30, 30), font=fuente(fb, 20)); y += 55
    else:
        w, h = 800, 620
        img = lienzo(w, h, rng); d = ImageDraw.Draw(img)
        d.text((40, 30), "COMPROBANTE DE VENTA DE EJEMPLO", fill=(20, 20, 20), font=fuente(fb, 24))
        d.text((40, 70), f"Cliente: {nombre_ficticio(rng)}", fill=(40, 40, 40), font=fuente(fr, 16))
        y = 120
        for x, t in zip([40, 400, 520, 640], ["Concepto", "Cant.", "Precio", "Importe"]):
            d.text((x, y), t, fill=(20, 20, 20), font=fuente(fb, 16))
        y += 30
        for _ in range(int(rng.integers(4, 10))):
            c, p = int(rng.integers(1, 6)), rng.uniform(20, 900)
            for x, t in zip([40, 400, 520, 640], [rng.choice(PRODUCTOS), str(c), f"{p:,.2f}", f"{c * p:,.2f}"]):
                d.text((x, y), t, fill=(40, 40, 40), font=fuente(fr, 15))
            y += 28
    return marca_ficticia(img, fr, rng)


GENERADORES = {"identificacion": doc_identificacion, "receta_previa": doc_receta,
               "estudio_laboratorio": doc_laboratorio, "otro": doc_distractor}


def _coef_perspectiva(origen, destino):
    m = []
    for (x, y), (u, v) in zip(destino, origen):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    return np.linalg.solve(np.array(m, float), np.array(origen, float).reshape(8))


def fondo(tam, rng):
    base = np.array(rng.choice([[120, 90, 60], [180, 170, 150], [90, 90, 95], [200, 200, 205], [60, 70, 80], [150, 120, 100]]), float)
    ruido = rng.normal(0, 12, (tam, tam, 1)) + np.linspace(-25, 25, tam)[None, :, None] * rng.uniform(-1, 1)
    return Image.fromarray(np.clip(base + ruido, 0, 255).astype(np.uint8))


def fotografiar(doc, rng, tam=448, sobre_fondo=True):
    # Simula una foto tomada con celular: fondo, perspectiva, rotación, iluminación, desenfoque, ruido y compresión
    escala = rng.uniform(0.72, 0.92) * tam / max(doc.size)
    doc = doc.resize((max(1, int(doc.size[0] * escala)), max(1, int(doc.size[1] * escala))))
    w, h = doc.size
    j = 0.06
    destino = [(rng.uniform(0, j) * w, rng.uniform(0, j) * h), (w - rng.uniform(0, j) * w, rng.uniform(0, j) * h),
               (w - rng.uniform(0, j) * w, h - rng.uniform(0, j) * h), (rng.uniform(0, j) * w, h - rng.uniform(0, j) * h)]
    coef = _coef_perspectiva([(0, 0), (w, 0), (w, h), (0, h)], destino)
    mascara = Image.new("L", (w, h), 255).transform((w, h), Image.PERSPECTIVE, coef, Image.BILINEAR)
    doc = doc.transform((w, h), Image.PERSPECTIVE, coef, Image.BILINEAR)
    angulo = rng.uniform(-7, 7)
    doc = doc.rotate(angulo, expand=True, resample=Image.BILINEAR)
    mascara = mascara.rotate(angulo, expand=True)
    lienzo_final = fondo(tam, rng) if sobre_fondo else Image.new("RGB", (tam, tam), (255, 255, 255))
    x = int(rng.uniform(0, max(1, tam - doc.size[0]))); y = int(rng.uniform(0, max(1, tam - doc.size[1])))
    lienzo_final.paste(doc, (x, y), mascara)
    arr = np.asarray(lienzo_final).astype(float)
    gradiente = np.linspace(rng.uniform(0.75, 1.0), rng.uniform(0.95, 1.12), tam)
    arr = arr * (gradiente[None, :, None] if rng.random() < 0.5 else gradiente[:, None, None])
    arr = arr + rng.normal(0, rng.uniform(0, 7), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.1)))
    return img
