"""Conjunto de prueba visual realista, generado con un procedimiento independiente del de entrenamiento.

Diferencias con el generador del Avance 2:
1. Plantillas nuevas: recetas con membrete y cuerpo manuscrito, estudios con otro diseño de tabla y credenciales
   con fondo de seguridad, formato vertical o franja de lectura. Tipografías que el modelo nunca vio (Google Fonts).
2. Fotografía simulada con condiciones que el entrenamiento no cubre: formato vertical de celular (3:4), fondos
   tomados de fotografías reales, sombra de la mano o del teléfono, dedo sobre el documento, papel curvo, reflejo,
   desenfoque de movimiento, documento cortado, poca luz con luz cálida y foto de una pantalla con moiré.
3. Clase otro con fotografías reales que el modelo no vio (notas manuscritas, sudoku impreso, texto, escenas y
   arte de las muestras de OpenCV, 20 recibos SROIE no usados) y objetos cercanos al dominio: lista del súper
   manuscrita, caja de medicamento, tarjeta de presentación, calendario y captura de un chat.

Limitación declarada: las tres clases de documento siguen siendo sintéticas; esta prueba mide robustez ante un
cambio de dominio, no desempeño con fotografías tomadas por pacientes.

Uso:  python -m evaluacion.prueba_visual_realista   (genera datos/vision/realista y su manifiesto)
"""
import hashlib
import json
import math
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(RAIZ, "datos", "vision", "recursos_realistas")
SALIDA = os.path.join(RAIZ, "datos", "vision", "realista")
F = lambda n, t: ImageFont.truetype(os.path.join(REC, "fuentes", n), t)
IMPRESAS = ["Lato-Regular.ttf", "Roboto.ttf", "SourceSerif4.ttf", "IBMPlexMono-Regular.ttf"]
NEGRITAS = ["Lato-Bold.ttf", "Oswald.ttf"]
MANUSCRITAS = ["Caveat.ttf", "Kalam-Regular.ttf", "IndieFlower-Regular.ttf"]

CONDICIONES = ["normal", "sombra", "oclusion", "papel_curvo", "reflejo", "movimiento", "parcial",
               "poca_luz_calida", "angulo_fuerte", "pantalla"]
FONDOS = ["aloeL.jpg", "aloeR.jpg", "rubberwhale1.png", "rubberwhale2.png", "basketball2.png", "right01.jpg", "graf3.png"]
OTRO_FOTOS = {"validacion": ["notes.png", "pic3.png", "left01.jpg"],
              "prueba": ["sudoku.png", "imageTextN.png", "starry_night.jpg", "Blender_Suzanne1.jpg", "ela_original.jpg",
                         "basketball1.png"]}
NOMBRES = ["Ximena Ortega", "Raúl Domínguez", "Itzel Navarro", "Octavio Salinas", "Brenda Aguilar", "Emilio Castañeda",
           "Paola Medina", "Gerardo Ibarra", "Renata Quiroz", "Arturo Villalobos"]


def nombre(rng):
    return rng.choice(NOMBRES) + " (ficticio)"


def papel(w, h, rng, color=None):
    c = np.array(color or [252, 251, 246], float) - rng.integers(0, 10, 3)
    ruido = rng.normal(0, 2.5, (h, w, 1))
    return Image.fromarray(np.clip(c + ruido, 0, 255).astype(np.uint8))


def manuscrito(d, xy, texto, rng, tam=30, color=(25, 35, 120)):
    x, y = xy
    for palabra in texto.split():
        f = F(rng.choice(MANUSCRITAS), int(tam * rng.uniform(0.9, 1.1)))
        d.text((x, y + rng.normal(0, 2)), palabra, fill=color, font=f)
        x += d.textlength(palabra + " ", font=f)


def receta(rng):
    w, h = (850, 1100) if rng.random() < 0.6 else (1100, 850)
    img = papel(w, h, rng); d = ImageDraw.Draw(img)
    color = tuple(int(c) for c in rng.choice([[20, 90, 140], [110, 30, 60], [30, 110, 80], [60, 60, 60]]))
    d.ellipse([50, 45, 140, 135], outline=color, width=5); d.line([95, 60, 95, 120], fill=color, width=5); d.line([65, 90, 125, 90], fill=color, width=5)
    fb = F(rng.choice(NEGRITAS), 38)
    d.text((165, 45), ("Dra. " if rng.random() < .5 else "Dr. ") + nombre(rng), fill=color, font=fb)
    d.text((165, 98), rng.choice(["Medicina familiar", "Médico general", "Medicina interna"]) + "  ·  Ced. Prof. 0000000 (ficticia)",
           fill=(70, 70, 70), font=F(rng.choice(IMPRESAS), 20))
    d.rectangle([0, 150, w, 156], fill=color)
    fi = F(rng.choice(IMPRESAS), 22)
    for i, et in enumerate(["Nombre:", "Edad:", "Fecha:"]):
        x = 60 + i * (w - 120) // 3
        d.text((x, 180), et, fill=(60, 60, 60), font=fi)
        manuscrito(d, (x + 85, 168), rng.choice(["Pedro P.", "Ana L.", "J. Ruiz", "34 años", "12/11/26", "58"]), rng, 30)
    y = 270
    if rng.random() < 0.7:
        d.text((60, y - 20), "Rx", fill=color, font=F(NEGRITAS[0], 54)); y += 60
    for i in range(int(rng.integers(2, 5))):
        manuscrito(d, (90, y), f"{i + 1}. Medicamento de prueba {'ABCDE'[i]} tab {rng.choice([5, 10, 20, 500])} mg", rng, 34)
        manuscrito(d, (120, y + 44), rng.choice(["tomar 1 c/ 8 h por 5 días", "1 diaria en la mañana", "según indicación"]), rng, 28)
        y += 110
        if y > h - 230: break
    manuscrito(d, (w - 330, h - 210), "~firma~", rng, 44)
    d.line([w - 360, h - 150, w - 80, h - 150], fill=(90, 90, 90), width=2)
    d.rectangle([0, h - 80, w, h], fill=color)
    d.text((40, h - 60), "Calle Inventada 45, Col. Muestra  ·  Tel. 00 0000 0000  ·  DATOS FICTICIOS", fill="white", font=F(IMPRESAS[0], 20))
    return img


def estudio(rng):
    w, h = 900, 1200
    img = papel(w, h, rng, [255, 255, 255]); d = ImageDraw.Draw(img)
    color = tuple(int(c) for c in rng.choice([[0, 82, 155], [170, 20, 40], [0, 120, 110], [90, 40, 140]]))
    d.text((50, 40), rng.choice(["LABORATORIOS DEMO", "ANÁLISIS CLÍNICOS MUESTRA", "DIAGNÓSTICO EJEMPLO"]), fill=color, font=F(NEGRITAS[1], 44))
    d.text((52, 100), "Laboratorio ficticio con fines académicos", fill=(90, 90, 90), font=F(IMPRESAS[0], 18))
    for i in range(5):
        d.rectangle([w - 160 + i * 22, 45, w - 145 + i * 22, 110], fill=color)
    d.rectangle([45, 145, w - 45, 245], outline=(160, 160, 160), width=2)
    fi = F(rng.choice(IMPRESAS), 19)
    d.text((60, 160), f"Paciente: {nombre(rng)}", fill=(20, 20, 20), font=fi)
    d.text((60, 192), f"Orden: {rng.integers(10**6, 10**7)}   Sexo: {rng.choice(['F', 'M'])}   Edad: {rng.integers(18, 80)}", fill=(20, 20, 20), font=fi)
    d.text((60, 222), f"Médico: {nombre(rng)}", fill=(20, 20, 20), font=fi)
    y = 275
    analitos = [("GLUCOSA", "mg/dL", "70 - 100"), ("COLESTEROL", "mg/dL", "< 200"), ("TRIGLICÉRIDOS", "mg/dL", "< 150"),
                ("HEMOGLOBINA", "g/dL", "12 - 16"), ("LEUCOCITOS", "x10^3/uL", "4.5 - 11"), ("PLAQUETAS", "x10^3/uL", "150 - 450"),
                ("CREATININA", "mg/dL", "0.6 - 1.2"), ("ÁCIDO ÚRICO", "mg/dL", "2.4 - 7.0"), ("TSH", "uUI/mL", "0.4 - 4.0"),
                ("SODIO", "mmol/L", "135 - 145"), ("POTASIO", "mmol/L", "3.5 - 5.1"), ("HEMATOCRITO", "%", "36 - 48")]
    for _ in range(int(rng.integers(1, 3))):
        d.rectangle([45, y, w - 45, y + 38], fill=color)
        d.text((60, y + 6), rng.choice(["QUÍMICA CLÍNICA", "HEMATOLOGÍA", "ELECTROLITOS", "PERFIL TIROIDEO"]), fill="white", font=F(NEGRITAS[0], 22))
        y += 48
        for k, (n, u, r) in enumerate([analitos[i] for i in rng.choice(len(analitos), int(rng.integers(5, 9)), replace=False)]):
            if k % 2 == 0:
                d.rectangle([45, y - 4, w - 45, y + 28], fill=(238, 242, 248))
            val = f"{rng.uniform(1, 250):.1f}"
            for x, t in zip([60, 380, 520, 680], [n, val + (" *" if rng.random() < .2 else ""), u, r]):
                d.text((x, y), t, fill=(20, 20, 20), font=fi)
            y += 34
        y += 30
        if y > h - 300: break
    d.text((60, h - 120), "Validó: Q.F.B. (ficticio)   ·   Página 1 de 1", fill=(80, 80, 80), font=fi)
    for i in range(6):
        for j in range(6):
            if rng.random() < .5:
                d.rectangle([w - 150 + i * 16, h - 170 + j * 16, w - 136 + i * 16, h - 156 + j * 16], fill=(0, 0, 0))
    return img


def credencial(rng):
    vertical = rng.random() < 0.3
    w, h = (540, 856) if vertical else (856, 540)
    base = np.array(rng.choice([[200, 225, 240], [235, 220, 230], [220, 238, 220], [240, 232, 210]]), float)
    yy, xx = np.mgrid[0:h, 0:w]
    patron = 10 * np.sin(xx / rng.uniform(6, 14) + 3 * np.sin(yy / 40)) + 8 * np.cos(yy / rng.uniform(8, 16))
    img = Image.fromarray(np.clip(base + patron[..., None], 0, 255).astype(np.uint8))
    mask = Image.new("L", (w, h), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, w, h], 40, fill=255)
    fondo = Image.new("RGB", (w, h), (255, 255, 255)); fondo.paste(img, (0, 0), mask); img = fondo
    d = ImageDraw.Draw(img)
    color = tuple(int(c) for c in rng.choice([[20, 60, 120], [120, 20, 50], [20, 90, 60]]))
    d.text((40, 30), rng.choice(["CREDENCIAL DE MUESTRA", "IDENTIFICACIÓN EJEMPLO", "TARJETA DE IDENTIDAD DEMO"]), fill=color, font=F(NEGRITAS[1], 34 if not vertical else 28))
    fx, fy = (w - 250, 110) if not vertical else (130, 100)
    d.rounded_rectangle([fx, fy, fx + 200, fy + 250], 12, fill=(180, 190, 200))
    d.ellipse([fx + 60, fy + 40, fx + 140, fy + 120], fill=(130, 140, 155)); d.pieslice([fx + 25, fy + 140, fx + 175, fy + 300], 180, 360, fill=(130, 140, 155))
    tx, ty = (40, 110) if not vertical else (40, 380)
    fi, fb = F(rng.choice(IMPRESAS), 18), F(NEGRITAS[0], 24)
    for et, val in [("NOMBRE", nombre(rng).upper()), ("FECHA DE NACIMIENTO", f"{rng.integers(1, 28):02d}/0{rng.integers(1, 9)}/19{rng.integers(50, 99)}"),
                    ("CLAVE", "".join(rng.choice(list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"), 14))), ("VIGENCIA", "2031")]:
        d.text((tx, ty), et, fill=(90, 90, 90), font=fi); d.text((tx, ty + 22), val, fill=(10, 10, 10), font=fb); ty += 64
    mono = F("IBMPlexMono-Regular.ttf", 22)
    d.text((40, h - 70), "IDMEX" + "<" * 8 + "".join(rng.choice(list("0123456789"), 10)) + "<<<", fill=(30, 30, 30), font=mono)
    holo = Image.new("RGBA", (w, h), (0, 0, 0, 0)); hd = ImageDraw.Draw(holo)
    hd.ellipse([w * .55, h * .5, w * .55 + 120, h * .5 + 120], fill=(200, 220, 255, 70))
    return Image.alpha_composite(img.convert("RGBA"), holo).convert("RGB")


def otro_renderizado(rng, tipo):
    if tipo == "lista_super":
        img = papel(700, 950, rng, [250, 245, 200]); d = ImageDraw.Draw(img)
        for i in range(14):
            d.line([40, 120 + i * 55, 660, 120 + i * 55], fill=(170, 200, 230), width=2)
        manuscrito(d, (60, 40), "Lista del súper", rng, 44)
        for i, t in enumerate(rng.choice(["leche", "huevos", "tortillas", "jitomate", "pan", "detergente", "café", "arroz",
                                          "frijol", "pollo", "jabón", "fruta"], 9, replace=False)):
            manuscrito(d, (80, 80 + (i + 1) * 55), f"- {t}", rng, 36)
        return img
    if tipo == "caja_medicamento":
        img = papel(900, 600, rng, [255, 255, 255]); d = ImageDraw.Draw(img)
        c = tuple(int(x) for x in rng.choice([[220, 60, 40], [40, 120, 200], [60, 160, 80]]))
        d.rectangle([0, 0, 900, 140], fill=c); d.rectangle([0, 470, 900, 600], fill=c)
        d.text((40, 30), "PRODUCTO DE PRUEBA", fill="white", font=F(NEGRITAS[1], 60))
        d.text((40, 200), "Tabletas 500 mg", fill=(30, 30, 30), font=F(NEGRITAS[0], 48))
        d.text((40, 280), "Caja con 20 tabletas  ·  Empaque ficticio", fill=(60, 60, 60), font=F(IMPRESAS[0], 30))
        d.text((40, 340), "Lote 00000  Cad. 00/0000", fill=(60, 60, 60), font=F("IBMPlexMono-Regular.ttf", 28))
        return img
    if tipo == "tarjeta_presentacion":
        img = papel(900, 520, rng, [245, 245, 245]); d = ImageDraw.Draw(img)
        d.text((60, 160), nombre(rng), fill=(20, 20, 20), font=F(NEGRITAS[0], 50))
        d.text((60, 240), rng.choice(["Arquitecta", "Contador público", "Diseño gráfico", "Asesor inmobiliario"]), fill=(90, 90, 90), font=F(IMPRESAS[1], 32))
        d.text((60, 380), "tel. 00 0000 0000  ·  correo@ejemplo.example", fill=(60, 60, 60), font=F(IMPRESAS[0], 26))
        return img
    if tipo == "calendario":
        img = papel(900, 900, rng, [255, 255, 255]); d = ImageDraw.Draw(img)
        d.text((60, 40), rng.choice(["NOVIEMBRE 2026", "DICIEMBRE 2026", "ENERO 2027"]), fill=(180, 30, 30), font=F(NEGRITAS[1], 60))
        for i in range(6):
            for j in range(7):
                d.rectangle([60 + j * 112, 160 + i * 115, 172 + j * 112, 275 + i * 115], outline=(150, 150, 150), width=2)
                d.text((68 + j * 112, 166 + i * 115), str(i * 7 + j + 1), fill=(40, 40, 40), font=F(IMPRESAS[0], 24))
        manuscrito(d, (300, 400), "cumple Luis", rng, 30, (200, 50, 50))
        return img
    img = Image.new("RGB", (720, 1280), (236, 229, 221)); d = ImageDraw.Draw(img)  # captura de chat
    d.rectangle([0, 0, 720, 120], fill=(7, 94, 84)); d.text((40, 40), "Familia", fill="white", font=F(NEGRITAS[0], 40))
    y = 160
    for i in range(7):
        derecha = rng.random() < .5
        txt = rng.choice(["¿ya llegaste?", "sí, voy en camino", "compra tortillas", "jajaja", "¿a qué hora es la fiesta?", "ok"])
        x0 = 330 if derecha else 30
        d.rounded_rectangle([x0, y, x0 + 360, y + 90], 20, fill=(220, 248, 198) if derecha else (255, 255, 255))
        d.text((x0 + 20, y + 25), txt, fill=(20, 20, 20), font=F(IMPRESAS[1], 30)); y += 130
    return img


# ------------------------------------------------------------------ fotografía con condiciones reales
def fondo_real(rng, w, h):
    src = Image.open(os.path.join(REC, "fotos", rng.choice(FONDOS))).convert("RGB")
    s = max(w / src.size[0], h / src.size[1]) * rng.uniform(1.0, 1.6)
    src = src.resize((int(src.size[0] * s) + 1, int(src.size[1] * s) + 1))
    x, y = int(rng.uniform(0, src.size[0] - w)), int(rng.uniform(0, src.size[1] - h))
    return src.crop((x, y, x + w, y + h)).filter(ImageFilter.GaussianBlur(rng.uniform(1, 4)))


def curvar(img, rng):
    arr = np.asarray(img); h, w = arr.shape[:2]
    amp, per = rng.uniform(8, 22), rng.uniform(0.6, 1.4)
    yy, xx = np.mgrid[0:h, 0:w]
    desp = (amp * np.sin(np.pi * per * xx / w)).astype(int)
    ys = np.clip(yy + desp, 0, h - 1)
    return Image.fromarray(arr[ys, xx])


def perspectiva(img, rng, fuerte):
    w, h = img.size; j = rng.uniform(0.15, 0.28) if fuerte else rng.uniform(0.02, 0.08)
    dst = [(rng.uniform(0, j) * w, rng.uniform(0, j) * h), (w - rng.uniform(0, j) * w, rng.uniform(0, j) * h),
           (w - rng.uniform(0, j) * w, h - rng.uniform(0, j) * h), (rng.uniform(0, j) * w, h - rng.uniform(0, j) * h)]
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    m = []
    for (x, y), (u, v) in zip(dst, src):
        m.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); m.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    coef = np.linalg.solve(np.array(m, float), np.array(src, float).reshape(8))
    mask = Image.new("L", (w, h), 255).transform((w, h), Image.PERSPECTIVE, coef, Image.BILINEAR)
    return img.transform((w, h), Image.PERSPECTIVE, coef, Image.BILINEAR), mask


def fotografiar_real(doc, rng, condicion):
    W, H = 960, 1280  # foto vertical 3:4 de celular
    if doc.size[0] > doc.size[1] and rng.random() < 0.5:
        W, H = H, W
    if condicion == "papel_curvo":
        doc = curvar(doc, rng)
    escala = (rng.uniform(0.75, 0.95) if condicion != "parcial" else rng.uniform(1.05, 1.3)) * min(W / doc.size[0], H / doc.size[1])
    doc = doc.resize((int(doc.size[0] * escala), int(doc.size[1] * escala)))
    doc, mask = perspectiva(doc, rng, condicion == "angulo_fuerte")
    ang = rng.uniform(-8, 8); doc = doc.rotate(ang, expand=True, resample=Image.BILINEAR); mask = mask.rotate(ang, expand=True)
    lienzo = fondo_real(rng, W, H)
    x = int((W - doc.size[0]) / 2 + rng.uniform(-0.08, 0.08) * W)
    y = int((H - doc.size[1]) / 2 + rng.uniform(-0.08, 0.08) * H)
    if condicion == "parcial":
        x += int(rng.choice([-1, 1]) * rng.uniform(0.12, 0.22) * W)
    lienzo.paste(doc, (x, y), mask)
    arr = np.asarray(lienzo).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    arr *= (0.85 + 0.25 * (1 - np.hypot(xx - W / 2, yy - H / 2) / np.hypot(W / 2, H / 2)))[..., None]  # viñeteo
    if condicion == "sombra":
        pts = [(rng.uniform(0, W), 0), (rng.uniform(0, W), H), (W, H), (W, 0)] if rng.random() < .5 else [(0, rng.uniform(0, H)), (W, rng.uniform(0, H)), (W, H), (0, H)]
        m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).polygon(pts, fill=255)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(40))) / 255.0
        arr *= (1 - rng.uniform(0.45, 0.65) * m)[..., None]
    if condicion == "oclusion":
        m = Image.new("L", (W, H), 0); dm = ImageDraw.Draw(m)
        cx, cy = rng.choice([0.05, 0.95]) * W, rng.uniform(0.3, 0.9) * H
        dm.ellipse([cx - 110, cy - 260, cx + 110, cy + 260], fill=255)
        m = np.asarray(m.filter(ImageFilter.GaussianBlur(6))) / 255.0
        piel = np.array(rng.choice([[214, 170, 140], [180, 130, 100], [150, 105, 80]]), np.float32)
        arr = arr * (1 - m[..., None]) + (piel * (0.8 + 0.2 * np.random.default_rng(1).random((H, W, 1)))) * m[..., None]
    if condicion == "reflejo":
        cx, cy, r = rng.uniform(.3, .7) * W, rng.uniform(.3, .7) * H, rng.uniform(.1, .2) * W
        arr += 170 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))[..., None]
    if condicion == "poca_luz_calida":
        arr = arr * rng.uniform(0.35, 0.55) * np.array([1.12, 0.95, 0.72])
        arr += rng.normal(0, 10, arr.shape)
    if condicion == "pantalla":
        arr = arr * 0.85 + 25
        arr += 18 * np.sin(2 * np.pi * (xx * np.cos(0.3) + yy * np.sin(0.3)) / rng.uniform(5, 9))[..., None]
        arr[:, ::3, 0] *= 1.05; arr[:, 1::3, 1] *= 1.05; arr[:, 2::3, 2] *= 1.05
    arr += rng.normal(0, 4, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if condicion == "movimiento":
        k = int(rng.integers(9, 17)); ker = np.zeros((k, k)); ker[k // 2, :] = 1.0 / k
        a = np.asarray(img).astype(np.float32); out = np.zeros_like(a)
        for i in range(k):
            out += np.roll(a, i - k // 2, axis=1) / k
        img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).rotate(0)
    else:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    return img


def descargar_sroie(ids):
    os.makedirs(os.path.join(REC, "sroie"), exist_ok=True)
    rutas = []
    for i in ids:
        r = os.path.join(REC, "sroie", f"{i:03d}.jpg")
        if not os.path.exists(r):
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/zzzDavid/ICDAR-2019-SROIE/master/data/img/{i:03d}.jpg", r)
        rutas.append(r)
    return rutas


def construir():
    usados = set(np.random.default_rng(42).choice(626, 100, replace=False).tolist())  # recibos del Avance 2
    libres = [i for i in range(626) if i not in usados]
    sroie = {"validacion": libres[:5], "prueba": libres[100:115]}
    plan = {"validacion": (1000, 10), "prueba": (2000, 25)}
    filas = []
    for part, (semilla, n) in plan.items():
        rng = np.random.default_rng(semilla)
        for clase, gen in [("receta_previa", receta), ("estudio_laboratorio", estudio), ("identificacion", credencial)]:
            os.makedirs(f"{SALIDA}/{part}/{clase}", exist_ok=True)
            for j in range(n):
                cond = CONDICIONES[j % len(CONDICIONES)]
                img = fotografiar_real(gen(rng), rng, cond)
                ruta = f"{SALIDA}/{part}/{clase}/{cond}_{j:03d}.jpg"
                img.save(ruta, quality=int(rng.integers(55, 90)))
                filas.append({"ruta": ruta, "particion": part, "clase": clase, "condicion": cond, "fuente": "plantilla_nueva"})
        os.makedirs(f"{SALIDA}/{part}/otro", exist_ok=True)
        elementos = [("foto_real", os.path.join(REC, "fotos", f)) for f in OTRO_FOTOS[part]]
        elementos += [("recibo_real", r) for r in descargar_sroie(sroie[part])]
        tipos = ["lista_super", "caja_medicamento", "tarjeta_presentacion", "calendario", "captura_chat"]
        elementos += [("cercano_dominio", t) for t in tipos * (1 if part == "validacion" else 2)]
        for j, (fuente, origen) in enumerate(elementos):
            cond = CONDICIONES[j % len(CONDICIONES)]
            if fuente == "foto_real":
                img = Image.open(origen).convert("RGB")
                img = img.resize((960, int(960 * img.size[1] / img.size[0])))
                if cond in ("poca_luz_calida", "movimiento", "pantalla", "reflejo", "sombra"):
                    img = fotografiar_real(img, rng, cond)
            else:
                doc = Image.open(origen).convert("RGB") if fuente == "recibo_real" else otro_renderizado(rng, origen)
                img = fotografiar_real(doc, rng, cond)
            ruta = f"{SALIDA}/{part}/otro/{fuente}_{j:03d}.jpg"
            img.save(ruta, quality=int(rng.integers(55, 90)))
            filas.append({"ruta": ruta, "particion": part, "clase": "otro", "condicion": cond if fuente != "foto_real" or cond in ("poca_luz_calida", "movimiento", "pantalla", "reflejo", "sombra") else "normal",
                          "fuente": fuente if fuente != "cercano_dominio" else f"cercano_dominio:{origen}"})
    df = pd.DataFrame(filas)
    df["ruta"] = df["ruta"].map(lambda r: os.path.relpath(r, RAIZ))
    df.to_csv(f"{SALIDA}/manifiesto.csv", index=False)
    h = hashlib.sha256()
    for r in sorted(df["ruta"]):
        h.update(open(os.path.join(RAIZ, r), "rb").read())
    json.dump({"sha256_imagenes": h.hexdigest(), "n": len(df)}, open(f"{SALIDA}/huella.json", "w"), indent=1)
    print(df.groupby(["particion", "clase"]).size().unstack(), "\n", h.hexdigest()[:16])
    return df


if __name__ == "__main__":
    construir()
