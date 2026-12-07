"""Genera el PDF de documentos ficticios para imprimir y fotografiar con el celular.

Grupos por clase:
  A: mismo generador que el entrenamiento (mide el efecto de la fotografía real).
  B: plantillas nuevas de evaluacion/prueba_visual_realista.py (mide diseño nuevo + fotografía real).
  O: distractores para la clase otro (dos del generador de entrenamiento y cuatro de las plantillas nuevas).
Cada documento lleva su código en una franja inferior que se dobla hacia atrás antes de fotografiar.

Uso:  python entrenamiento/imprimibles.py   (genera docs/imprimibles/documentos_ficticios_para_fotografiar.pdf)
"""
import os
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "entrenamiento"))
sys.path.insert(0, RAIZ)
from generador_documentos import FUENTES, GENERADORES  # noqa: E402
from evaluacion.prueba_visual_realista import credencial, estudio, otro_renderizado, receta  # noqa: E402

DPI = 200
CARTA = (int(8.5 * DPI), int(11 * DPI))
FUENTE = os.path.join(RAIZ, "datos", "vision", "recursos_realistas", "fuentes")
F = lambda n, t: ImageFont.truetype(os.path.join(FUENTE, n), t)
SALIDA = os.path.join(RAIZ, "docs", "imprimibles")

CONDICIONES = [
    ("normal", "Buena luz, de frente, sobre una mesa"),
    ("inclinado", "Cámara inclinada unos 30 a 45 grados"),
    ("poca_luz", "Cuarto con poca luz o luz amarilla, sin flash"),
    ("sombra", "Sombra de su mano o del teléfono sobre el documento"),
    ("en_la_mano", "Documento sostenido en la mano, con dedos visibles"),
    ("cortado", "Documento incompleto: que quede fuera un 20 a 30 %"),
    ("fondo_con_objetos", "Sobre tela, cama o junto a otros objetos"),
    ("doblado", "Papel doblado, arrugado o curvado"),
]


def condiciones_de(k, n=4):
    return [CONDICIONES[(k * n + i) % len(CONDICIONES)][0] for i in range(n)]


def pagina():
    return Image.new("RGB", CARTA, "white")


def franja(pag, codigo, y):
    d = ImageDraw.Draw(pag)
    for x in range(60, CARTA[0] - 60, 30):
        d.line([x, y, x + 15, y], fill=(150, 150, 150), width=3)
    d.text((70, y + 20), f"Doble esta franja hacia atrás antes de fotografiar.   Código: {codigo}",
           fill=(90, 90, 90), font=F("Lato-Regular.ttf", 30))


def pagina_documento(doc, codigo):
    pag = pagina()
    alto_util, ancho_util = CARTA[1] - 330, CARTA[0] - 160
    escala = min(ancho_util / doc.size[0], alto_util / doc.size[1])
    doc = doc.resize((int(doc.size[0] * escala), int(doc.size[1] * escala)), Image.LANCZOS)
    x, y = (CARTA[0] - doc.size[0]) // 2, 90 + (alto_util - doc.size[1]) // 2
    pag.paste(doc, (x, y))
    ImageDraw.Draw(pag).rectangle([x - 1, y - 1, x + doc.size[0], y + doc.size[1]], outline=(200, 200, 200), width=1)
    franja(pag, codigo, CARTA[1] - 200)
    return pag


def pagina_tarjetas(tarjetas):
    """Credenciales y tarjeta de presentación a tamaño real (85.6 x 54 mm), con línea de corte y código abajo."""
    pag = pagina(); d = ImageDraw.Draw(pag)
    w, h = int(85.6 / 25.4 * DPI), int(54 / 25.4 * DPI)
    d.text((100, 60), "Recorte cada tarjeta por la línea gris. El código queda fuera de la tarjeta.", fill=(60, 60, 60),
           font=F("Lato-Regular.ttf", 32))
    for i, (img, codigo) in enumerate(tarjetas):
        col, fila = i % 2, i // 2
        x, y = 130 + col * (w + 160), 170 + fila * (h + 150)
        pag.paste(img.resize((w, h), Image.LANCZOS), (x, y))
        d.rectangle([x - 6, y - 6, x + w + 6, y + h + 6], outline=(150, 150, 150), width=2)
        d.text((x, y + h + 18), f"Código: {codigo}", fill=(90, 90, 90), font=F("Lato-Regular.ttf", 28))
    return pag


def pagina_texto(titulo, parrafos, tabla=None):
    pag = pagina(); d = ImageDraw.Draw(pag)
    d.text((100, 90), titulo, fill=(46, 94, 78), font=F("Lato-Bold.ttf", 56))
    y, cuerpo = 200, F("Lato-Regular.ttf", 30)
    for p in parrafos:
        for linea in textwrap.wrap(p, 88):
            d.text((100, y), linea, fill=(30, 30, 30), font=cuerpo); y += 42
        y += 18
    if tabla:
        y += 10
        for fila in tabla:
            for j, celda in enumerate(fila):
                d.text((100 + [0, 230, 620, 1010][j], y), celda, fill=(30, 30, 30),
                       font=F("Lato-Bold.ttf" if fila is tabla[0] else "Lato-Regular.ttf", 27))
            y += 40
    return pag


def main():
    rng = np.random.default_rng(7000)
    fuentes_ent = FUENTES["entrenamiento"]
    docs, tarjetas, control = [], [], [["Código", "Tipo", "Fotos (condiciones)", ""]]
    generadores_nuevos = {"receta_previa": receta, "estudio_laboratorio": estudio}
    prefijo = {"receta_previa": "R", "estudio_laboratorio": "E", "identificacion": "I"}
    for clase in ["receta_previa", "estudio_laboratorio", "identificacion"]:
        for k in range(6):
            grupo, n = ("A", k + 1) if k < 3 else ("B", k - 2)
            codigo = f"{prefijo[clase]}-{grupo}{n}"
            if grupo == "A":
                img = GENERADORES[clase](rng, fuentes_ent[k % len(fuentes_ent)])
            elif clase == "identificacion":
                img = credencial(rng)
                while img.size[0] < img.size[1]:
                    img = credencial(rng)
            else:
                img = generadores_nuevos[clase](rng)
            conds = condiciones_de(k)
            control.append([codigo, clase.replace("_", " "), ", ".join(conds[:2]), ", ".join(conds[2:])])
            (tarjetas if clase == "identificacion" else docs).append((img, codigo))
    distractores = [(GENERADORES["otro"](rng, fuentes_ent[0]), "O-1"), (GENERADORES["otro"](rng, fuentes_ent[1]), "O-2"),
                    (otro_renderizado(rng, "lista_super"), "O-3"), (otro_renderizado(rng, "calendario"), "O-4"),
                    (otro_renderizado(rng, "caja_medicamento"), "O-5")]
    tarjetas.append((otro_renderizado(rng, "tarjeta_presentacion"), "O-6"))
    for k, (_, codigo) in enumerate(distractores + [tarjetas[-1]]):
        conds = condiciones_de(k, 2)
        control.append([codigo, "otro (distractor)", conds[0], conds[1]])

    instrucciones = pagina_texto("Fotos para el clasificador de documentos de Inti", [
        "Todos los documentos son ficticios. Imprima en hoja carta, en color o en blanco y negro.",
        "1. Doble hacia atrás la franja con el código de cada hoja (o recorte las tarjetas) para que el código no salga en la foto.",
        "2. Tome las fotos con la cámara normal del celular, sin filtros ni modo escáner. Si usa iPhone, cualquier formato sirve.",
        "3. Cree una carpeta por código (por ejemplo R-A1) y guarde ahí sus fotos. Tome las fotos de cada documento en el orden de las condiciones de la tabla de la página siguiente.",
        "4. Además, cree la carpeta OBJETOS con unas 12 fotos de cosas de su casa: taza, planta, teclado, comida, mascota, un libro, una caja de medicamento, la pantalla del televisor. Sin rostros de personas y sin documentos con datos reales.",
        "5. Comprima todas las carpetas en un ZIP y adjúntelo en el chat. En total son unas 96 fotos y toman alrededor de 40 minutos.",
        "Condiciones: " + "; ".join(f"{c} ({d.lower()})" for c, d in CONDICIONES) + ".",
    ])
    tabla = pagina_texto("Tabla de control", ["Cada documento lleva 4 fotos (los distractores O llevan 2). Tómelas en este orden."], control)
    paginas = [instrucciones, tabla] + [pagina_documento(img, c) for img, c in docs] + \
              [pagina_tarjetas(tarjetas[:6]), pagina_tarjetas(tarjetas[6:])] + [pagina_documento(img, c) for img, c in distractores]
    os.makedirs(SALIDA, exist_ok=True)
    ruta = os.path.join(SALIDA, "documentos_ficticios_para_fotografiar.pdf")
    paginas[0].save(ruta, save_all=True, append_images=paginas[1:], resolution=DPI)
    with open(os.path.join(SALIDA, "tabla_de_control.csv"), "w", encoding="utf-8") as f:
        f.write("codigo,clase,grupo,condicion_1,condicion_2,condicion_3,condicion_4\n")
        for fila in control[1:]:
            codigo = fila[0]
            clase = {"R": "receta_previa", "E": "estudio_laboratorio", "I": "identificacion", "O": "otro"}[codigo[0]]
            grupo = codigo.split("-")[1][0] if codigo[0] != "O" else ("A" if codigo in ("O-1", "O-2") else "B")
            conds = (fila[2] + ", " + fila[3]).split(", ")
            f.write(",".join([codigo, clase, grupo] + conds + [""] * (4 - len(conds))) + "\n")
    print(ruta, len(paginas), "páginas")


if __name__ == "__main__":
    main()
