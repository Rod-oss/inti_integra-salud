"""Conjuntos externos de Kaggle para validar el clasificador visual con imágenes reales.

1. Handwritten Medical Prescriptions Collection (mehaksingal/illegible-medical-prescription-images-dataset):
   129 fotos y escaneos reales de recetas. Algunas muestran nombres de pacientes: las imágenes NO se publican en el
   repositorio y solo se reportan métricas agregadas. Revisión manual (4 de diciembre de 2026): 15 imágenes no son
   recetas (recibo, certificados y cartas, notas, tarjetas QSL de radioaficionado, hojas de control de dosis) y se
   excluyen de la clase receta; 4 son dudosas (receta de lentes, hojas de conciliación de medicamentos) y se
   reportan aparte. Las imágenes casi idénticas se agrupan con un hash perceptual para que no queden a la vez en
   entrenamiento y en prueba.
2. Noisy Medical Document Images OCR (devp1866/noisy-medical-document-images-ocr, CC BY-SA 4.0): 1,000 documentos
   sintéticos (facturas de hospital y resúmenes de alta). Se toma una muestra de 300 como clase otro: son documentos
   médicos que no son identificación, receta ni estudio.

3. Muestra extraída en Kaggle con entrenamiento/extraer_muestras_kaggle.ipynb (7 de diciembre de 2026):
   a) MIDV500 (kontheeboonmeeprakob/midv500): 300 fotogramas reales de celular de 50 tipos de credenciales,
      pasaportes y licencias de muestra (imágenes de origen de dominio público o con licencias abiertas), clase
      identificacion, agrupados por tipo de documento.
   b) Medical Lab Reports (mohamedamr5/medical-lab-reports): 426 páginas de reportes de laboratorio reales de
      hospitales de India con los datos personales tapados; clase estudio_laboratorio, agrupadas por PDF de origen.
      Revisión manual: la página 108 (hoja manuscrita de control pediátrico) se excluye.

Uso:  python -m evaluacion.datos_externos preparar RUTA_RECETAS RUTA_DOCUMENTOS
      python -m evaluacion.datos_externos preparar_kaggle2 RUTA_MUESTRA_KAGGLE
      python -m evaluacion.datos_externos evaluar
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
DESTINO = os.path.join(RAIZ, "datos", "vision", "externos")
NO_RECETA = {10: "certificado", 19: "certificado", 21: "carta", 27: "carta", 35: "recibo de pago", 44: "carta",
             50: "certificado", 64: "nota", 68: "tarjeta QSL", 69: "hoja de administración", 71: "tarjeta QSL",
             88: "tarjeta QSL", 101: "tabla de horarios de medicamentos", 117: "hoja de dosis de insulina",
             125: "certificado"}
DUDOSAS = {12: "formulario de beneficios", 16: "conciliación de medicamentos", 49: "receta de lentes",
           109: "conciliación de medicamentos"}


def hash_promedio(img, n=16):
    g = np.asarray(ImageOps.grayscale(img).resize((n, n), Image.BILINEAR), dtype=np.float32)
    return (g > g.mean()).flatten()


def agrupar_duplicados(hashes, umbral=0.12):
    grupos, rep = [], []
    for h in hashes:
        for gi, r in enumerate(rep):
            if np.mean(h != r) <= umbral:
                grupos.append(gi); break
        else:
            rep.append(h); grupos.append(len(rep) - 1)
    return grupos


def preparar(ruta_recetas, ruta_docs, n_docs=300):
    filas = []
    os.makedirs(f"{DESTINO}/recetas", exist_ok=True); os.makedirs(f"{DESTINO}/documentos_ruido", exist_ok=True)
    fs = sorted(glob.glob(os.path.join(ruta_recetas, "**", "*.jpg"), recursive=True), key=lambda f: int(os.path.basename(f)[:-4]))
    imgs, hashes = [], []
    for f in fs:
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); img.thumbnail((1600, 1600))
        imgs.append(img); hashes.append(hash_promedio(img))
    grupos = agrupar_duplicados(hashes)
    for f, img, g in zip(fs, imgs, grupos):
        n = int(os.path.basename(f)[:-4])
        salida = f"{DESTINO}/recetas/{n:03d}.jpg"; img.save(salida, quality=92)
        estado = "no_receta" if n in NO_RECETA else "dudosa" if n in DUDOSAS else "receta"
        filas.append({"ruta": os.path.relpath(salida, RAIZ), "fuente": "kaggle_recetas", "clase": "receta_previa" if estado != "no_receta" else "otro",
                      "estado": estado, "nota": NO_RECETA.get(n, DUDOSAS.get(n, "")), "grupo": f"rec_{g}"})
    rng = np.random.default_rng(42)
    docs = sorted(glob.glob(os.path.join(ruta_docs, "**", "*.jpg"), recursive=True))
    tipos = {"bills": [d for d in docs if "/bills/" in d], "discharge_summaries": [d for d in docs if "/discharge" in d]}
    for tipo, lista in tipos.items():
        for f in rng.choice(lista, n_docs // 2, replace=False):
            img = Image.open(f).convert("RGB"); img.thumbnail((1600, 1600))
            salida = f"{DESTINO}/documentos_ruido/{os.path.basename(f)}"; img.save(salida, quality=90)
            filas.append({"ruta": os.path.relpath(salida, RAIZ), "fuente": f"kaggle_ruido_{tipo}", "clase": "otro",
                          "estado": "documento_medico_ajeno", "nota": tipo, "grupo": f"doc_{os.path.basename(f)}"})
    df = pd.DataFrame(filas); df.to_csv(f"{DESTINO}/manifiesto.csv", index=False)
    r = df[df["fuente"] == "kaggle_recetas"]
    print(df.groupby(["fuente", "estado"]).size())
    print("Recetas: grupos únicos tras agrupar duplicados:", r["grupo"].nunique(), "de", len(r))
    return df


LAB_EXCLUIDAS = {108: "hoja manuscrita de control pediátrico"}


def preparar_kaggle2(ruta):
    import re
    man = os.path.join(DESTINO, "manifiesto.csv")
    previo = pd.read_csv(man)
    previo = previo[~previo["fuente"].isin(["kaggle_midv500", "kaggle_laboratorio"])]
    filas = []
    for f in sorted(glob.glob(os.path.join(ruta, "midv500", "*", "*.jpg"))):
        tipo = os.path.basename(os.path.dirname(f))
        salida = os.path.join(DESTINO, "midv500", tipo, os.path.basename(f))
        os.makedirs(os.path.dirname(salida), exist_ok=True)
        Image.open(f).convert("RGB").save(salida, quality=92)
        filas.append({"ruta": os.path.relpath(salida, RAIZ), "fuente": "kaggle_midv500", "clase": "identificacion",
                      "estado": "identificacion", "nota": os.path.basename(f)[:2], "grupo": f"midv_{tipo}"})
    for i, f in enumerate(sorted(glob.glob(os.path.join(ruta, "laboratorio", "*.jpg")))):
        if i in LAB_EXCLUIDAS:
            continue
        pdf = re.sub(r"_page_\d+\.jpg$", "", os.path.basename(f))
        salida = os.path.join(DESTINO, "laboratorio", f"{i:03d}.jpg")
        os.makedirs(os.path.dirname(salida), exist_ok=True)
        Image.open(f).convert("RGB").save(salida, quality=92)
        filas.append({"ruta": os.path.relpath(salida, RAIZ), "fuente": "kaggle_laboratorio", "clase": "estudio_laboratorio",
                      "estado": "estudio", "nota": "", "grupo": f"lab_{pdf[-60:]}"})
    df = pd.concat([previo, pd.DataFrame(filas)], ignore_index=True)
    df.to_csv(man, index=False)
    print(df.groupby(["fuente", "clase"]).size())
    return df


def evaluar():
    from evaluacion.fotos_reales import metricas, probabilidades
    from inti.vision import CLASES_VISION, ClasificadorDocumentos
    df = pd.read_csv(f"{DESTINO}/manifiesto.csv")
    y = np.array([CLASES_VISION.index(c) for c in df["clase"]])
    modelos = {"avance2 (1 vista)": ("estirar",), "final vigente (2 vistas)": ("estirar", "recorte")}
    filas, detalle = [], []
    for nombre, vistas in modelos.items():
        P = probabilidades(ClasificadorDocumentos(os.path.join(RAIZ, "modelos", "vision_avance2.onnx"), vistas=vistas), df["ruta"])
        for sub, m in [("recetas reales (sin no recetas ni dudosas)", df["estado"] == "receta"),
                       ("recetas dudosas", df["estado"] == "dudosa"), ("no recetas del conjunto de recetas", df["estado"] == "no_receta"),
                       ("facturas de hospital (otro)", df["nota"] == "bills"), ("resúmenes de alta (otro)", df["nota"] == "discharge_summaries"),
                       ("credenciales MIDV500 (identificacion)", df["fuente"] == "kaggle_midv500"),
                       ("reportes de laboratorio reales (estudio)", df["fuente"] == "kaggle_laboratorio")]:
            idx = np.where(m)[0]
            pred = P[idx].argmax(1)
            dist = pd.Series([CLASES_VISION[i] for i in pred]).value_counts().to_dict()
            filas.append({"modelo": nombre, "subconjunto": sub, **metricas(P[idx], y[idx], 0.60), "predicciones": dist})
        for (_, f), p in zip(df.iterrows(), P):
            detalle.append({"modelo": nombre, **f.to_dict(), "predicho": CLASES_VISION[int(p.argmax())], "confianza": round(float(p.max()), 3)})
    out = pd.DataFrame(filas)
    out.to_csv(os.path.join(RAIZ, "evaluacion", "resultados", "externos_evaluacion.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(detalle).drop(columns=["ruta"]).to_csv(os.path.join(RAIZ, "evaluacion", "resultados", "externos_detalle.csv"),
                                                        index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(out.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "preparar":
        preparar(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "preparar_kaggle2":
        preparar_kaggle2(sys.argv[2])
    else:
        evaluar()
