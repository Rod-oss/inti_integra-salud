"""Fotos reales tomadas con celular de los documentos ficticios impresos (docs/imprimibles).

Pasos:
  1. importar:  python -m evaluacion.fotos_reales importar RUTA_ZIP_O_CARPETA
     Convierte las fotos (incluido HEIC) a JPG sin metadatos (se elimina la ubicación GPS), las orienta, las reduce
     a 1600 px y genera datos/vision/fotos_reales/manifiesto.csv con código, clase, grupo y condición.
  2. evaluar:   python -m evaluacion.fotos_reales evaluar
     Mide el modelo del Avance 2 y la versión final vigente con todas las fotos reales como prueba.
  3. ajustar:   python -m evaluacion.fotos_reales ajustar [--epocas 4]
     Ajuste fino con validación cruzada que separa por documento físico (3 particiones): ninguna foto de un mismo
     papel aparece a la vez en entrenamiento y en prueba. Después entrena el modelo final con todas las fotos,
     elige el umbral con las predicciones de validación cruzada y exporta modelos/clasificador_vision_fotos.onnx.
"""
import argparse
import glob
import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "entrenamiento"))
from inti.vision import CLASES_VISION, ClasificadorDocumentos  # noqa: E402

DESTINO = os.path.join(RAIZ, "datos", "vision", "fotos_reales")
RESULTADOS = os.path.join(RAIZ, "evaluacion", "resultados")
CONTROL = pd.read_csv(os.path.join(RAIZ, "docs", "imprimibles", "tabla_de_control.csv")).fillna("")
EXTENSIONES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


def normalizar_codigo(nombre):
    n = re.sub(r"[^A-Za-z0-9]", "", nombre).upper()
    m = re.fullmatch(r"([REI])([AB])([1-3])", n)
    if m:
        return f"{m.group(1)}-{m.group(2)}{m.group(3)}"
    m = re.fullmatch(r"O([1-6])", n)
    if m:
        return f"O-{m.group(1)}"
    if n.startswith("OBJETO"):
        return "OBJETOS"
    return None


def abrir_foto(ruta):
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass
    img = ImageOps.exif_transpose(Image.open(ruta)).convert("RGB")
    img.thumbnail((1600, 1600), Image.LANCZOS)
    return img


def importar(origen):
    temporal = None
    if zipfile.is_zipfile(origen):
        temporal = tempfile.mkdtemp()
        with zipfile.ZipFile(origen) as z:
            z.extractall(temporal)
        origen = temporal
    filas, ignorados = [], []
    carpetas = {}
    for ruta in glob.glob(os.path.join(origen, "**", "*"), recursive=True):
        if os.path.splitext(ruta)[1].lower() not in EXTENSIONES or "__MACOSX" in ruta:
            continue
        codigo = normalizar_codigo(os.path.basename(os.path.dirname(ruta)))
        if codigo is None:
            ignorados.append(ruta); continue
        carpetas.setdefault(codigo, []).append(ruta)
    if os.path.exists(DESTINO):
        shutil.rmtree(DESTINO)
    for codigo, rutas in sorted(carpetas.items()):
        rutas = sorted(rutas)  # el nombre de archivo de la cámara conserva el orden de captura
        if codigo == "OBJETOS":
            clase, grupo, conds = "otro", "objetos", []
        else:
            fila = CONTROL[CONTROL["codigo"] == codigo].iloc[0]
            clase, grupo = fila["clase"], fila["grupo"]
            conds = [c for c in fila[["condicion_1", "condicion_2", "condicion_3", "condicion_4"]] if c]
        os.makedirs(os.path.join(DESTINO, codigo), exist_ok=True)
        for i, r in enumerate(rutas):
            img = abrir_foto(r)
            salida = os.path.join(DESTINO, codigo, f"{i + 1:02d}.jpg")
            img.save(salida, "JPEG", quality=92)  # al guardar de nuevo no se copian EXIF ni GPS
            cond = conds[i] if len(rutas) == len(conds) else "sin_dato"
            filas.append({"ruta": os.path.relpath(salida, RAIZ), "codigo": codigo, "clase": clase, "grupo": grupo,
                          "condicion": cond, "ancho": img.size[0], "alto": img.size[1]})
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(DESTINO, "manifiesto.csv"), index=False)
    if temporal:
        shutil.rmtree(temporal)
    print(df.groupby(["clase", "grupo"]).size().unstack(fill_value=0))
    faltan = sorted(set(CONTROL["codigo"]) - set(df["codigo"]))
    print("Fotos importadas:", len(df), "| códigos sin fotos:", faltan or "ninguno", "| archivos ignorados:", len(ignorados))
    incompletos = df[(df["condicion"] == "sin_dato") & (df["codigo"] != "OBJETOS")]["codigo"].unique().tolist()
    if incompletos:
        print("Carpetas con un número de fotos distinto al de la tabla (condición sin dato):", incompletos)
    return df


def probabilidades(modelo, rutas):
    from inti.vision import abrir_imagen
    return np.array([modelo.probabilidades(abrir_imagen(open(os.path.join(RAIZ, r), "rb").read())) for r in rutas])


def metricas(P, y, umbral):
    from sklearn.metrics import f1_score
    pred, conf = P.argmax(1), P.max(1)
    acept = conf >= umbral
    return {"n": len(y), "accuracy": round(float((pred == y).mean()), 3), "f1_macro": round(float(f1_score(y, pred, average="macro")), 3),
            "cobertura": round(float(acept.mean()), 3),
            "accuracy_aceptadas": round(float((pred[acept] == y[acept]).mean()), 3) if acept.any() else None,
            "error_silencioso": round(float(((pred != y) & acept).mean()), 3)}


def resumen_por(df, P, y, umbral, columna):
    filas = []
    for valor, idx in df.groupby(columna).indices.items():
        filas.append({columna: valor, **metricas(P[idx], y[idx], umbral)})
    return pd.DataFrame(filas)


def evaluar(modelos=None):
    df = pd.read_csv(os.path.join(DESTINO, "manifiesto.csv"))
    y = np.array([CLASES_VISION.index(c) for c in df["clase"]])
    modelos = modelos or {
        "avance2 (1 vista, umbral 0.60)": (os.path.join(RAIZ, "modelos", "vision_avance2.onnx"), ("estirar",), 0.60),
        "final vigente (2 vistas, umbral 0.60)": (os.path.join(RAIZ, "modelos", "vision_avance2.onnx"), ("estirar", "recorte"), 0.60),
    }
    filas, detalle = [], []
    for nombre, (ruta, vistas, umbral) in modelos.items():
        P = probabilidades(ClasificadorDocumentos(ruta, vistas=vistas), df["ruta"])
        filas.append({"modelo": nombre, "subconjunto": "todas", **metricas(P, y, umbral)})
        for col in ("clase", "grupo", "condicion"):
            r = resumen_por(df, P, y, umbral, col)
            for _, f in r.iterrows():
                filas.append({"modelo": nombre, "subconjunto": f"{col}={f[col]}", **{k: f[k] for k in r.columns if k != col}})
        for (_, f), p in zip(df.iterrows(), P):
            detalle.append({"modelo": nombre, **f.to_dict(), "predicho": CLASES_VISION[int(p.argmax())], "confianza": round(float(p.max()), 3)})
    out = pd.DataFrame(filas)
    out.to_csv(os.path.join(RESULTADOS, "fotos_reales_evaluacion.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(detalle).to_csv(os.path.join(RESULTADOS, "fotos_reales_detalle.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(out.to_string(index=False))
    return out


def particiones(df):
    """Tres particiones por documento físico: {A1, B1}, {A2, B2}, {A3, B3}; distractores O-1..O-6 de dos en dos;
    objetos por tercios según el orden de captura."""
    fold = []
    for _, f in df.iterrows():
        c = f["codigo"]
        if c == "OBJETOS":
            fold.append(int(os.path.basename(f["ruta"])[:2]) % 3)
        elif c.startswith("O-"):
            fold.append((int(c[-1]) - 1) % 3)
        else:
            fold.append(int(c[-1]) - 1)
    return np.array(fold)


def ajustar_fino(rutas_reales, clases_reales, epocas, salida_pt=None, repeticiones=4, extra=None):
    """Parte del modelo del Avance 2 y ajusta los últimos bloques con fotos reales y una muestra del conjunto sintético."""
    import random
    import torch
    import torch.nn as nn
    from efficientnet_pytorch import EfficientNet
    from torch.utils.data import ConcatDataset, DataLoader
    from entrenar_vision import ConjuntoImagenes, transformaciones
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    sint = pd.read_csv(os.path.join(RAIZ, "datos", "vision", "manifiesto.csv"))
    sint = sint[sint["particion"] == "entrenamiento"].groupby("clase").sample(n=80, random_state=42)
    reales = pd.DataFrame({"ruta": [os.path.join(RAIZ, r) for r in rutas_reales], "clase": clases_reales})
    t_ent, _ = transformaciones("avance2")
    partes = [ConjuntoImagenes(sint, t_ent)]
    if len(reales):
        partes += [ConjuntoImagenes(reales, t_ent)] * repeticiones
    for rutas_e, clases_e, rep_e in (extra or []):  # (rutas, clases, repeticiones) de otros conjuntos reales
        if len(rutas_e):
            df_e = pd.DataFrame({"ruta": [os.path.join(RAIZ, r) for r in rutas_e], "clase": list(clases_e)})
            partes += [ConjuntoImagenes(df_e, t_ent)] * rep_e
    datos = ConcatDataset(partes)
    carga = DataLoader(datos, batch_size=32, shuffle=True, num_workers=2)
    modelo = EfficientNet.from_name("efficientnet-b0", num_classes=4)
    modelo.load_state_dict(torch.load(os.path.join(RAIZ, "modelos", "vision_avance2.pt")))
    for p in modelo.parameters():
        p.requires_grad = False
    entrenables = [modelo._fc, modelo._blocks[-3:], modelo._conv_head, modelo._bn1]
    for m in entrenables:
        for p in m.parameters():
            p.requires_grad = True
    opt = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    perdida = nn.CrossEntropyLoss(label_smoothing=0.05)
    for e in range(epocas):
        modelo.eval()
        for m in entrenables:
            m.train()
        tot = 0.0
        for x, yb in carga:
            l = perdida(modelo(x), yb); opt.zero_grad(); l.backward(); opt.step(); tot += l.item()
        print(f"  época {e + 1}: pérdida {tot / len(carga):.3f}", flush=True)
    modelo.eval(); modelo.set_swish(memory_efficient=False)
    ruta_onnx = (salida_pt or tempfile.mktemp(suffix=".pt")).replace(".pt", ".onnx")
    if salida_pt:
        torch.save(modelo.state_dict(), salida_pt)
    torch.onnx.export(modelo, torch.randn(1, 3, 224, 224), ruta_onnx, input_names=["imagen"], output_names=["logits"],
                      dynamic_axes={"imagen": {0: "lote"}, "logits": {0: "lote"}}, opset_version=17, dynamo=False)
    return ruta_onnx


def elegir_umbral(P, y, maximo=0.05):
    for u in np.round(np.arange(0.40, 0.96, 0.01), 2):
        if (((P.argmax(1) != y) & (P.max(1) >= u)).mean()) <= maximo:
            return float(u)
    return 0.95


def ajustar(epocas):
    df = pd.read_csv(os.path.join(DESTINO, "manifiesto.csv"))
    y = np.array([CLASES_VISION.index(c) for c in df["clase"]])
    folds = particiones(df)
    P_cv = np.zeros((len(df), 4))
    for k in range(3):
        ent, pru = folds != k, folds == k
        print(f"Partición {k + 1}: {ent.sum()} fotos reales para ajustar, {pru.sum()} para probar", flush=True)
        ruta = ajustar_fino(df["ruta"][ent].tolist(), df["clase"][ent].tolist(), epocas)
        P_cv[pru] = probabilidades(ClasificadorDocumentos(ruta, vistas=("estirar", "recorte")), df["ruta"][pru])
    umbral = elegir_umbral(P_cv, y)
    filas = [{"modelo": "ajuste fino con fotos (validación cruzada por documento)", "subconjunto": "todas", **metricas(P_cv, y, umbral)}]
    for col in ("clase", "grupo", "condicion"):
        r = resumen_por(df, P_cv, y, umbral, col)
        for _, f in r.iterrows():
            filas.append({"modelo": "ajuste fino (CV por documento)", "subconjunto": f"{col}={f[col]}", **{c: f[c] for c in r.columns if c != col}})
    out = pd.DataFrame(filas)
    out.to_csv(os.path.join(RESULTADOS, "fotos_reales_ajuste_cv.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))
    print(f"Umbral elegido con las predicciones de validación cruzada: {umbral}")
    print("Entrenando el modelo final con todas las fotos reales...", flush=True)
    ruta = ajustar_fino(df["ruta"].tolist(), df["clase"].tolist(), epocas, os.path.join(RAIZ, "modelos", "clasificador_vision_fotos.pt"))
    json.dump({"umbral_cv": umbral, "epocas": epocas, "fotos": len(df)}, open(os.path.join(RESULTADOS, "fotos_reales_ajuste_config.json"), "w"), indent=1)
    print("Exportado", ruta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paso", choices=["importar", "evaluar", "ajustar"])
    ap.add_argument("origen", nargs="?")
    ap.add_argument("--epocas", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(RESULTADOS, exist_ok=True)
    if a.paso == "importar":
        importar(a.origen)
    elif a.paso == "evaluar":
        evaluar()
    else:
        ajustar(a.epocas)
