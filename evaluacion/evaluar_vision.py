"""Evaluación del clasificador visual: prueba sintética del Avance 2, prueba de estrés y prueba realista nueva.

Compara el modelo reproducido del Avance 2 con el modelo de aumento reforzado. En la validación realista
(43 imágenes, separadas de la prueba) se ajustan la temperatura de calibración y el umbral de abstención.
La prueba realista (106 imágenes) se usa una sola vez por modelo.

Uso:  python -m evaluacion.evaluar_vision
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "entrenamiento"))
from inti.vision import CLASES_VISION, ClasificadorDocumentos, abrir_imagen, evaluar_calidad, preprocesar  # noqa: E402

SALIDA = os.path.join(RAIZ, "evaluacion", "resultados")
os.makedirs(SALIDA, exist_ok=True)


def construir_estres(n=30):
    """Prueba de estrés del Avance 2 (celda B5), mismas semillas."""
    import torch
    import torchvision.transforms as T
    from generador_documentos import FUENTES, GENERADORES, fotografiar
    carpeta = os.path.join(RAIZ, "datos", "vision", "estres")
    manifiesto = os.path.join(carpeta, "manifiesto.csv")
    if os.path.exists(manifiesto):
        return pd.read_csv(manifiesto)
    rng, filas = np.random.default_rng(42 + 99), []
    torch.manual_seed(42)
    for clase in CLASES_VISION:
        os.makedirs(f"{carpeta}/{clase}", exist_ok=True)
        for j in range(n):
            img = fotografiar(GENERADORES[clase](rng, FUENTES["prueba"][0]), rng)
            arr = np.asarray(img).astype(float) * rng.uniform(0.45, 0.7)
            img = Image.fromarray(np.clip(arr + rng.normal(0, 12, arr.shape), 0, 255).astype(np.uint8))
            img = T.RandomPerspective(distortion_scale=0.45, p=1.0, fill=60)(img)
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(1.8, 3.0)))
            ruta = f"{carpeta}/{clase}/estres_{j:03d}.jpg"
            img.save(ruta, quality=int(rng.integers(20, 40)))
            filas.append({"ruta": ruta, "clase": clase, "condicion": "estres", "fuente": "sintetico"})
    df = pd.DataFrame(filas); df.to_csv(manifiesto, index=False)
    return df


def predecir(modelo, rutas):
    filas = []
    for r in rutas:
        ruta = r if os.path.isabs(r) else os.path.join(RAIZ, r)
        img = abrir_imagen(open(ruta, "rb").read())
        logits = modelo.sesion.run(None, {modelo.entrada: preprocesar(img)})[0][0]
        filas.append({"logits": logits, **evaluar_calidad(img)})
    return filas


def softmax(z, t=1.0):
    z = np.asarray(z) / t
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    total = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total


def ajustar_temperatura(logits, y):
    mejores = []
    for t in np.round(np.arange(0.5, 5.01, 0.05), 2):
        p = softmax(logits, t)
        mejores.append((-np.log(p[np.arange(len(y)), y] + 1e-9).mean(), t))
    return min(mejores)[1]


def elegir_umbral(probs, y, max_error_silencioso=0.05):
    """Umbral más bajo cuya tasa de error silencioso (equivocado y aceptado) no supera el máximo en validación."""
    for u in np.round(np.arange(0.40, 0.96, 0.01), 2):
        acept = probs.max(1) >= u
        silencioso = ((probs.argmax(1) != y) & acept).mean()
        if silencioso <= max_error_silencioso:
            return float(u)
    return 0.95


def metricas(probs, y, umbral):
    pred, conf = probs.argmax(1), probs.max(1)
    acept = conf >= umbral
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    return {"n": len(y), "accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "cobertura": acept.mean(), "accuracy_aceptadas": (pred[acept] == y[acept]).mean() if acept.any() else np.nan,
            "error_silencioso": ((pred != y) & acept).mean(), "ece": ece(probs, y),
            **{f"recall_{c}": r[i] for i, c in enumerate(CLASES_VISION)}}


def main():
    sint = pd.read_csv(os.path.join(RAIZ, "datos", "vision", "manifiesto.csv"))
    sint = sint[sint["particion"] == "prueba"].assign(condicion="sintetica")
    estres = construir_estres()
    real = pd.read_csv(os.path.join(RAIZ, "datos", "vision", "realista", "manifiesto.csv"))
    val_r, pru_r = real[real["particion"] == "validacion"], real[real["particion"] == "prueba"]
    y = lambda df: np.array([CLASES_VISION.index(c) for c in df["clase"]])

    resumen, detalle, configs = [], [], {}
    for nombre in ["avance2", "reforzado"]:
        ruta = os.path.join(RAIZ, "modelos", f"vision_{nombre}.onnx")
        if not os.path.exists(ruta):
            print("Falta", ruta); continue
        modelo = ClasificadorDocumentos(ruta, vistas=("estirar",))
        lg = {k: np.array([f["logits"] for f in predecir(modelo, df["ruta"])]) for k, df in
              [("sintetica", sint), ("estres", estres), ("val_realista", val_r), ("realista", pru_r)]}
        t = ajustar_temperatura(lg["val_realista"], y(val_r))
        u_cal = elegir_umbral(softmax(lg["val_realista"], t), y(val_r))
        configs[nombre] = {"temperatura": t, "umbral": u_cal}
        for conj, df in [("sintetica", sint), ("estres", estres), ("realista", pru_r)]:
            for etiqueta, temp, umbral in [("sin calibrar, umbral 0.60", 1.0, 0.60), (f"calibrado T={t}, umbral {u_cal}", t, u_cal)]:
                m = metricas(softmax(lg[conj], temp), y(df), umbral)
                resumen.append({"modelo": nombre, "conjunto": conj, "configuracion": etiqueta, **m})
            probs = softmax(lg[conj], t)
            for (_, fila), pr in zip(df.iterrows(), probs):
                detalle.append({"modelo": nombre, "conjunto": conj, "ruta": fila["ruta"], "clase": fila["clase"],
                                "condicion": fila.get("condicion"), "fuente": fila.get("fuente"),
                                "predicho": CLASES_VISION[int(pr.argmax())], "confianza": float(pr.max()),
                                "aceptada": bool(pr.max() >= u_cal)})
        cm = confusion_matrix(y(pru_r), softmax(lg["realista"], t).argmax(1), labels=range(4))
        pd.DataFrame(cm, index=CLASES_VISION, columns=CLASES_VISION).to_csv(os.path.join(SALIDA, f"vision_matriz_realista_{nombre}.csv"))

    df_res = pd.DataFrame(resumen)
    df_res.round(3).to_csv(os.path.join(SALIDA, "vision_comparacion.csv"), index=False, encoding="utf-8-sig")
    df_det = pd.DataFrame(detalle)
    df_det.to_csv(os.path.join(SALIDA, "vision_detalle.csv"), index=False, encoding="utf-8-sig")
    # Versión final: modelo del Avance 2 con dos vistas (imagen completa y recorte central), elegida en la
    # validación realista con el criterio de mayor exactitud y error silencioso de 5 % o menos; umbral 0.60.
    final = ClasificadorDocumentos(os.path.join(RAIZ, "modelos", "vision_avance2.onnx"), umbral=0.60)
    for conj, df in [("sintetica", sint), ("estres", estres), ("realista", pru_r)]:
        probs = np.array([final.probabilidades(abrir_imagen(open(r if os.path.isabs(r) else os.path.join(RAIZ, r), "rb").read()))
                          for r in df["ruta"]])
        resumen.append({"modelo": "final (avance2 + 2 vistas)", "conjunto": conj, "configuracion": "umbral 0.60",
                        **metricas(probs, y(df), 0.60)})
        for (_, fila), pr in zip(df.iterrows(), probs):
            detalle.append({"modelo": "final", "conjunto": conj, "ruta": fila["ruta"], "clase": fila["clase"],
                            "condicion": fila.get("condicion"), "fuente": fila.get("fuente"),
                            "predicho": CLASES_VISION[int(pr.argmax())], "confianza": float(pr.max()), "aceptada": bool(pr.max() >= 0.60)})
        if conj == "realista":
            cm = confusion_matrix(y(df), probs.argmax(1), labels=range(4))
            pd.DataFrame(cm, index=CLASES_VISION, columns=CLASES_VISION).to_csv(os.path.join(SALIDA, "vision_matriz_realista_final.csv"))
    df_res = pd.DataFrame(resumen); df_det = pd.DataFrame(detalle)
    df_res.round(3).to_csv(os.path.join(SALIDA, "vision_comparacion.csv"), index=False, encoding="utf-8-sig")
    df_det.to_csv(os.path.join(SALIDA, "vision_detalle.csv"), index=False, encoding="utf-8-sig")
    json.dump(configs, open(os.path.join(SALIDA, "vision_calibracion.json"), "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(df_res.round(3).to_string(index=False))
    r = df_det[df_det["conjunto"] == "realista"].assign(correcto=lambda d: d["clase"] == d["predicho"])
    print("\nExactitud por condición (prueba realista):")
    print(r.pivot_table(index="condicion", columns="modelo", values="correcto", aggfunc="mean").round(2))
    print("\nExactitud por clase y fuente (prueba realista):")
    print(r.pivot_table(index=["clase", "fuente"], columns="modelo", values="correcto", aggfunc="mean").round(2))
    print("\nCalibración:", configs)


if __name__ == "__main__":
    main()
