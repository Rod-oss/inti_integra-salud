"""Ajuste fino del clasificador visual con imágenes reales y validación cruzada por grupos.

Fuentes reales: recetas de Kaggle (receta_previa; las que no son recetas, como otro), documentos médicos con ruido de
Kaggle (otro) y, si ya existen, las fotos con celular de los documentos impresos (datos/vision/fotos_reales).
Particiones: 3, por grupo (imágenes casi idénticas juntas; las fotos del celular por papel físico). Las recetas
dudosas no se usan para entrenar ni para elegir el umbral.

También se mide en la prueba sintética del Avance 2 y en la prueba realista sintética para detectar regresiones.
Uso:  python -m evaluacion.ajuste_real [--epocas 4]
"""
import argparse, json, os, shutil, sys
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from evaluacion.fotos_reales import ajustar_fino, elegir_umbral, metricas, probabilidades  # noqa: E402
from inti.vision import CLASES_VISION, ClasificadorDocumentos  # noqa: E402

RES = os.path.join(RAIZ, "evaluacion", "resultados")
# (subconjunto, repeticiones por época): equilibra clases con pocas imágenes reales
FUENTES_REALES = [("recetas_reales", 3), ("no_recetas_kaggle", 3), ("facturas_hospital", 1), ("resumenes_alta", 1),
                  ("credenciales_midv500", 1), ("laboratorio_real", 1)]


def cargar():
    ext = pd.read_csv(os.path.join(RAIZ, "datos", "vision", "externos", "manifiesto.csv"))
    ext["subconjunto"] = np.select([ext["fuente"] == "kaggle_midv500", ext["fuente"] == "kaggle_laboratorio",
                                    ext["estado"] == "receta", ext["estado"] == "dudosa", ext["estado"] == "no_receta",
                                    ext["nota"] == "bills"],
                                   ["credenciales_midv500", "laboratorio_real", "recetas_reales", "recetas_dudosas",
                                    "no_recetas_kaggle", "facturas_hospital"], "resumenes_alta")
    partes = [ext]
    ruta_fotos = os.path.join(RAIZ, "datos", "vision", "fotos_reales", "manifiesto.csv")
    if os.path.exists(ruta_fotos):
        f = pd.read_csv(ruta_fotos)
        f["grupo"] = np.where(f["codigo"] == "OBJETOS", "obj_" + f["ruta"].str[-6:-4], "papel_" + f["codigo"])
        f["subconjunto"] = "fotos_celular_" + f["clase"]
        partes.append(f)
    df = pd.concat(partes, ignore_index=True)
    rng = np.random.default_rng(42)
    grupos = np.array(sorted(df["grupo"].unique()), dtype=object); rng.shuffle(grupos)
    asignacion = {g: i % 3 for i, g in enumerate(grupos)}
    df["fold"] = df["grupo"].map(asignacion)
    return df


def main(epocas):
    df = cargar()
    print(df.groupby(["subconjunto", "fold"]).size().unstack(fill_value=0))
    y = np.array([CLASES_VISION.index(c) for c in df["clase"]])
    sint = pd.read_csv(os.path.join(RAIZ, "datos", "vision", "manifiesto.csv")); sint = sint[sint["particion"] == "prueba"]
    real_s = pd.read_csv(os.path.join(RAIZ, "datos", "vision", "realista", "manifiesto.csv")); real_s = real_s[real_s["particion"] == "prueba"]
    y_s = np.array([CLASES_VISION.index(c) for c in sint["clase"]]); y_r = np.array([CLASES_VISION.index(c) for c in real_s["clase"]])
    vistas = {"1 vista": ("estirar",), "2 vistas": ("estirar", "recorte")}
    P_cv = {v: np.zeros((len(df), 4)) for v in vistas}
    regresion = []
    for k in range(3):
        ent = (df["fold"] != k) & (df["subconjunto"] != "recetas_dudosas")
        pru = (df["fold"] == k).values
        e = df[ent]
        extra = [(e[e["subconjunto"] == s]["ruta"].tolist(), e[e["subconjunto"] == s]["clase"].tolist(), rep)
                 for s, rep in FUENTES_REALES]
        cel = e[e["subconjunto"].str.startswith("fotos_celular")]
        print(f"Partición {k + 1}: entrenamiento real {len(e)} imágenes, prueba {pru.sum()}", flush=True)
        ruta = ajustar_fino(cel["ruta"].tolist(), cel["clase"].tolist(), epocas, repeticiones=4, extra=extra)
        for nv, v in vistas.items():
            m = ClasificadorDocumentos(ruta, vistas=v)
            P_cv[nv][pru] = probabilidades(m, df["ruta"][pru])
            for nombre, d, yy in [("prueba sintética Avance 2", sint, y_s), ("prueba realista sintética", real_s, y_r)]:
                regresion.append({"fold": k + 1, "vistas": nv, "conjunto": nombre, **metricas(probabilidades(m, d["ruta"]), yy, 0.60)})
    filas = []
    for nv in vistas:
        sel = (df["subconjunto"] != "recetas_dudosas").values
        u = elegir_umbral(P_cv[nv][sel], y[sel])
        for sub in ["todas"] + sorted(df["subconjunto"].unique()):
            idx = np.where(df["subconjunto"].ne("recetas_dudosas") if sub == "todas" else df["subconjunto"] == sub)[0]
            filas.append({"vistas": nv, "umbral_cv": u, "subconjunto": sub, **metricas(P_cv[nv][idx], y[idx], u),
                          "predicciones": pd.Series([CLASES_VISION[i] for i in P_cv[nv][idx].argmax(1)]).value_counts().to_dict()})
    out = pd.DataFrame(filas)
    # Probabilidades fuera de partición para revisar otros umbrales sin reentrenar
    np.savez_compressed(os.path.join(RES, "ajuste_real_probabilidades_cv.npz"), y=y, subconjunto=df["subconjunto"].values.astype(str),
                        **{nv.replace(" ", "_"): P_cv[nv] for nv in vistas})
    barrido = []
    for nv in vistas:
        sel = (df["subconjunto"] != "recetas_dudosas").values
        for uu in [0.40, 0.50, 0.60, 0.70]:
            barrido.append({"vistas": nv, "umbral": uu, **metricas(P_cv[nv][sel], y[sel], uu)})
    pd.DataFrame(barrido).to_csv(os.path.join(RES, "ajuste_real_barrido_umbral.csv"), index=False, encoding="utf-8-sig")
    reg = pd.DataFrame(regresion).groupby(["vistas", "conjunto"]).mean(numeric_only=True).drop(columns="fold").round(3)
    out.to_csv(os.path.join(RES, "ajuste_real_cv.csv"), index=False, encoding="utf-8-sig")
    reg.to_csv(os.path.join(RES, "ajuste_real_regresion.csv"), encoding="utf-8-sig")
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 90)
    print(out.to_string(index=False)); print(reg)
    mejor = max(vistas, key=lambda nv: out[(out["vistas"] == nv) & (out["subconjunto"] == "todas")]["accuracy"].iloc[0])
    u = float(out[(out["vistas"] == mejor) & (out["subconjunto"] == "todas")]["umbral_cv"].iloc[0])
    print(f"Elegido por validación cruzada: {mejor}, umbral {u}. Entrenando el modelo final con todas las imágenes reales...", flush=True)
    e = df[df["subconjunto"] != "recetas_dudosas"]
    extra = [(e[e["subconjunto"] == s]["ruta"].tolist(), e[e["subconjunto"] == s]["clase"].tolist(), rep)
             for s, rep in FUENTES_REALES]
    cel = e[e["subconjunto"].str.startswith("fotos_celular")]
    salida_pt = os.path.join(RAIZ, "modelos", "vision_ajuste_real.pt")
    ruta = ajustar_fino(cel["ruta"].tolist(), cel["clase"].tolist(), epocas, salida_pt, repeticiones=4, extra=extra)
    json.dump({"vistas": list(vistas[mejor]), "umbral": u, "epocas": epocas, "imagenes_reales": int(len(e)),
               "fotos_celular": int(len(cel))}, open(os.path.join(RES, "ajuste_real_config.json"), "w"), indent=1)
    print("Exportado", ruta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epocas", type=int, default=4)
    main(ap.parse_args().epocas)
