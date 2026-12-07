"""Experimento de detección fuera de dominio: Avance 2 (línea base) frente a las variantes del proyecto final.

Uso:  python -m evaluacion.experimento_fuera_dominio
Salidas: evaluacion/resultados/fuera_dominio_*.csv, huella_pruebas.json y el modelo final en modelos/.
Los conjuntos de prueba no intervienen en ningún ajuste: los umbrales se eligen con validación cruzada.
"""
import hashlib
import itertools
import json
import os
import sys
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "entrenamiento"))

from inti.conocimiento import RESPUESTAS  # noqa: E402
from inti.nlp import CLASE_FUERA, ClasificadorIntenciones, ConfigCompuerta, crear_detector, crear_pipeline, vocabulario_dominio  # noqa: E402
import datos_texto_v2 as v2  # noqa: E402
import datos_texto_final as fin  # noqa: E402

SEMILLA = 42
SALIDA = os.path.join(RAIZ, "evaluacion", "resultados")
os.makedirs(SALIDA, exist_ok=True)


def aplanar(bloque):
    filas = []
    for intencion, frases in bloque.items():
        for f in frases:
            texto = f[0] if isinstance(f, tuple) else f
            filas.append((texto, intencion))
    return filas


DES = aplanar(v2.DESARROLLO)
PRU_A2 = aplanar(v2.PRUEBA)
OOD_CAL_A2 = [(t, CLASE_FUERA) for t in v2.FUERA_DOMINIO["calibracion"]]
OOD_PRU_A2 = [(t, CLASE_FUERA) for t in v2.FUERA_DOMINIO["prueba"]]
OOD_ENT = [(t, CLASE_FUERA) for frases in fin.FUERA_DOMINIO_ENTRENAMIENTO.values() for t in frases]
OOD_PRU_FIN = [(t, CLASE_FUERA) for frases in fin.PRUEBA_FINAL_FUERA_DOMINIO.values() for t in frases]
DOM_PRU_FIN = aplanar(fin.PRUEBA_FINAL_DOMINIO)
TEXTOS_CONOCIMIENTO = list(RESPUESTAS.values())


def huella_pruebas():
    contenido = json.dumps({"ood_final": OOD_PRU_FIN, "dominio_final": DOM_PRU_FIN,
                            "ambiguos": [(t, sorted(s)) for t, s in fin.PRUEBA_AMBIGUOS],
                            "prueba_a2": PRU_A2, "ood_prueba_a2": OOD_PRU_A2}, ensure_ascii=False, sort_keys=True)
    h = hashlib.sha256(contenido.encode("utf-8")).hexdigest()
    json.dump({"sha256": h, "n_ood_final": len(OOD_PRU_FIN), "n_dominio_final": len(DOM_PRU_FIN),
               "n_ambiguos": len(fin.PRUEBA_AMBIGUOS), "n_prueba_a2": len(PRU_A2), "n_ood_prueba_a2": len(OOD_PRU_A2)},
              open(os.path.join(SALIDA, "huella_pruebas.json"), "w"), indent=1)
    return h


def control_fuga():
    """Similitud máxima de cada frase de prueba fuera de dominio con las de entrenamiento (n-gramas de caracteres)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from inti.texto import normalizar_texto
    ent = [t for t, _ in DES + OOD_ENT + OOD_CAL_A2]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([normalizar_texto(t) for t in ent])
    sim = cosine_similarity(vec.transform([normalizar_texto(t) for t, _ in OOD_PRU_FIN]),
                            vec.transform([normalizar_texto(t) for t in ent])).max(axis=1)
    return float(sim.mean()), int((sim >= 0.9).sum())


def resultados_conjunto(clf, filas, nombre, dentro):
    regs = []
    for texto, real in filas:
        d = clf.decidir(texto)
        regs.append({"conjunto": nombre, "texto": texto, "real": real, "decision": d["decision"],
                     "intencion": d["intencion"], "motivo": d["motivo"], "confianza": d["confianza"],
                     "correcto": (d["decision"] == "aceptar" and d["intencion"] == real) if dentro
                     else d["decision"] != "aceptar"})
    return regs


def metricas(df):
    dentro = df[df["real"] != CLASE_FUERA]
    fuera = df[df["real"] == CLASE_FUERA]
    m = {}
    if len(dentro):
        m["aceptacion_correcta_dominio"] = (dentro["correcto"]).mean()
        m["aceptacion_incorrecta_dominio"] = ((dentro["decision"] == "aceptar") & ~dentro["correcto"]).mean()
        m["no_atendidos_dominio"] = (dentro["decision"] != "aceptar").mean()
        m["aclaraciones_dominio"] = (dentro["decision"] == "aclarar").mean()
    if len(fuera):
        m["falsa_aceptacion_fuera"] = (fuera["decision"] == "aceptar").mean()
        m["rechazo_explicito_fuera"] = (fuera["decision"] == "fuera_dominio").mean()
        m["fallback_o_aclaracion_fuera"] = fuera["decision"].isin(["fallback", "aclarar"]).mean()
    return m


def probabilidades_oof(textos, etiquetas, balancear):
    """Probabilidades fuera de muestra y vocabulario de cada partición (solo con frases de entrenamiento)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    probs, vocabs = [None] * len(textos), [None] * len(textos)
    textos, etiquetas = np.array(textos, dtype=object), np.array(etiquetas)
    for ent, val in cv.split(textos, etiquetas):
        pipe = crear_pipeline(SEMILLA, balancear).fit(list(textos[ent]), list(etiquetas[ent]))
        voc = vocabulario_dominio([t for t, e in zip(textos[ent], etiquetas[ent]) if e != CLASE_FUERA], TEXTOS_CONOCIMIENTO)
        for i, p in zip(val, pipe.predict_proba(list(textos[val]))):
            probs[i] = dict(zip(pipe.classes_, p))
            vocabs[i] = voc
    return probs, vocabs


def probabilidades_oof_dos_etapas(textos, etiquetas):
    """Validación cruzada de la versión de dos etapas: clasificador de intenciones entrenado solo con frases del
    dominio de cada partición y detector binario entrenado con todas las frases de la partición."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    probs, vocabs = [None] * len(textos), [None] * len(textos)
    textos, etiquetas = np.array(textos, dtype=object), np.array(etiquetas)
    binarias = np.where(etiquetas == CLASE_FUERA, CLASE_FUERA, "dentro")
    for ent, val in cv.split(textos, etiquetas):
        dentro = [i for i in ent if etiquetas[i] != CLASE_FUERA]
        intenciones = crear_pipeline(SEMILLA).fit(list(textos[dentro]), list(etiquetas[dentro]))
        detector = crear_detector(SEMILLA).fit(list(textos[ent]), list(binarias[ent]))
        voc = vocabulario_dominio(list(textos[dentro]), TEXTOS_CONOCIMIENTO)
        col = list(detector.classes_).index(CLASE_FUERA)
        for i, p, q in zip(val, intenciones.predict_proba(list(textos[val])), detector.predict_proba(list(textos[val]))):
            probs[i] = {**dict(zip(intenciones.classes_, p)), CLASE_FUERA: float(q[col]), "__dos_etapas__": True}
            vocabs[i] = voc
    return probs, vocabs


def evaluar_oof(textos, etiquetas, probs, vocabs, config):
    """Utilidad en validación cruzada: +1 acierto, +0.5 aclaración que incluye la intención real,
    -1 aceptación equivocada o de un mensaje fuera de dominio, 0 fallback o rechazo."""
    u_dom, u_fuera, acept_dom, acept_fuera, n_dom, n_fuera, aclar = 0, 0, 0, 0, 0, 0, 0
    for t, e, p, v in zip(textos, etiquetas, probs, vocabs):
        d = _Fijo(replace(config, vocabulario=v)).decidir(t, p)
        if e == CLASE_FUERA:
            n_fuera += 1
            if d["decision"] == "aceptar":
                acept_fuera += 1; u_fuera -= 1
        else:
            n_dom += 1
            if d["decision"] == "aceptar":
                ok = d["intencion"] == e; acept_dom += ok; u_dom += 1 if ok else -1
            elif d["decision"] == "aclarar":
                aclar += 1; u_dom += 0.5 if e in d["opciones"] else -0.5
    return {"aceptacion_dominio": acept_dom / n_dom, "falsa_aceptacion_fuera": acept_fuera / n_fuera,
            "aclaraciones_dominio": aclar / n_dom, "U": u_dom / n_dom + u_fuera / n_fuera}


class _Fijo(ClasificadorIntenciones):
    """Clasificador sin pipeline, para evaluar la compuerta con probabilidades precalculadas."""
    def __init__(self, config):
        self.config = config


def main():
    h = huella_pruebas()
    sim_media, sim_altas = control_fuga()
    print(f"Huella de los conjuntos de prueba: {h[:16]}... | similitud media prueba fuera vs entrenamiento: "
          f"{sim_media:.2f}, frases con 0.9 o más: {sim_altas}")
    print(f"Entrenamiento: {len(DES)} del dominio, {len(OOD_ENT)} + {len(OOD_CAL_A2)} fuera de dominio | "
          f"Prueba: {len(PRU_A2)} + {len(DOM_PRU_FIN)} del dominio, {len(OOD_PRU_A2)} + {len(OOD_PRU_FIN)} fuera, "
          f"{len(fin.PRUEBA_AMBIGUOS)} ambiguos")

    # Línea base: Avance 2 reproducido (8 clases, umbral único de Youden)
    X_des, y_des = [t for t, _ in DES], [e for _, e in DES]
    probs_base, _ = probabilidades_oof(X_des, y_des, balancear=False)
    base = crear_pipeline(SEMILLA).fit(X_des, y_des)
    p_dentro = np.array([max(p.values()) for p in probs_base])
    p_fuera = base.predict_proba([t for t, _ in OOD_CAL_A2]).max(axis=1)
    umbrales = np.round(np.arange(0.15, 0.81, 0.01), 2)
    youden = [(p_dentro >= u).mean() - (p_fuera >= u).mean() for u in umbrales]
    u_base = float(umbrales[int(np.argmax(youden))])
    cfg_base = ConfigCompuerta(umbral=u_base, usar_clase_fuera=False, usar_vocabulario=False, usar_aclaracion=False)
    variantes = {"V0 Avance 2 (umbral único)": ClasificadorIntenciones(base, cfg_base)}
    print(f"V0 umbral reproducido: {u_base:.2f}")

    # Proyecto final: clase fuera_dominio entrenada con temas A y ajuste por validación cruzada
    ENT = DES + OOD_ENT + OOD_CAL_A2
    X, y = [t for t, _ in ENT], [e for _, e in ENT]
    probs, vocabs = probabilidades_oof(X, y, balancear=True)
    final = crear_pipeline(SEMILLA, balancear=True).fit(X, y)
    vocab_final = vocabulario_dominio(X_des, TEXTOS_CONOCIMIENTO)

    # Cada variante agrega un mecanismo y se ajusta por validación cruzada con la misma función de utilidad
    def buscar(nombre, rejilla):
        filas = []
        for valores in itertools.product(*rejilla.values()):
            cfg = ConfigCompuerta(**dict(zip(rejilla.keys(), valores)))
            r = evaluar_oof(X, y, probs, vocabs, cfg)
            r.update(dict(zip(rejilla.keys(), valores))); r["variante"] = nombre
            filas.append(r)
        df = pd.DataFrame(filas).sort_values("U", ascending=False)
        mejor = df.iloc[0]
        print(f"{nombre}: U={mejor['U']:.3f} | aceptación dominio {mejor['aceptacion_dominio']:.3f} | "
              f"falsa aceptación fuera {mejor['falsa_aceptacion_fuera']:.3f} | aclaraciones {mejor['aclaraciones_dominio']:.3f}")
        return df, ConfigCompuerta(**{k: (bool(mejor[k]) if isinstance(rejilla[k][0], bool) else float(mejor[k]))
                                      for k in rejilla})

    umbrales = list(np.round(np.arange(0.20, 0.71, 0.04), 2))
    base_r = {"umbral": umbrales, "umbral_fuera": [0.0, 0.4, 0.5, 0.6, 0.7], "usar_vocabulario": [False],
              "usar_aclaracion": [False]}
    voc_r = dict(base_r, usar_vocabulario=[True], proporcion_desconocida=[0.25, 0.34, 0.5, 0.67],
                 umbral_confianza_alta=[0.7, 0.8, 0.9, 1.01])
    df1, cfg1 = buscar("V1", base_r)
    df2, cfg2 = buscar("V2", voc_r)
    acl_r = dict(voc_r, usar_aclaracion=[True], margen_aclarar=[0.05, 0.1, 0.15, 0.2],
                 umbral_seguro=[0.5, 0.6, 0.7, 0.8], umbral_aclarar=[0.2, 0.3],
                 umbral=[cfg2.umbral], umbral_fuera=[cfg2.umbral_fuera], proporcion_desconocida=[cfg2.proporcion_desconocida],
                 umbral_confianza_alta=[cfg2.umbral_confianza_alta])
    df3, cfg3 = buscar("V3", acl_r)
    pd.concat([df1, df2, df3]).round(3).to_csv(os.path.join(SALIDA, "fuera_dominio_busqueda_cv.csv"), index=False,
                                               encoding="utf-8-sig")
    cfg2 = replace(cfg2, vocabulario=vocab_final); cfg3 = replace(cfg3, vocabulario=vocab_final)
    for nombre, cfg in [("V1", cfg1), ("V2", cfg2), ("V3", cfg3)]:
        print(nombre, {k: v for k, v in cfg.__dict__.items() if k != "vocabulario"})
    variantes["V1 clase fuera_dominio + umbral"] = ClasificadorIntenciones(final, cfg1)
    variantes["V2 V1 + vocabulario desconocido"] = ClasificadorIntenciones(final, cfg2)
    variantes["V3 V2 + aclaración"] = ClasificadorIntenciones(final, cfg3)

    # V4 y V5: dos etapas (detector binario de dominio + clasificador de 8 intenciones del Avance 2).
    # Criterio de aceptación: la configuración elegida maximiza la utilidad en validación cruzada entre las que
    # no rompen la matriz de regresión de los Avances 1 y 2 (pruebas/casos_regresion.py, P01 a P42).
    probs, vocabs = probabilidades_oof_dos_etapas(X, y)
    detector = crear_detector(SEMILLA).fit(X, [CLASE_FUERA if e == CLASE_FUERA else "dentro" for e in y])
    from inti.agente import AgenteInti, crear_sesion
    from pruebas.casos_regresion import CASOS, SESION_COMPARTIDA
    regresion = [c for c in CASOS if int(c[0][1:]) <= 42]

    def fallos_regresion(cfg):
        ag = AgenteInti(ClasificadorIntenciones(base, replace(cfg, vocabulario=vocab_final), detector), None)
        comp, n = crear_sesion(), 0
        for id_, esperadas, entrada, fragmento in regresion:
            r = ag.turno(comp if id_ in SESION_COMPARTIDA else crear_sesion(), entrada)
            n += not (r["intencion"] in esperadas and fragmento in r["respuesta"])
        return n

    def buscar_con_regresion(nombre, rejilla, top=400):
        df, _ = buscar(nombre, rejilla)
        for _, fila in df.head(top).iterrows():
            cfg = ConfigCompuerta(**{k: (bool(fila[k]) if isinstance(rejilla[k][0], bool) else float(fila[k])) for k in rejilla})
            n = fallos_regresion(cfg)
            if n == 0:
                print(f"{nombre} elegido sin fallos de regresión: U={fila['U']:.3f} | aceptación dominio "
                      f"{fila['aceptacion_dominio']:.3f} | falsa aceptación fuera {fila['falsa_aceptacion_fuera']:.3f}")
                return df, cfg
        raise RuntimeError("Ninguna configuración pasa la matriz de regresión")

    r4 = {"umbral": [0.36, 0.40, 0.44, 0.48, 0.52], "umbral_fuera": [0.3, 0.4, 0.5, 0.6, 0.7], "usar_vocabulario": [True],
          "proporcion_desconocida": [0.25, 0.34, 0.5], "umbral_confianza_alta": [0.7, 0.8, 0.9], "usar_aclaracion": [False]}
    df4, cfg4 = buscar_con_regresion("V4", r4)
    r5 = dict(r4, usar_aclaracion=[True], margen_aclarar=[0.1, 0.15, 0.2], umbral_seguro=[0.6, 0.7, 0.8], umbral_aclarar=[0.2])
    df5, cfg5 = buscar_con_regresion("V5", r5)
    pd.concat([df4, df5]).round(3).to_csv(os.path.join(SALIDA, "fuera_dominio_busqueda_cv_dos_etapas.csv"), index=False,
                                          encoding="utf-8-sig")
    cfg4 = replace(cfg4, vocabulario=vocab_final); cfg5 = replace(cfg5, vocabulario=vocab_final)
    for nombre, cfg in [("V4", cfg4), ("V5", cfg5)]:
        print(nombre, {k: v for k, v in cfg.__dict__.items() if k != "vocabulario"})
    variantes["V4 dos etapas + vocabulario"] = ClasificadorIntenciones(base, cfg4, detector)
    variantes["V5 V4 + aclaración (final)"] = ClasificadorIntenciones(base, cfg5, detector)

    conjuntos = [("prueba_a2_dominio", PRU_A2, True), ("prueba_final_dominio", DOM_PRU_FIN, True),
                 ("prueba_a2_fuera", OOD_PRU_A2, False), ("prueba_final_fuera", OOD_PRU_FIN, False)]
    filas_res, detalle = [], []
    for nombre_v, clf in variantes.items():
        regs = []
        for nombre_c, filas, dentro in conjuntos:
            r = resultados_conjunto(clf, filas, nombre_c, dentro)
            regs += r
            fila = {"variante": nombre_v, "conjunto": nombre_c, "n": len(filas)}
            fila.update(metricas(pd.DataFrame(r)))
            filas_res.append(fila)
        amb = []
        for texto, aceptables in fin.PRUEBA_AMBIGUOS:
            d = clf.decidir(texto)
            resultado = d["intencion"] if d["decision"] == "aceptar" else d["decision"]
            amb.append({"conjunto": "ambiguos", "texto": texto, "real": "|".join(sorted(aceptables)), "decision": d["decision"],
                        "intencion": d["intencion"], "motivo": d["motivo"], "confianza": d["confianza"],
                        "correcto": resultado in aceptables or (resultado == "fuera_dominio" and "fallback" in aceptables)})
        regs += amb
        filas_res.append({"variante": nombre_v, "conjunto": "ambiguos", "n": len(amb),
                          "respuesta_aceptable": np.mean([a["correcto"] for a in amb])})
        for r in regs:
            r["variante"] = nombre_v
        detalle += regs

    df_res = pd.DataFrame(filas_res)
    df_res.round(3).to_csv(os.path.join(SALIDA, "fuera_dominio_comparacion.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(detalle).to_csv(os.path.join(SALIDA, "fuera_dominio_detalle.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    print(df_res.round(3).to_string(index=False))

    os.makedirs(os.path.join(RAIZ, "modelos"), exist_ok=True)
    joblib.dump({"pipeline": base, "detector": detector, "config": cfg5, "version": "texto-2.0",
                 "entrenamiento": {"dominio": len(DES), "fuera_dominio": len(OOD_ENT) + len(OOD_CAL_A2)}},
                os.path.join(RAIZ, "modelos", "clasificador_texto.joblib"), compress=3)
    print("Modelo final guardado en modelos/clasificador_texto.joblib")


if __name__ == "__main__":
    main()
