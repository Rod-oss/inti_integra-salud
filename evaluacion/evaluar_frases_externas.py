"""Evalúa el agente con frases que no intervinieron en ningún ajuste (prueba ciega).

Por defecto usa datos/frases_prueba_ciega.txt: 45 frases redactadas con apoyo de Claude en tres estilos de
persona después de congelar la configuración final; se evaluaron una sola vez. No es una prueba externa: la
redactó la misma fuente que los datos de entrenamiento. Si existe datos/frases_externas.txt (frases de personas
reales) puede pasarse como argumento.

Formato de datos/frases_externas.txt: una frase por línea terminada en " C" (consultorio) o " N" (no consultorio).
Opcionalmente se puede indicar la persona con una línea "# persona 1".
Uso:  python -m evaluacion.evaluar_frases_externas [ruta]
"""
import os, re, sys
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from api.app import cargar_componentes  # noqa: E402
from inti.agente import crear_sesion  # noqa: E402


def leer(ruta):
    filas, persona = [], "sin_dato"
    for linea in open(ruta, encoding="utf-8"):
        linea = linea.strip()
        if not linea:
            continue
        if linea.startswith("#"):
            persona = linea.lstrip("# ").strip(); continue
        m = re.match(r"^(?:\d+[.)-]\s*)?(.*?)[\s,;:-]+\(?([CNcn])\)?\.?$", linea)
        if m:
            filas.append({"persona": persona, "texto": m.group(1).strip(" \"'“”"), "etiqueta": m.group(2).upper()})
    return pd.DataFrame(filas)


def main():
    ruta = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RAIZ, "datos", "frases_prueba_ciega.txt")
    df = leer(ruta)
    agente, _ = cargar_componentes()
    import joblib
    from inti.nlp import ClasificadorIntenciones as CI, ConfigCompuerta
    p = joblib.load(os.path.join(RAIZ, "modelos", "clasificador_texto.joblib"))
    base = CI(p["pipeline"], ConfigCompuerta(umbral=0.51, usar_clase_fuera=False, usar_vocabulario=False, usar_aclaracion=False))
    regs = []
    for _, f in df.iterrows():
        r = agente.turno(crear_sesion(), f["texto"])
        d0 = base.decidir(f["texto"])
        atendido = r["accion"] not in ("fuera_dominio", "fallback", "aclarar", "entrada_sin_sentido", "entrada_vacia")
        regs.append({**f, "accion_final": r["accion"], "atendido_final": atendido,
                     "decision_avance2": d0["decision"], "atendido_avance2": d0["decision"] == "aceptar"})
    out = pd.DataFrame(regs)
    out.to_csv(os.path.join(RAIZ, "evaluacion", "resultados", f"{os.path.splitext(os.path.basename(ruta))[0]}_detalle.csv"), index=False, encoding="utf-8-sig")
    for sistema in ("avance2", "final"):
        c, n = out[out.etiqueta == "C"], out[out.etiqueta == "N"]
        print(f"{sistema}: mensajes del consultorio atendidos {c[f'atendido_{sistema}'].mean():.1%} (n={len(c)}) | "
              f"mensajes ajenos aceptados {n[f'atendido_{sistema}'].mean():.1%} (n={len(n)})")
    print(out[["persona", "texto", "etiqueta", "accion_final", "decision_avance2"]].to_string(index=False))


if __name__ == "__main__":
    main()
