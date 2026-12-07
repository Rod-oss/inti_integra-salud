"""Prueba básica de rendimiento y estabilidad de la API: latencia por tipo de turno, concurrencia, memoria y arranque.

Uso:  python -m evaluacion.rendimiento [URL]   (sin URL inicia la API local en un hilo)
"""
import json, os, statistics, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import requests

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)


def rss_mb():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS"):
                return int(l.split()[1]) / 1024
    except OSError:
        return None


def iniciar_local():
    from werkzeug.serving import make_server
    t0 = time.perf_counter()
    from api.app import crear_app
    app = crear_app()
    arranque = time.perf_counter() - t0
    srv = make_server("127.0.0.1", 5077, app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return "http://127.0.0.1:5077", arranque


def pct(v, q):
    v = sorted(v); return round(v[min(len(v) - 1, int(q * len(v)))], 1)


def main():
    base, arranque = (sys.argv[1].rstrip("/"), None) if len(sys.argv) > 1 else iniciar_local()
    img = open(os.path.join(RAIZ, "pruebas", "imagenes", "receta_previa.jpg"), "rb").read()
    textos = ["¿Cuál es su horario?", "Quiero agendar una cita", "¿cuánto cuesta la gasolina?", "¿Qué es la homeopatía?"]
    res = {"url": base, "arranque_carga_modelos_s": round(arranque, 2) if arranque else None, "memoria_mb_tras_carga": rss_mb()}

    def turno_texto(i):
        t = time.perf_counter(); r = requests.post(f"{base}/agente/turno", json={"texto": textos[i % 4]}, timeout=30)
        return (time.perf_counter() - t) * 1000, r.status_code

    def turno_imagen(i):
        t = time.perf_counter()
        r = requests.post(f"{base}/agente/turno", data={"texto": ""}, files={"imagen": ("r.jpg", img, "image/jpeg")}, timeout=60)
        return (time.perf_counter() - t) * 1000, r.status_code

    for nombre, f, n, hilos in [("texto_secuencial", turno_texto, 60, 1), ("imagen_secuencial", turno_imagen, 30, 1),
                                ("texto_concurrente_10", turno_texto, 100, 10), ("imagen_concurrente_5", turno_imagen, 30, 5)]:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(hilos) as ex:
            r = list(ex.map(f, range(n)))
        total = time.perf_counter() - t0
        lat = [x for x, _ in r]
        res[nombre] = {"n": n, "hilos": hilos, "p50_ms": pct(lat, .5), "p95_ms": pct(lat, .95), "max_ms": round(max(lat), 1),
                       "media_ms": round(statistics.mean(lat), 1), "errores": sum(c != 200 for _, c in r),
                       "throughput_rps": round(n / total, 1)}
        print(nombre, res[nombre], flush=True)
    res["memoria_mb_final"] = rss_mb()
    os.makedirs(os.path.join(RAIZ, "evaluacion", "resultados"), exist_ok=True)
    nombre = "rendimiento_local.json" if arranque is not None else "rendimiento_desplegado.json"
    json.dump(res, open(os.path.join(RAIZ, "evaluacion", "resultados", nombre), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("arranque_carga_modelos_s", "memoria_mb_tras_carga", "memoria_mb_final")}))


if __name__ == "__main__":
    main()
