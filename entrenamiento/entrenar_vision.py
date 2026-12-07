"""Reconstruye el conjunto de imágenes del Avance 2, entrena EfficientNet-B0 con la misma configuración y lo exporta a ONNX.

Uso:  python entrenamiento/entrenar_vision.py [--aumento reforzado]
La configuración "avance2" reproduce el Avance 2. La configuración "reforzado" agrega aumentos de realismo
(sombras, oclusión, recorte parcial, desenfoque de movimiento, fondos reales) evaluados en evaluacion/.
"""
import argparse, os, random, sys, time, urllib.request
import numpy as np
import pandas as pd
import torch, torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import DataLoader, Dataset

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "entrenamiento"))
from generador_documentos import GENERADORES, FUENTES, fotografiar  # noqa: E402

SEMILLA = 42
CLASES_VISION = ["estudio_laboratorio", "identificacion", "otro", "receta_previa"]
DATOS = os.path.join(RAIZ, "datos", "vision")
URL_SROIE = "https://raw.githubusercontent.com/zzzDavid/ICDAR-2019-SROIE/master/data/img/{:03d}.jpg"
URL_OPENCV = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{}"
ESCENAS_OPENCV = {
    "entrenamiento": ["aero1.jpg", "apple.jpg", "baboon.jpg", "board.jpg", "building.jpg", "butterfly.jpg",
                      "fruits.jpg", "home.jpg", "orange.jpg", "HappyFish.jpg", "blox.jpg", "smarties.png"],
    "validacion": ["graf1.png", "cards.png", "gauge-1.jpg"],
    "prueba": ["leuvenA.jpg", "squirrel_cls.jpg", "stuff.jpg", "box_in_scene.png"],
}
TAM = {"entrenamiento": 160, "validacion": 40, "prueba": 50}
COMPOSICION_OTRO = {"entrenamiento": (60, 64, 3), "validacion": (15, 16, 3), "prueba": (18, 20, 3)}
MEDIA, DESV = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TAM_ENTRADA = 224


def descargar(url, destino):
    if not os.path.exists(destino):
        urllib.request.urlretrieve(url, destino)
    return destino


def preparar_publicas():
    os.makedirs(f"{DATOS}/publicas", exist_ok=True)
    rng = np.random.default_rng(SEMILLA)
    ids = rng.choice(626, 100, replace=False)
    sroie = {"entrenamiento": ids[:64], "validacion": ids[64:80], "prueba": ids[80:]}
    for part, lista in sroie.items():
        for i in lista:
            descargar(URL_SROIE.format(i), f"{DATOS}/publicas/sroie_{i:03d}.jpg")
    for part, escenas in ESCENAS_OPENCV.items():
        for e in escenas:
            descargar(URL_OPENCV.format(e), f"{DATOS}/publicas/opencv_{e}")
    return sroie


def recorte_natural(ruta, rng, tam=448):
    img = Image.open(ruta).convert("RGB")
    w, h = img.size
    lado = int(min(w, h) * rng.uniform(0.6, 1.0))
    x, y = int(rng.uniform(0, w - lado)), int(rng.uniform(0, h - lado))
    return img.crop((x, y, x + lado, y + lado)).resize((tam, tam))


def construir_imagenes(sroie):
    """Mismo procedimiento y semillas que el Avance 2 (celda B1)."""
    filas = []
    for k, (particion, n) in enumerate(TAM.items()):
        rng = np.random.default_rng(SEMILLA + k)
        fuentes = FUENTES["prueba"] if particion == "prueba" else FUENTES["entrenamiento"]
        for clase in CLASES_VISION:
            carpeta = f"{DATOS}/imagenes/{particion}/{clase}"; os.makedirs(carpeta, exist_ok=True)
            elementos = []
            if clase != "otro":
                elementos += [("sintetico", None)] * n
            else:
                n_sint, _, recortes = COMPOSICION_OTRO[particion]
                elementos += [("sintetico", None)] * n_sint
                elementos += [("sroie", f"{DATOS}/publicas/sroie_{i:03d}.jpg") for i in sroie[particion]]
                elementos += [("opencv", f"{DATOS}/publicas/opencv_{e}") for e in ESCENAS_OPENCV[particion] for _ in range(recortes)]
                elementos = elementos[:n]
            for j, (fuente_img, origen) in enumerate(elementos):
                if fuente_img == "sintetico":
                    f = fuentes[int(rng.integers(len(fuentes)))]
                    img = fotografiar(GENERADORES[clase](rng, f), rng)
                elif fuente_img == "sroie":
                    img = fotografiar(Image.open(origen).convert("RGB"), rng)
                else:
                    img = recorte_natural(origen, rng)
                ruta = f"{carpeta}/{fuente_img}_{j:03d}.jpg"
                img.save(ruta, quality=int(rng.integers(60, 93)))
                filas.append({"ruta": ruta, "particion": particion, "clase": clase, "fuente": fuente_img})
    return pd.DataFrame(filas)


class AumentoRealismo:
    """Aumentos del proyecto final: sombra, oclusión parcial, recorte del documento y desenfoque de movimiento."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        rng = random
        arr = np.asarray(img).astype(np.float32)
        h, w = arr.shape[:2]
        if rng.random() < self.p:  # sombra suave de un objeto o de la mano
            cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.3, 0.8) * max(w, h)
            yy, xx = np.mgrid[0:h, 0:w]
            mascara = np.clip(1 - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r, 0, 1)
            arr = arr * (1 - rng.uniform(0.25, 0.55) * mascara[..., None])
        if rng.random() < self.p * 0.6:  # oclusión: dedo u objeto sobre el borde
            ow, oh = int(w * rng.uniform(0.1, 0.25)), int(h * rng.uniform(0.15, 0.4))
            x0 = rng.choice([0, w - ow]); y0 = int(rng.uniform(0, h - oh))
            color = np.array(rng.choice([[200, 160, 130], [170, 120, 90], [60, 60, 60], [230, 230, 230]]), np.float32)
            arr[y0:y0 + oh, x0:x0 + ow] = color
        if rng.random() < self.p * 0.3:  # reflejo
            cx = rng.uniform(0, w); ancho = rng.uniform(0.05, 0.15) * w
            xx = np.arange(w)
            arr = arr + 120 * np.exp(-((xx - cx) ** 2) / (2 * ancho ** 2))[None, :, None]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        if rng.random() < self.p * 0.4:  # recorte: el documento sale incompleto
            fx, fy = rng.uniform(0.7, 0.9), rng.uniform(0.7, 0.9)
            x0, y0 = int(rng.uniform(0, w * (1 - fx))), int(rng.uniform(0, h * (1 - fy)))
            img = img.crop((x0, y0, x0 + int(w * fx), y0 + int(h * fy))).resize((w, h))
        if rng.random() < self.p * 0.4:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 2.2)))
        return img


def transformaciones(aumento):
    base = [T.Resize((TAM_ENTRADA + 16, TAM_ENTRADA + 16))]
    if aumento == "reforzado":
        base = [AumentoRealismo(0.6), T.RandomGrayscale(0.1)] + base
    ent = T.Compose(base + [
        T.RandomRotation(6 if aumento == "avance2" else 12, fill=128),
        T.RandomPerspective(distortion_scale=0.15 if aumento == "avance2" else 0.3, p=0.3 if aumento == "avance2" else 0.5, fill=128),
        T.RandomResizedCrop(TAM_ENTRADA, scale=(0.8, 1.0) if aumento == "avance2" else (0.6, 1.0), ratio=(0.95, 1.05)),
        T.ColorJitter(brightness=0.25 if aumento == "avance2" else 0.45, contrast=0.25 if aumento == "avance2" else 0.4,
                      saturation=0.15, hue=0.02),
        T.ToTensor(), T.Normalize(MEDIA, DESV)])
    ev = T.Compose([T.Resize((TAM_ENTRADA, TAM_ENTRADA)), T.ToTensor(), T.Normalize(MEDIA, DESV)])
    return ent, ev


class ConjuntoImagenes(Dataset):
    def __init__(self, df, transform):
        self.rutas, self.y, self.transform = df["ruta"].tolist(), [CLASES_VISION.index(c) for c in df["clase"]], transform
    def __len__(self): return len(self.rutas)
    def __getitem__(self, i): return self.transform(Image.open(self.rutas[i]).convert("RGB")), self.y[i]


def entrenar(df_img, aumento, salida):
    from efficientnet_pytorch import EfficientNet
    random.seed(SEMILLA); np.random.seed(SEMILLA); torch.manual_seed(SEMILLA)
    t_ent, t_ev = transformaciones(aumento)
    carg = lambda p, t, m: DataLoader(ConjuntoImagenes(df_img[df_img["particion"] == p], t), batch_size=32, shuffle=m, num_workers=2)
    c_ent, c_val = carg("entrenamiento", t_ent, True), carg("validacion", t_ev, False)
    modelo = EfficientNet.from_pretrained("efficientnet-b0", num_classes=len(CLASES_VISION))

    def etapa(e):
        for p in modelo.parameters(): p.requires_grad = False
        ent = [modelo._fc] + ([modelo._blocks[-3:], modelo._conv_head, modelo._bn1] if e == 2 else [])
        for m in ent:
            for p in m.parameters(): p.requires_grad = True
        return ent

    def evaluar(c):
        modelo.eval(); ps, ys = [], []
        with torch.no_grad():
            for x, y in c:
                ps.append(torch.softmax(modelo(x), 1)); ys.append(y)
        return torch.cat(ps).numpy(), torch.cat(ys).numpy()

    historial, mejor = [], {"f1": -1}
    perdida = nn.CrossEntropyLoss(label_smoothing=0.05)
    for e, epocas, lr in [(1, 8, 1e-3), (2, 6, 2e-4)]:
        entrenables = etapa(e)
        opt = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        for _ in range(epocas):
            modelo.eval()
            for m in entrenables: m.train()
            modelo._dropout.train()
            t0, tot, ok, suma = time.time(), 0, 0, 0.0
            for x, y in c_ent:
                s = modelo(x); l = perdida(s, y)
                opt.zero_grad(); l.backward(); opt.step()
                suma += l.item() * len(y); ok += (s.argmax(1) == y).sum().item(); tot += len(y)
            p, ys = evaluar(c_val)
            f1 = f1_score(ys, p.argmax(1), average="macro")
            historial.append({"etapa": e, "epoca": len(historial) + 1, "perdida_ent": suma / tot, "acc_ent": ok / tot,
                              "acc_val": accuracy_score(ys, p.argmax(1)), "f1_val": f1, "segundos": time.time() - t0})
            print(historial[-1], flush=True)
            if f1 >= mejor["f1"]:
                mejor = {"f1": f1, "epoca": len(historial), "pesos": {k: v.clone() for k, v in modelo.state_dict().items()}}
    modelo.load_state_dict(mejor["pesos"]); modelo.eval()
    os.makedirs(os.path.dirname(salida), exist_ok=True)
    torch.save(mejor["pesos"], salida.replace(".onnx", ".pt"))
    pd.DataFrame(historial).to_csv(salida.replace(".onnx", "_historial.csv"), index=False)
    modelo.set_swish(memory_efficient=False)
    torch.onnx.export(modelo, torch.randn(1, 3, TAM_ENTRADA, TAM_ENTRADA), salida, input_names=["imagen"],
                      output_names=["logits"], dynamic_axes={"imagen": {0: "lote"}, "logits": {0: "lote"}}, opset_version=17,
                      dynamo=False)
    print("Exportado", salida, "mejor época", mejor["epoca"], "F1 val", round(mejor["f1"], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--aumento", default="avance2", choices=["avance2", "reforzado"])
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    manifiesto = f"{DATOS}/manifiesto.csv"
    if os.path.exists(manifiesto):
        df = pd.read_csv(manifiesto)
    else:
        df = construir_imagenes(preparar_publicas()); df.to_csv(manifiesto, index=False)
    print(df.groupby(["particion", "clase"]).size().unstack())
    entrenar(df, a.aumento, os.path.join(RAIZ, "modelos", f"vision_{a.aumento}.onnx"))
