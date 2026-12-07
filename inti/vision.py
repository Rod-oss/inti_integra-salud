"""Componente de visión: clasificador de tipo de documento (EfficientNet-B0 exportada a ONNX) y control de calidad.

La inferencia usa onnxruntime para no depender de PyTorch en el despliegue. El preprocesamiento reproduce
el de evaluación del Avance 2: redimensionar a 224 x 224 y estandarizar con la media y la desviación de ImageNet.
"""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CLASES_VISION = ["estudio_laboratorio", "identificacion", "otro", "receta_previa"]
MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DESV = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FORMATOS_PERMITIDOS = {"JPEG", "PNG", "WEBP"}
TAMANO_MAXIMO = 5 * 1024 * 1024  # 5 MB


class ImagenInvalida(ValueError):
    pass


def abrir_imagen(datos: bytes):
    """Valida tamaño y formato y devuelve una imagen RGB orientada según sus metadatos EXIF."""
    if not datos:
        raise ImagenInvalida("archivo vacío")
    if len(datos) > TAMANO_MAXIMO:
        raise ImagenInvalida("archivo mayor a 5 MB")
    try:
        img = Image.open(io.BytesIO(datos))
        formato = img.format
        img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ImagenInvalida("no es una imagen válida") from e
    if formato not in FORMATOS_PERMITIDOS:
        raise ImagenInvalida(f"formato {formato} no permitido")
    if min(img.size) < 32:
        raise ImagenInvalida("imagen demasiado pequeña")
    return ImageOps.exif_transpose(img).convert("RGB")


def evaluar_calidad(img, umbral_oscura=35.0, umbral_nitidez=12.0):
    """Control de calidad previo: brillo medio y nitidez (varianza del laplaciano sobre la imagen reducida)."""
    gris = np.asarray(img.convert("L").resize((448, 448)), dtype=np.float32)
    brillo = float(gris.mean())
    lap = (-4 * gris[1:-1, 1:-1] + gris[:-2, 1:-1] + gris[2:, 1:-1] + gris[1:-1, :-2] + gris[1:-1, 2:])
    nitidez = float(lap.var())
    problemas = []
    if brillo < umbral_oscura:
        problemas.append("muy oscura")
    if nitidez < umbral_nitidez:
        problemas.append("borrosa")
    return {"brillo": round(brillo, 1), "nitidez": round(nitidez, 1), "problemas": problemas}


def preprocesar(img, vista="estirar"):
    """Vista "estirar": la imagen completa a 224 x 224 (Avance 2). Vista "recorte": el cuadrado central, que evita
    deformar las fotos verticales de celular."""
    if vista == "recorte":
        img = ImageOps.fit(img, (min(img.size), min(img.size)))
    arr = np.asarray(img.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - MEDIA) / DESV
    return arr.transpose(2, 0, 1)[None].astype(np.float32)


class ClasificadorDocumentos:
    def __init__(self, ruta_onnx, umbral=0.60, temperatura=1.0, vistas=("estirar", "recorte")):
        import onnxruntime as ort
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 1
        opciones.enable_cpu_mem_arena = False  # evita que la memoria crezca con hilos concurrentes
        self.sesion = ort.InferenceSession(ruta_onnx, sess_options=opciones, providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name
        self.umbral = umbral
        self.temperatura = temperatura
        self.vistas = tuple(vistas)

    def probabilidades(self, img):
        """Promedio de las probabilidades de cada vista (aumento en tiempo de inferencia)."""
        lote = np.concatenate([preprocesar(img, v) for v in self.vistas])
        logits = self.sesion.run(None, {self.entrada: lote})[0] / self.temperatura
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True)).mean(axis=0)

    def clasificar(self, img):
        p = self.probabilidades(img)
        i = int(p.argmax())
        return {"clase": CLASES_VISION[i], "confianza": round(float(p[i]), 3),
                "probabilidades": {c: round(float(v), 3) for c, v in zip(CLASES_VISION, p)},
                "acepta": bool(p[i] >= self.umbral)}
