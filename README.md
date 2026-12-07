# Inti, asistente del Consultorio Integra Salud

Proyecto académico de la Maestría en Inteligencia Artificial, asignatura Desarrollo de aplicaciones con inteligencia artificial. Inti es un asistente conversacional para un consultorio privado ficticio de medicina general y homeopatía en México. Responde preguntas frecuentes, orienta sobre la consulta de homeopatía, registra y consulta citas de prueba, recibe la foto de un documento (identificación, receta previa o estudio de laboratorio) y deriva a una persona. En el proyecto final se integra como aplicación web: interfaz Streamlit, API REST Flask y un agente híbrido que coordina el procesamiento de lenguaje natural y la visión por computadora.

> Todos los datos del consultorio, las frases y los documentos son ficticios y se usan solo con fines académicos. Inti identifica el tipo de documento, pero no lee ni interpreta su contenido, no diagnostica y no recomienda tratamientos.

**Aplicación publicada:** `URL_DE_STREAMLIT` (se actualiza al desplegar)

## Avances

| Avance | Qué incluye | Carpeta |
|---|---|---|
| 1 | Chatbot de reglas con NLTK: siete intenciones, filtros de emergencia, encuadre clínico y contención, agenda simulada y 36 casos de prueba | `avance1/` |
| 2 | Clasificador de intenciones (TF-IDF y SVM lineal), clasificador visual de documentos (EfficientNet-B0) e integración multimodal en un cuaderno | `avance2/` |
| Final | Agente híbrido, API Flask, interfaz Streamlit, detección fuera de dominio mejorada, prueba visual realista, pruebas automatizadas, monitoreo y despliegue | raíz del repositorio |

## Arquitectura

![Arquitectura final](docs/arquitectura_final.png)

1. La interfaz Streamlit (`app/streamlit_app.py`) envía cada mensaje, foto u opción elegida a la API Flask (`api/app.py`).
2. El agente híbrido (`inti/agente.py`) valida la entrada y aplica primero su capa reactiva de seguridad (`inti/seguridad.py`). Si hay una alerta responde de inmediato y no procesa la imagen.
3. El texto pasa por el clasificador de 8 intenciones y la compuerta de dominio (`inti/nlp.py`). La imagen pasa por el control de calidad y el clasificador EfficientNet-B0 en ONNX (`inti/vision.py`).
4. La capa deliberativa usa la memoria de la sesión y el objetivo (cita registrada e identificación recibida) para elegir la herramienta: base de conocimiento (`inti/conocimiento.py`), agenda simulada o derivación. Además propone el siguiente paso.
5. La API devuelve la respuesta, la traza de decisión y el estado del objetivo, y el monitor (`inti/registro.py`) registra métricas sin guardar el texto del paciente.

En Streamlit Community Cloud la API corre en un hilo del mismo contenedor y se consume por HTTP en `127.0.0.1`. Si se define el secreto `API_URL`, la interfaz usa una API remota, por ejemplo la API en Colab expuesta con Cloudflare Tunnel (`despliegue/api_colab_cloudflare.ipynb`).

## API REST

| Método y ruta | Entrada | Salida |
|---|---|---|
| `GET /health` | | estado, versión de los modelos, sesiones activas |
| `POST /agente/turno` | JSON `{session_id, texto, opcion}` o multipart con `imagen` | respuesta, botones de aclaración, intención, acción, componente, confianza, traza, objetivo |
| `POST /clasificar-texto` | JSON `{texto}` | decisión de la compuerta con evidencia |
| `POST /clasificar-imagen` | multipart `imagen` | clase, confianza, probabilidades, calidad, umbral |
| `POST /sesion/reiniciar` | JSON `{session_id}` | `{borrada}` |
| `GET /metricas` | | turnos, tasa de error, latencia p50 y p95, acciones, errores HTTP |

Los errores usan el formato `{"error": {"codigo", "mensaje", "solicitud"}}` con códigos 400, 404, 413, 415, 429 y 500. Las imágenes se limitan a 5 MB en JPG, PNG o WEBP y se procesan en memoria sin guardarse.

## Resultados principales

| Componente | Métrica | Avance 2 | Final |
|---|---|---|---|
| Fuera de dominio | Falsa aceptación, prueba del Avance 2 (15 mensajes) | 53.3 % | 6.7 % |
| Fuera de dominio | Falsa aceptación, prueba nueva con temas no vistos (84 mensajes) | 77.4 % | 23.8 % |
| Texto | Aciertos en mensajes del dominio, prueba del Avance 2 (120) | 95.8 % | 92.5 % |
| Texto | Respuesta aceptable en mensajes ambiguos (20) | 65 % | 90 % |
| Sistema | Matriz de regresión (46 casos) | | 46 de 46 |
| Visión | Exactitud en imágenes reales, validación cruzada agrupada (1150) | 0.324 | 0.987 |
| Visión | Error silencioso en imágenes reales (equivocado y aceptado) | 30.0 % | 1.2 % |
| Visión | Exactitud en prueba sintética del Avance 2 (200) | 1.000 | 0.970 |
| Visión | Exactitud en prueba realista sintética (106) | 0.698 | 0.660 |
| Visión | Error silencioso en prueba realista sintética, umbral 0.60 | 7.5 % | 16.0 % |
| API | Latencia p50 de un turno de texto / de imagen (local) | | 10 ms / 52 ms |

Las cifras completas están en `evaluacion/resultados/`. La prueba visual realista usa plantillas, tipografías y condiciones de captura independientes del entrenamiento, pero sus documentos siguen siendo sintéticos: mide robustez ante un cambio de dominio, no el desempeño con fotografías reales de pacientes. Por eso el modelo final se ajustó con imágenes reales públicas (recetas manuscritas, facturas y resúmenes de alta, fotografías de credenciales de MIDV-500 y reportes de laboratorio anonimizados) y se evaluó con validación cruzada agrupada por documento, de modo que ninguna fotografía del mismo documento aparece en entrenamiento y prueba a la vez. La mejora con datos reales tiene un costo visible en la prueba realista sintética, sobre todo en la clase otro, y esas imágenes reales provienen de otros países, por lo que validar el modelo con fotografías de documentos mexicanos queda como trabajo futuro.

## Cómo ejecutarlo en local

```bash
git clone https://github.com/Rod-oss/inti_integra-salud.git
cd inti_integra-salud
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py                     # inicia también la API en 127.0.0.1:5055
```

Para usar la API sola: `python api/app.py` (puerto 5000) y, por ejemplo, `curl -X POST localhost:5000/agente/turno -H "Content-Type: application/json" -d '{"texto": "¿Cuál es su horario?"}'`.

## Pruebas y evaluación

```bash
pip install -r requirements-entrenamiento.txt
python -m pytest -q pruebas                          # 87 pruebas: componentes, agente, API y errores
python -m evaluacion.experimento_fuera_dominio       # comparación de variantes y modelo de texto final
python entrenamiento/entrenar_vision.py              # reconstruye el conjunto y reentrena EfficientNet-B0
python -m evaluacion.prueba_visual_realista          # genera la prueba visual realista
python -m evaluacion.evaluar_vision                  # compara Avance 2, aumento reforzado y versión con dos vistas
python -m evaluacion.datos_externos evaluar          # mide el modelo vigente con las imágenes reales externas
python -m evaluacion.ajuste_real --epocas 4          # ajuste fino con imágenes reales y validación cruzada agrupada
python -m evaluacion.rendimiento [URL]               # latencia, concurrencia y memoria (local o desplegado)
```

## Despliegue en Streamlit Community Cloud

1. Entre a https://share.streamlit.io con la cuenta de GitHub dueña del repositorio.
2. Elija Create app, Deploy a public app from GitHub.
3. Repositorio `Rod-oss/inti_integra-salud`, rama `main`, archivo principal `app/streamlit_app.py`.
4. En Advanced settings elija Python 3.12 y despliegue. La primera instalación tarda algunos minutos.
5. Las apps sin tráfico durante 12 horas entran en reposo; antes de una revisión, abra la URL y, si aparece el botón para despertarla, presiónelo.

No se necesitan secretos. `API_URL` solo se define para usar una API remota.

## Estructura del repositorio

```
inti_integra-salud/
├── app/streamlit_app.py           interfaz web
├── api/app.py                     API REST Flask
├── inti/                          agente, NLP, visión, seguridad, conocimiento y monitoreo
├── modelos/                       clasificador de texto (joblib) y clasificador visual (ONNX) con su configuración
├── entrenamiento/                 datos textuales, generador de documentos y entrenamiento visual
├── evaluacion/                    experimentos, prueba visual realista, rendimiento y resultados
├── pruebas/                       pruebas automatizadas con pytest e imágenes de prueba
├── despliegue/                    cuaderno de Colab con Cloudflare Tunnel
├── docs/                          diagrama de arquitectura, evidencias e imágenes de demostración
├── avance1/  avance2/             entregas anteriores
├── requirements.txt               dependencias del despliegue
└── requirements-entrenamiento.txt dependencias para reentrenar y evaluar
```

## Datos, licencias y uso de IA

1. **Texto:** 643 frases del Avance 2 y 152 frases nuevas fuera de dominio para entrenamiento, más conjuntos de prueba congelados (`entrenamiento/datos_texto_final.py`), redactados con apoyo de un modelo de lenguaje (Claude) y revisados por el autor.
2. **Documentos sintéticos:** generados con datos ficticios y la marca "DATOS FICTICIOS"; no imitan documentos de ninguna institución real.
3. **Imágenes públicas:** recibos del conjunto ICDAR 2019 SROIE con fines de investigación y fotografías de ejemplo de OpenCV (licencia Apache 2.0).
4. **Tipografías:** Google Fonts con licencia SIL Open Font License.
5. **Pesos preentrenados:** EfficientNet-B0 en ImageNet del paquete `efficientnet_pytorch`.

## Tecnologías

Python 3.12 o superior, Streamlit, Flask, scikit-learn, NLTK, ONNX Runtime, NumPy, Pillow y pandas. Para entrenar: PyTorch, torchvision y efficientnet_pytorch.
