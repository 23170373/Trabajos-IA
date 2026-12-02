# -*- coding: utf-8 -*-
"""
Proyecto Final: Portarretrato Digital Inteligente con IA

Materia: Inteligencia Artificial
Docente: José Mario Ríos Félix
Instituto Tecnológico de Culiacán
Ingeniería en Sistemas Computacionales

Integrantes:
    - Kitzia Marisol Crespo Hernández
    - Emir Gabino Pérez Villarreal
    - Oscar Antonio Sánchez Lara
    - Jonathan Daniel Valencia

Descripción general:

Aplicación web desarrollada en Python con Gradio que permite mejorar,
transformar y visualizar fotografías y videos mediante la integración
de modelos preentrenados de inteligencia artificial.

El sistema carga archivos multimedia y los presenta de forma rotativa
en un portarretrato digital, mientras realiza su procesamiento en
segundo plano y actualiza los resultados conforme están disponibles.

Procesamiento de fotografías:

Real-ESRGAN utiliza técnicas de superresolución para aumentar la
resolución y mejorar los detalles visuales. YuNet detecta y localiza
los rostros, mientras que CodeFormer realiza su restauración facial.
DDColor permite colorizar fotografías en blanco y negro o sepia.

De manera opcional, SDXL, mediante un modelo LoRA especializado,
permite transformar fotografías con estilos visuales inspirados
en la animación japonesa.

Procesamiento de videos:

AnimeGANv3 aplica estilos de animación japonesa mediante el
procesamiento individual de fotogramas. Real-ESRGAN permite mejorar
su resolución, mientras que Wan 2.1 VACE, integrado mediante
ComfyUI, ofrece una alternativa de transformación que considera
la continuidad visual de la secuencia.

Descripción y narración automática:

Florence-2 analiza el contenido visual y genera descripciones en
lenguaje natural. RT-DETR detecta objetos y personas para verificar
y ajustar, cuando corresponde, el conteo de personas descritas.
Posteriormente, Marian traduce las descripciones al español y
MMS-TTS las convierte en narraciones mediante síntesis de voz.

Requisitos de ejecución:

Las funciones principales pueden ejecutarse localmente mediante
CPU, sin requerir una tarjeta gráfica dedicada. Las transformaciones
avanzadas basadas en modelos de difusión, como SDXL y Wan 2.1 VACE,
requieren una GPU compatible para obtener tiempos de procesamiento
prácticos.

Ejecución:
    python app.py
"""

import gc
import hashlib
import json
import os
import random
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
import zipfile

import cv2

# Desactiva la telemetría de Gradio antes de importarlo; sin conexión, sus
# consultas retrasan el arranque.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# Evita que transformers consulte el Hub para convertir pesos .bin a
# safetensors, lo que ocurre incluso al cargar solo desde la caché.
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
import gradio as gr
import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from PIL import Image

# torch y transformers se importan de forma diferida en librerias(): tardan
# cerca de 30 s y la interfaz no los requiere para mostrarse.
torch = None
transformers = None
diffusers = None
_CANDADO_LIBRERIAS = threading.Lock()

# Segundos por megapíxel medidos en este equipo; se usan para estimar el tiempo
# de procesamiento.
MODELOS_MEJORA = {
    "Nítida": {
        "tipo": "onnx",
        "repositorio": "SceneWorks/real-esrgan-onnx",
        "archivo": "real_esrgan_x4.onnx",
        "escala": 4,
        "segundos_por_megapixel": 500,
        "explicacion": "Real-ESRGAN, red generativa antagónica",
    },
    "Rápida": {
        "tipo": "onnx",
        "repositorio": "SceneWorks/real-esrgan-onnx",
        "archivo": "real_esrgan_x2.onnx",
        "escala": 2,
        "segundos_por_megapixel": 81,
        "explicacion": "Real-ESRGAN de escala dos",
    },
    "Suave": {
        "tipo": "swin2sr",
        "repositorio": "caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr",
        "escala": 4,
        "segundos_por_megapixel": 700,
        "explicacion": "Swin2SR, entrenado para minimizar el error",
    },
}

# Florence-2 (Microsoft, licencia MIT) genera descripciones de dos o tres
# oraciones en un tiempo similar al de BLIP, al que sustituye.
MODELO_DESCRIPCION = "florence-community/Florence-2-base"
TAREA_DESCRIPCION = "<DETAILED_CAPTION>"

# Número de oraciones que se conservan de la descripción y se narran.
ORACIONES_NARRADAS = 2
MODELO_DETECCION = "PekingU/rtdetr_r50vd"
MODELO_TRADUCCION = "Helsinki-NLP/opus-mt-en-es"

# MMS-TTS de Meta, entrenado en español, narra la descripción.
MODELO_VOZ = "facebook/mms-tts-spa"

# Tiempo estimado de síntesis por descripción.
SEGUNDOS_POR_NARRACION = 11
SEMILLA_VOZ = 0

MODELO_COLOR = "edgetools/ddcolor"
ARCHIVO_COLOR = "ddcolor-tiny-fp16.onnx"
LADO_COLOR = 512
LIMITE_GRIS = 3.0
GRUPOS_DE_LUZ = 32
SEGUNDOS_POR_COLOR = 6

MODELO_CARAS = "yuvraj108c/codeformer-onnx"
ARCHIVO_CARAS = "codeformer.onnx"

MODELO_DETECTOR_CARAS = "opencv/face_detection_yunet"
ARCHIVO_DETECTOR_CARAS = "face_detection_yunet_2023mar.onnx"
CONFIANZA_CARA = 0.8
LADO_MINIMO_CARA = 48
LADO_CARA = 512
MARGEN_CARA = 0.4

UMBRAL_DETECCION = 0.5
SEGUNDOS_DE_TEXTO = 20
SEGUNDOS_POR_CARA = 12

LADO_INICIAL = 320
LADO_MINIMO = 128
LADO_MAXIMO = 448

LADO_MOSAICO = 512
SOLAPE_MOSAICO = 32

MAXIMO_FOTOS = 4
SEGUNDOS_POR_FOTO = 4
RESPIRO_NARRACION = 1.5

CARPETA = os.path.dirname(os.path.abspath(__file__))
CARPETA_SALIDA = os.path.join(CARPETA, "salidas")
# El estilo Ghibli Pro no ejecuta el modelo dentro de esta aplicación, sino
# que lo delega a ComfyUI, un servidor que debe estar corriendo en la misma
# computadora y que requiere una tarjeta gráfica. Los flujos de trabajo que se
# le envían se guardan como archivos JSON en la carpeta workflows.
CARPETA_WORKFLOWS = os.path.join(CARPETA, "workflows")
COMFYUI_URL = "http://127.0.0.1:8188"

MAXIMO_VIDEOS = 3
SEGUNDOS_VIDEO = 8
FPS_VIDEO = 15
LADO_VIDEO = 640
EXTENSIONES_VIDEO = (".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v")

URL_ANIMEGAN = ("https://github.com/TachibanaYoshino/AnimeGANv3/releases/"
                "download/v1.1.0/")
CARPETA_MODELOS = os.path.join(CARPETA, "modelos")
ESTILOS_DE_VIDEO = {
    "Hayao": {"tipo": "anime", "archivo": "AnimeGANv3_Hayao_36.onnx",
              "segundos_por_cuadro": 2.0},
    "Shinkai": {"tipo": "anime", "archivo": "AnimeGANv3_Shinkai_37.onnx",
                "segundos_por_cuadro": 2.0},
    # Ghibli Pro trata el video como una secuencia completa en lugar de
    # fotograma por fotograma, por lo que mantiene la coherencia entre cuadros
    # y no produce parpadeo. El límite de 6.1 segundos responde a la memoria
    # que el modelo necesita para sostener toda la secuencia a la vez.
    "Ghibli Pro": {"tipo": "comfy", "segundos_por_cuadro": 0.45,
                   "segundos_maximos": 6.1, "lado": 832, "fps": 16},
    "Mejorar": {"tipo": "esrgan", "segundos_por_cuadro": 7.0,
                "segundos_maximos": 3, "lado": 320, "fps": 10},
    "Original": {"tipo": "ninguno", "segundos_por_cuadro": 0.0},
}

# Estilo de animación aplicado a fotografías. A diferencia de los videos,
# aquí el modelo de difusión se ejecuta dentro de la aplicación y no hace
# falta ComfyUI.
#
# El LoRA es un archivo pequeño que reorienta un modelo grande hacia un estilo
# concreto sin volver a entrenarlo, por lo que pesa unos cuantos megabytes en
# lugar de varios gigabytes.
ESTILOS_DE_FOTO = ("Natural", "Ghibli (SDXL)")
LADO_SDXL = 1024
LORA_SDXL_REPO = "artificialguybr/StudioGhibli.Redmond-V2"
LORA_SDXL_ARCHIVO = "StudioGhibli.Redmond-StdGBRRedmAF-StudioGhibli.safetensors"
LORA_SDXL_LOCAL = "ghibli_sdxl.safetensors"

CARPETA_MULTIMEDIA = os.path.join(CARPETA, "multimedia")
EXTENSIONES_FOTO = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

CARPETA_GUARDADOS = os.path.join(CARPETA_MULTIMEDIA, ".procesado")
VERSION_GUARDADOS = 14

RUTA_CREDITOS = os.path.join(CARPETA_MULTIMEDIA, "CREDITOS.txt")

MODELOS = {}


def librerias():
    """Importa torch, transformers y diffusers la primera vez que se necesitan."""
    global torch, transformers, diffusers
    with _CANDADO_LIBRERIAS:
        if transformers is None:
            import torch as _torch
            _orig_param_new = _torch.nn.Parameter.__new__

            def _safe_param_new(cls, data=None, requires_grad=True, **kwargs):
                kwargs.pop("_is_hf_initialized", None)
                return _orig_param_new(
                    cls, data=data, requires_grad=requires_grad, **kwargs
                )

            _torch.nn.Parameter.__new__ = _safe_param_new

            import transformers as _transformers
            for clase in ("AutoImageProcessor", "AutoProcessor",
                          "AutoTokenizer", "Florence2ForConditionalGeneration",
                          "MarianMTModel", "MarianTokenizer",
                          "RTDetrForObjectDetection",
                          "Swin2SRForImageSuperResolution", "VitsModel"):
                getattr(_transformers, clase)
            try:
                import diffusers as _diffusers
                for clase in ("AutoencoderKL", "ControlNetModel",
                              "DPMSolverMultistepScheduler",
                              "StableDiffusionXLControlNetImg2ImgPipeline"):
                    getattr(_diffusers, clase, None)
                diffusers = _diffusers
            except Exception:
                pass
            torch = _torch
            transformers = _transformers
    return torch, transformers


def desde_cache(cargar, *argumentos, **opciones):
    """Carga un recurso desde la caché local y solo recurre a la red si falta."""
    try:
        return cargar(*argumentos, local_files_only=True, **opciones)
    except Exception:
        return cargar(*argumentos, **opciones)


def liberar(*claves):
    """Libera de la memoria los modelos indicados."""
    for clave in claves:
        MODELOS.pop(clave, None)
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def opciones_onnx():
    """Devuelve opciones de onnxruntime con la arena de memoria desactivada."""
    opciones = onnxruntime.SessionOptions()
    opciones.enable_cpu_mem_arena = False
    opciones.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
    return opciones


PALABRAS_PERSONA = ["people", "persons", "men", "women", "girls", "boys",
                    "children", "kids", "ladies", "guys", "man", "woman",
                    "girl", "boy", "child", "kid", "person"]

NUMEROS = ["zero", "one", "two", "three", "four", "five", "six", "seven",
           "eight", "nine", "ten"]


def cargar_detector_caras():
    """Carga YuNet, el detector de rostros de OpenCV."""
    if "detector caras" not in MODELOS:
        ruta = desde_cache(hf_hub_download, repo_id=MODELO_DETECTOR_CARAS,
                           filename=ARCHIVO_DETECTOR_CARAS)
        MODELOS["detector caras"] = cv2.FaceDetectorYN.create(
            ruta, "", (320, 320),
            score_threshold=CONFIANZA_CARA, nms_threshold=0.3, top_k=5000)
    return MODELOS["detector caras"]


def cargar_caras():
    """Carga CodeFormer, el modelo de reconstrucción de rostros."""
    if "caras" not in MODELOS:
        ruta = desde_cache(hf_hub_download, repo_id=MODELO_CARAS,
                           filename=ARCHIVO_CARAS)
        MODELOS["caras"] = onnxruntime.InferenceSession(
            ruta, sess_options=opciones_onnx(),
            providers=["CPUExecutionProvider"])
    return MODELOS["caras"]


_CANDADO_CARAS = threading.Lock()


def buscar_caras(imagen):
    """Devuelve las caras detectadas como (x, y, ancho, alto)."""
    ancho, alto = imagen.size
    escala = min(1.0, 640.0 / float(max(ancho, alto, 1)))
    if escala < 1.0:
        det_w = max(1, int(round(ancho * escala)))
        det_h = max(1, int(round(alto * escala)))
        img_det = imagen.resize((det_w, det_h), Image.BILINEAR)
    else:
        det_w, det_h = ancho, alto
        img_det = imagen

    bgr = np.ascontiguousarray(
        cv2.cvtColor(np.asarray(img_det), cv2.COLOR_RGB2BGR)
    )
    with _CANDADO_CARAS:
        detector = cargar_detector_caras()
        detector.setInputSize((det_w, det_h))
        try:
            _, encontradas = detector.detect(bgr)
        except cv2.error:
            return []
    if encontradas is None:
        return []

    inv = 1.0 / escala
    caras = []
    for fila in encontradas:
        x, y, ancho_cara, alto_cara = (int(round(v * inv)) for v in fila[:4])
        if min(ancho_cara, alto_cara) < LADO_MINIMO_CARA:
            continue
        caras.append((max(0, x), max(0, y), ancho_cara, alto_cara))
    return caras


def mascara_suave(ancho, alto):
    """Genera una máscara elíptica que se desvanece hacia los bordes."""
    columnas = np.linspace(-1.0, 1.0, ancho, dtype=np.float32)[np.newaxis, :]
    filas = np.linspace(-1.0, 1.0, alto, dtype=np.float32)[:, np.newaxis]
    distancia = np.sqrt(columnas ** 2 + filas ** 2)
    mascara = np.clip((1.0 - distancia) / 0.5, 0.0, 1.0)
    return mascara[:, :, np.newaxis]


def restaurar_caras(imagen):
    """Reconstruye cada cara de la fotografía con CodeFormer."""
    sesion = cargar_caras()
    caras = buscar_caras(imagen)
    if not caras:
        return imagen, 0

    resultado = np.asarray(imagen, dtype=np.float32)
    nombre_entrada = sesion.get_inputs()[0].name
    hechas = 0

    for x, y, ancho, alto in caras:
        margen = int(max(ancho, alto) * MARGEN_CARA)
        izq = max(0, x - margen)
        arr = max(0, y - margen)
        der = min(imagen.size[0], x + ancho + margen)
        aba = min(imagen.size[1], y + alto + margen)

        recorte = imagen.crop((izq, arr, der, aba))
        cara = recorte.resize((LADO_CARA, LADO_CARA), Image.LANCZOS)

        arreglo = np.asarray(cara, dtype=np.float32) / 255.0
        arreglo = (arreglo - 0.5) / 0.5
        entrada = np.transpose(arreglo, (2, 0, 1))[np.newaxis, :]

        try:
            salida = sesion.run(["output"], {nombre_entrada: entrada})[0][0]
        except Exception:
            continue

        pixeles = np.transpose(salida, (1, 2, 0)) * 0.5 + 0.5
        nueva = Image.fromarray(
            (np.clip(pixeles, 0.0, 1.0) * 255.0).round().astype(np.uint8))

        nueva = nueva.resize(recorte.size, Image.LANCZOS)
        mascara = mascara_suave(recorte.size[0], recorte.size[1])
        zona = resultado[arr:aba, izq:der]
        resultado[arr:aba, izq:der] = (
            np.asarray(nueva, dtype=np.float32) * mascara +
            zona * (1.0 - mascara))
        hechas += 1

    return (Image.fromarray(np.clip(resultado, 0, 255).astype(np.uint8)),
            hechas)


def cargar_voz():
    """Carga el modelo de síntesis de voz."""
    if "voz" not in MODELOS:
        _, tf = librerias()
        MODELOS["voz"] = (
            desde_cache(tf.AutoTokenizer.from_pretrained, MODELO_VOZ),
            desde_cache(tf.VitsModel.from_pretrained, MODELO_VOZ).eval())
    return MODELOS["voz"]


def narrar(texto, ruta):
    """Sintetiza la narración de un texto y la guarda como WAV de 16 bits."""
    tokenizador, modelo = cargar_voz()
    entradas = tokenizador(texto, return_tensors="pt")
    torch.manual_seed(SEMILLA_VOZ)
    with torch.inference_mode():
        onda = modelo(**entradas).waveform[0].cpu().numpy()

    enteros = (np.clip(onda, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(ruta, "wb") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(modelo.config.sampling_rate)
        archivo.writeframes(enteros.tobytes())

    return ruta, len(enteros) / float(modelo.config.sampling_rate)


def espera_de(dato):
    """Calcula cuántos segundos permanece una pieza en pantalla."""
    base = max(SEGUNDOS_POR_FOTO, dato.get("duracion_video") or 0.0)
    duracion = dato.get("duracion_narracion") or 0.0
    if not duracion:
        return base
    return max(base, duracion + RESPIRO_NARRACION)


def cargar_mejora(nombre):
    """Carga el modelo de mejora seleccionado y lo conserva en memoria."""
    clave = "mejora " + nombre
    if clave in MODELOS:
        return MODELOS[clave]

    datos = MODELOS_MEJORA[nombre]
    if datos["tipo"] == "onnx":
        ruta = desde_cache(hf_hub_download, repo_id=datos["repositorio"],
                           filename=datos["archivo"])
        MODELOS[clave] = onnxruntime.InferenceSession(
            ruta, sess_options=opciones_onnx(),
            providers=["CPUExecutionProvider"])
    else:
        _, tf = librerias()
        MODELOS[clave] = (
            desde_cache(tf.AutoImageProcessor.from_pretrained,
                        datos["repositorio"]),
            desde_cache(tf.Swin2SRForImageSuperResolution.from_pretrained,
                        datos["repositorio"]).eval())
    return MODELOS[clave]


def cargar_colorizador():
    """Carga DDColor, el modelo de colorización."""
    if "color" not in MODELOS:
        ruta = desde_cache(hf_hub_download, repo_id=MODELO_COLOR,
                           filename=ARCHIVO_COLOR)
        MODELOS["color"] = onnxruntime.InferenceSession(
            ruta, sess_options=opciones_onnx(),
            providers=["CPUExecutionProvider"])
    return MODELOS["color"]


def nivel_de_color(imagen):
    """Mide la distancia promedio al gris en el espacio Lab."""
    bgr = cv2.cvtColor(np.array(imagen), cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor((bgr / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
    return float(np.sqrt((lab[:, :, 1:] ** 2).sum(axis=-1)).mean())


def color_propio(imagen):
    """Mide el color de la imagen que no se explica por la luminosidad."""
    lab = cv2.cvtColor(
        (cv2.cvtColor(np.array(imagen), cv2.COLOR_RGB2BGR) / 255.0)
        .astype(np.float32), cv2.COLOR_BGR2Lab)
    luz = lab[:, :, 0].ravel()
    ab = lab[:, :, 1:].reshape(-1, 2)
    grupos = np.clip((luz / 100.0 * GRUPOS_DE_LUZ).astype(int),
                     0, GRUPOS_DE_LUZ - 1)
    cuantos = np.maximum(np.bincount(grupos, minlength=GRUPOS_DE_LUZ), 1)
    tinte = np.stack([np.bincount(grupos, ab[:, k], GRUPOS_DE_LUZ) / cuantos
                      for k in (0, 1)], axis=1)
    return float(np.sqrt(((ab - tinte[grupos]) ** 2).sum(axis=1)).mean())


def esta_en_blanco_y_negro(imagen):
    """Indica si la fotografía es monocroma o sepia y conviene colorearla."""
    return color_propio(imagen) < LIMITE_GRIS


def colorizar_imagen(imagen):
    """Colorea una fotografía en blanco y negro."""
    sesion = cargar_colorizador()

    bgr = cv2.cvtColor(np.array(imagen), cv2.COLOR_RGB2BGR)
    img = (bgr / 255.0).astype(np.float32)
    alto, ancho = img.shape[:2]

    luz = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)[:, :, :1]

    chica = cv2.resize(img, (LADO_COLOR, LADO_COLOR),
                       interpolation=cv2.INTER_AREA)
    luz_chica = cv2.cvtColor(chica, cv2.COLOR_BGR2Lab)[:, :, :1]

    lab_gris = np.concatenate(
        [luz_chica, np.zeros_like(luz_chica), np.zeros_like(luz_chica)],
        axis=-1)
    rgb_gris = cv2.cvtColor(lab_gris, cv2.COLOR_Lab2RGB)

    entrada = np.ascontiguousarray(
        rgb_gris.transpose(2, 0, 1)[None].astype(np.float32))

    nombre = sesion.get_inputs()[0].name
    ab = sesion.run(None, {nombre: entrada})[0][0].transpose(1, 2, 0)

    ab = cv2.resize(ab, (ancho, alto))
    lab = np.concatenate([luz, ab], axis=-1)
    salida = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    salida = (salida * 255.0).clip(0, 255).round().astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(salida, cv2.COLOR_BGR2RGB))


def cargar_descripcion():
    """Carga Florence-2, el modelo de descripción de imágenes."""
    if "descripcion" not in MODELOS:
        torch_, tf = librerias()
        MODELOS["descripcion"] = (
            desde_cache(tf.AutoProcessor.from_pretrained, MODELO_DESCRIPCION),
            desde_cache(tf.Florence2ForConditionalGeneration.from_pretrained,
                        MODELO_DESCRIPCION, dtype=torch_.float32).eval())
    return MODELOS["descripcion"]


def cargar_detector():
    """Carga RT-DETR, el modelo de detección de objetos."""
    if "deteccion" not in MODELOS:
        _, tf = librerias()
        MODELOS["deteccion"] = (
            desde_cache(tf.AutoImageProcessor.from_pretrained,
                        MODELO_DETECCION),
            desde_cache(tf.RTDetrForObjectDetection.from_pretrained,
                        MODELO_DETECCION).eval())
    return MODELOS["deteccion"]


def cargar_traductor():
    """Carga Marian, el modelo de traducción al español."""
    if "traduccion" not in MODELOS:
        _, tf = librerias()
        MODELOS["traduccion"] = (
            desde_cache(tf.MarianTokenizer.from_pretrained, MODELO_TRADUCCION),
            desde_cache(tf.MarianMTModel.from_pretrained,
                        MODELO_TRADUCCION).eval())
    return MODELOS["traduccion"]


def reducir(imagen, lado):
    """Reduce la imagen para que su lado mayor no exceda el límite."""
    ancho, alto = imagen.size
    if not lado or max(ancho, alto) <= lado:
        return imagen
    factor = lado / float(max(ancho, alto))
    nuevo = (max(1, int(round(ancho * factor))),
             max(1, int(round(alto * factor))))
    return imagen.resize(nuevo, Image.LANCZOS)


def pasar_por_el_modelo(imagen, nombre_modelo):
    """Procesa la imagen completa con el modelo de mejora, sin mosaicos."""
    datos = MODELOS_MEJORA[nombre_modelo]
    escala = datos["escala"]
    ancho, alto = imagen.size

    if datos["tipo"] == "onnx":
        sesion = cargar_mejora(nombre_modelo)
        arreglo = np.asarray(imagen, dtype=np.float32) / 255.0
        sobra_alto = (-alto) % 4
        sobra_ancho = (-ancho) % 4
        if sobra_alto or sobra_ancho:
            arreglo = np.pad(arreglo,
                             ((0, sobra_alto), (0, sobra_ancho), (0, 0)),
                             mode="edge")
        arreglo = np.transpose(arreglo, (2, 0, 1))[np.newaxis, :]
        salida = sesion.run(None, {sesion.get_inputs()[0].name: arreglo})[0]
        pixeles = np.transpose(np.clip(salida[0], 0.0, 1.0), (1, 2, 0))
    else:
        procesador, modelo = cargar_mejora(nombre_modelo)
        entradas = procesador(imagen, return_tensors="pt")
        with torch.inference_mode():
            salida = modelo(**entradas)
        bruto = salida.reconstruction.data.squeeze().float().cpu().clamp(0, 1)
        pixeles = np.moveaxis(bruto.numpy(), 0, -1)

    resultado = Image.fromarray((pixeles * 255.0).round().astype(np.uint8))
    return resultado.crop((0, 0, ancho * escala, alto * escala))


def mejorar_imagen(imagen, nombre_modelo):
    """Aumenta la resolución; si falta memoria, reintenta en mosaicos."""
    for lado in (LADO_MOSAICO, 192, 128):
        try:
            return mejorar_por_mosaicos(imagen, nombre_modelo, lado)
        except Exception as falla:
            if "alloc" not in str(falla).lower():
                raise
            gc.collect()
    raise gr.Error("No hay memoria suficiente para mejorar esta "
                   "fotografía. Cierra otros programas o baja el lado "
                   "máximo de entrada.")


def mejorar_por_mosaicos(imagen, nombre_modelo, lado_mosaico):
    """Aumenta la resolución, dividida en mosaicos si es necesario."""
    escala = MODELOS_MEJORA[nombre_modelo]["escala"]
    ancho, alto = imagen.size

    if max(ancho, alto) <= lado_mosaico:
        return pasar_por_el_modelo(imagen, nombre_modelo)

    suma = np.zeros((alto * escala, ancho * escala, 3), dtype=np.float32)
    pesos = np.zeros((alto * escala, ancho * escala, 1), dtype=np.float32)

    for arriba in range(0, alto, lado_mosaico):
        for izquierda in range(0, ancho, lado_mosaico):
            derecha = min(izquierda + lado_mosaico, ancho)
            abajo = min(arriba + lado_mosaico, alto)

            margen_izq = max(0, izquierda - SOLAPE_MOSAICO)
            margen_arr = max(0, arriba - SOLAPE_MOSAICO)
            margen_der = min(ancho, derecha + SOLAPE_MOSAICO)
            margen_aba = min(alto, abajo + SOLAPE_MOSAICO)

            trozo = imagen.crop((margen_izq, margen_arr,
                                 margen_der, margen_aba))
            mejorado = np.asarray(pasar_por_el_modelo(trozo, nombre_modelo),
                                  dtype=np.float32)

            sobra_izq = (izquierda - margen_izq) * escala
            sobra_arr = (arriba - margen_arr) * escala
            sobra_der = (margen_der - derecha) * escala
            sobra_aba = (margen_aba - abajo) * escala

            peso = (desvanecer(mejorado.shape[0], sobra_arr, sobra_aba)
                    [:, np.newaxis] *
                    desvanecer(mejorado.shape[1], sobra_izq, sobra_der)
                    [np.newaxis, :])[:, :, np.newaxis]

            fila = slice(margen_arr * escala, margen_aba * escala)
            columna = slice(margen_izq * escala, margen_der * escala)
            suma[fila, columna] += mejorado * peso
            pesos[fila, columna] += peso

    return Image.fromarray(
        np.clip(suma / pesos, 0, 255).round().astype(np.uint8))


def desvanecer(largo, principio, final):
    """Genera la rampa de pesos de un mosaico a lo largo de un eje."""
    rampa = np.ones(largo, dtype=np.float32)
    if principio > 0:
        rampa[:principio] = np.linspace(0.0, 1.0, principio, endpoint=False)
    if final > 0:
        rampa[largo - final:] = np.linspace(1.0, 0.0, final, endpoint=False)
    return rampa


def oraciones(texto):
    """Divide un texto en oraciones."""
    return [o for o in re.split(r"(?<=[.!?])\s+", texto.strip()) if o]


PALABRAS_DE_TEXTO_IMPRESO = re.compile(
    r"\b(text|watermark|caption|logo)\b", re.IGNORECASE)


def describir_imagen(imagen):
    """Genera la descripción en inglés de la imagen con Florence-2."""
    procesador, modelo = cargar_descripcion()
    entradas = procesador(text=TAREA_DESCRIPCION, images=imagen,
                          return_tensors="pt")
    with torch.inference_mode():
        tokens = modelo.generate(**entradas, max_new_tokens=100,
                                 num_beams=3, do_sample=False)
    crudo = procesador.batch_decode(tokens, skip_special_tokens=False)[0]
    texto = procesador.post_process_generation(
        crudo, task=TAREA_DESCRIPCION, image_size=imagen.size)
    texto = str(texto.get(TAREA_DESCRIPCION, texto)).strip()
    limpias = [o for o in oraciones(texto)
               if not PALABRAS_DE_TEXTO_IMPRESO.search(o)]
    limpias = limpias or [texto]
    return " ".join(limpias[:ORACIONES_NARRADAS])


def detectar(imagen):
    """Cuenta los objetos y las personas presentes en la imagen."""
    procesador, modelo = cargar_detector()
    entradas = procesador(images=imagen, return_tensors="pt")
    with torch.inference_mode():
        salida = modelo(**entradas)
    encontrados = procesador.post_process_object_detection(
        salida, target_sizes=torch.tensor([imagen.size[::-1]]),
        threshold=UMBRAL_DETECCION)[0]

    conteo = {}
    for etiqueta in encontrados["labels"]:
        nombre = modelo.config.id2label[int(etiqueta)]
        conteo[nombre] = conteo.get(nombre, 0) + 1
    return conteo


BLANCO_Y_NEGRO = re.compile(
    r"\b(?:black[- ]and[- ]white|monochrome|sepia|gr[ae]yscale)\s+"
    r"(?=(?:photo|photograph|image|picture|portrait|shot|snapshot)\b)",
    re.IGNORECASE)
SOLO_BLANCO_Y_NEGRO = re.compile(
    r"^(?:the |this )?(?:image|photo|photograph|picture)\s+(?:is|was)\s+"
    r"(?:taken\s+)?in\s+(?:black[- ]and[- ]white|sepia|monochrome)\.?$",
    re.IGNORECASE)


def quitar_blanco_y_negro(descripcion):
    """Elimina de la descripción la mención al blanco y negro."""
    partes = [BLANCO_Y_NEGRO.sub("", o) for o in oraciones(descripcion)
              if not SOLO_BLANCO_Y_NEGRO.match(o)]
    return " ".join(partes) if partes else descripcion


def corregir_conteo(descripcion, personas):
    """Sustituye el número de personas de la descripción por el del detector."""
    if personas < 1 or personas > 10:
        return descripcion, False

    partes = oraciones(descripcion)
    if len(partes) > 1:
        primera, cambio = corregir_conteo(partes[0], personas)
        return " ".join([primera] + partes[1:]), cambio

    patron = r"\b(%s)\s+((?:\w+\s+){0,2}?(?:%s))\b" % (
        "|".join(NUMEROS), "|".join(PALABRAS_PERSONA))
    encontrado = re.search(patron, descripcion, re.IGNORECASE)
    if not encontrado:
        return descripcion, False

    if NUMEROS.index(encontrado.group(1).lower()) == personas:
        return descripcion, False

    nuevo = "%s %s" % (NUMEROS[personas], encontrado.group(2))
    return descripcion[:encontrado.start()] + nuevo + \
        descripcion[encontrado.end():], True


ARRANQUES = [
    (r"^La imagen muestra (?:una |la )?((?:vieja |antigua )?"
     r"foto(?:grafía)?(?: antigua| vieja)?(?: en blanco y negro)?) de ",
     r"Es una \1 de "),
    (r"^La imagen muestra (?:a |al )?", "En la foto hay "),
    (r"^La imagen es ", "Es "),
    (r"^Esta es una imagen de ", "Es "),
]


def traducir(texto):
    """Traduce la descripción al español, oración por oración."""
    tokenizador, modelo = cargar_traductor()
    partes = oraciones(texto)
    if not partes:
        return ""
    entradas = tokenizador(partes, return_tensors="pt", padding=True)
    with torch.inference_mode():
        tokens = modelo.generate(**entradas, max_new_tokens=80)
    traducido = " ".join(
        tokenizador.decode(t, skip_special_tokens=True).strip()
        for t in tokens)
    for patron, cambio in ARRANQUES:
        traducido = re.sub(patron, cambio, traducido)
    return traducido


def nombre_limpio(ruta):
    """Devuelve el nombre del archivo sin extensión."""
    return os.path.splitext(os.path.basename(ruta))[0]


def es_video(ruta):
    """Indica si el archivo es un video según su extensión."""
    return os.path.splitext(ruta)[1].lower() in EXTENSIONES_VIDEO


def separar(archivos):
    """Separa los archivos en fotografías y videos, con sus límites."""
    archivos = archivos or []
    fotos = [r for r in archivos if not es_video(r)][:MAXIMO_FOTOS]
    videos = [r for r in archivos if es_video(r)][:MAXIMO_VIDEOS]
    return fotos, videos


def a_multiplo(valor, multiplo=8):
    """Redondea al múltiplo más cercano, con el múltiplo como mínimo."""
    return max(multiplo, int(round(valor / float(multiplo))) * multiplo)


def datos_del_clip(ruta, estilo_video):
    """Calcula el clip de un video según el estilo seleccionado."""
    estilo = ESTILOS_DE_VIDEO[estilo_video]
    multiplo = 16 if estilo["tipo"] in ("difusion", "comfy") else 8
    return datos_de_video(ruta, estilo.get("segundos_maximos", SEGUNDOS_VIDEO),
                          estilo.get("lado", LADO_VIDEO),
                          estilo.get("fps", FPS_VIDEO),
                          multiplo=multiplo)


def datos_de_video(ruta, segundos_maximos=SEGUNDOS_VIDEO, lado=LADO_VIDEO,
                   fps_objetivo=FPS_VIDEO, multiplo=8):
    """Calcula las dimensiones, los cuadros y la duración del clip."""
    captura = cv2.VideoCapture(ruta)
    if not captura.isOpened():
        raise gr.Error("No se pudo abrir el video %s." % os.path.basename(ruta))
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = captura.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    captura.release()
    if fps <= 0 or fps > 240:
        fps = 30.0
    fps_salida = min(float(fps_objetivo), fps)
    duracion = total / fps if total > 0 else segundos_maximos
    segundos = min(segundos_maximos, duracion)
    factor = min(1.0, lado / float(max(ancho, alto, 1)))
    return {"fps": fps, "fps_salida": fps_salida,
            "cuadros": max(1, int(segundos * fps_salida)),
            "medidas": (a_multiplo(ancho * factor, multiplo),
                        a_multiplo(alto * factor, multiplo))}


def leer_video(ruta, datos):
    """Genera los cuadros RGB reducidos, uno a la vez."""
    captura = cv2.VideoCapture(ruta)
    paso = datos["fps"] / datos["fps_salida"]
    siguiente = 0.0
    indice = 0
    entregados = 0
    try:
        while entregados < datos["cuadros"]:
            listo, cuadro = captura.read()
            if not listo:
                break
            if indice + 1e-6 >= siguiente:
                cuadro = cv2.resize(cuadro, datos["medidas"],
                                    interpolation=cv2.INTER_AREA)
                yield cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB)
                entregados += 1
                siguiente += paso
            indice += 1
    finally:
        captura.release()


def escritor_de_video(ruta, medidas, fps):
    """Abre un escritor MP4 H.264 en yuv420p, compatible con los navegadores."""
    import imageio_ffmpeg
    escritor = imageio_ffmpeg.write_frames(
        ruta, medidas, fps=fps, codec="libx264", pix_fmt_out="yuv420p",
        quality=7, macro_block_size=1, ffmpeg_log_level="error")
    escritor.send(None)
    return escritor


def modelo_de_estilo(archivo):
    """Devuelve la ruta del modelo de AnimeGANv3 y lo descarga si falta."""
    ruta = os.path.join(CARPETA_MODELOS, archivo)
    if not os.path.exists(ruta):
        import urllib.request
        if not os.path.isdir(CARPETA_MODELOS):
            os.makedirs(CARPETA_MODELOS)
        temporal = ruta + ".descargando"
        urllib.request.urlretrieve(URL_ANIMEGAN + archivo, temporal)
        os.replace(temporal, ruta)
    return ruta


# La interfaz atiende varias peticiones en hilos distintos, de modo que dos
# de ellas podrían cargar el mismo modelo al mismo tiempo y duplicar el
# consumo de memoria. Los candados obligan a que la carga y la inferencia
# ocurran de una en una.
_CANDADO_MODELOS = threading.Lock()
_CANDADO_INFERENCIA = threading.Lock()

# Se conserva el último resultado para no repetir la inferencia cuando la
# misma fotografía se vuelve a pedir con los mismos ajustes.
_ULTIMO_RESULTADO_SDXL = {"clave": None, "imagen": None}


def cargar_sdxl_foto():
    """Carga el modelo de difusión que aplica el estilo de animación.

    Intervienen tres piezas. SDXL genera la imagen, el LoRA orienta el estilo
    hacia la animación japonesa, y ControlNet recibe los contornos de la
    fotografía original para que la composición de la escena se conserve.

    Con tarjeta gráfica se trabaja en media precisión, que ocupa la mitad de
    memoria. Sin ella se emplea precisión sencilla, que es la única admitida
    en procesador.
    """
    clave = "sdxl_foto"
    with _CANDADO_MODELOS:
        if clave not in MODELOS:
            librerias()
            try:
                from diffusers import (
                    AutoencoderKL,
                    ControlNetModel,
                    DPMSolverMultistepScheduler,
                    StableDiffusionXLControlNetImg2ImgPipeline,
                )
            except ImportError:
                raise gr.Error(
                    "Falta instalar diffusers. Ejecuta en tu .venv: "
                    "pip install -U diffusers accelerate peft safetensors"
                )

            usa_cuda = torch.cuda.is_available()
            tipo_dato = torch.float16 if usa_cuda else torch.float32
            extra_fp16 = {"variant": "fp16"} if usa_cuda else {}

            vae = AutoencoderKL.from_pretrained(
                "madebyollin/sdxl-vae-fp16-fix" if usa_cuda else "stabilityai/sdxl-vae",
                torch_dtype=tipo_dato,
            )
            controlnet = ControlNetModel.from_pretrained(
                "diffusers/controlnet-canny-sdxl-1.0",
                torch_dtype=tipo_dato,
                **extra_fp16,
            )
            pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
                "stabilityai/stable-diffusion-xl-base-1.0",
                vae=vae,
                controlnet=controlnet,
                torch_dtype=tipo_dato,
                use_safetensors=True,
                **extra_fp16,
            )
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, use_karras_sigmas=True
            )
            ruta_local = os.path.join(CARPETA_MODELOS, LORA_SDXL_LOCAL)
            try:
                if os.path.exists(ruta_local):
                    pipe.load_lora_weights(
                        CARPETA_MODELOS,
                        weight_name=LORA_SDXL_LOCAL,
                    )
                else:
                    pipe.load_lora_weights(
                        LORA_SDXL_REPO,
                        weight_name=LORA_SDXL_ARCHIVO,
                    )
                pipe.fuse_lora(lora_scale=1.20)
            except Exception as aviso_lora:
                print("Aviso: no se pudo cargar el LoRA SDXL:", aviso_lora)
                try:
                    pipe.unload_lora_weights()
                except Exception:
                    pass

            if usa_cuda:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if vram_gb >= 7.5:
                    pipe.to("cuda")
                elif hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()
            else:
                pipe.to("cpu")

            MODELOS[clave] = pipe
    return MODELOS[clave]


def _preparar_base_ghibli(imagen):
    """Recupera el contraste y la nitidez antes de aplicar el estilo.

    Una fotografía apagada produce un resultado cubierto por un velo grisáceo,
    porque el modelo interpreta la falta de contraste como parte de la escena
    y la reproduce. El ajuste previo evita ese efecto.
    """
    rgb = np.asarray(imagen, dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    p2, p98 = np.percentile(l, (2, 98))
    if p98 > p2 + 10:
        l = np.clip((l.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    corregida = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    desenfoque = cv2.GaussianBlur(corregida, (0, 0), 1.4)
    nitida = cv2.addWeighted(corregida, 1.35, desenfoque, -0.35, 0)
    return Image.fromarray(nitida)


def _extraer_bordes_limpios(imagen_rgb):
    """Obtiene los contornos de la imagen con el detector de Canny.

    Los umbrales se calculan a partir de la mediana de intensidad de cada
    fotografía en lugar de fijarse de antemano, porque un valor único genera
    contornos en exceso en las imágenes claras y casi ninguno en las oscuras.
    """
    suave = cv2.bilateralFilter(imagen_rgb, 11, 75, 75)
    gris = cv2.cvtColor(suave, cv2.COLOR_RGB2GRAY)
    mediana = float(np.median(gris))
    bajo = int(max(40, min(110, 0.65 * mediana)))
    alto = int(max(100, min(230, 1.55 * mediana)))
    bordes = cv2.Canny(gris, bajo, alto)
    bordes = cv2.dilate(bordes, np.ones((2, 2), np.uint8), iterations=1)
    return Image.fromarray(np.stack([bordes] * 3, axis=-1))


def estilizar_foto_sdxl(imagen, fuerza=0.64):
    """Transforma la fotografía al estilo de la animación japonesa.

    La fuerza determina cuánto se aparta el resultado de la imagen original.
    Un valor alto produce un estilo más marcado y una semejanza menor con la
    fotografía de partida.

    Los contornos extraídos se entregan a ControlNet, lo cual mantiene la
    disposición de la escena aunque el resto de la imagen sea generado.
    """
    pipe = cargar_sdxl_foto()
    ancho_orig, alto_orig = imagen.size
    clave_cache = (
        hashlib.md5(imagen.tobytes()).hexdigest(),
        ancho_orig,
        alto_orig,
        round(float(fuerza), 4),
    )

    with _CANDADO_INFERENCIA:
        if _ULTIMO_RESULTADO_SDXL["clave"] == clave_cache:
            return _ULTIMO_RESULTADO_SDXL["imagen"].copy()

        lado_objetivo = LADO_SDXL if torch.cuda.is_available() else 768
        factor = lado_objetivo / float(max(ancho_orig, alto_orig, 1))
        ancho_sd = a_multiplo(ancho_orig * factor, 64)
        alto_sd = a_multiplo(alto_orig * factor, 64)

        escalada = imagen.resize((ancho_sd, alto_sd), Image.LANCZOS)
        base = _preparar_base_ghibli(escalada)
        img_control = _extraer_bordes_limpios(np.asarray(base))

        generador = torch.Generator(device="cpu").manual_seed(42)
        pasos = 20 if torch.cuda.is_available() else 14
        resultado = pipe(
            prompt=(
                "StdGBRedmAF, Studio Ghibli, studio ghibli 2d anime film still, "
                "hayao miyazaki art style, crisp ink lineart, expressive anime eyes, "
                "hand-painted watercolor background, rich colors, soft sunlight, masterpiece"
            ),
            negative_prompt=(
                "photorealistic, 3d render, cgi, live action, photograph, blurry, hazy, "
                "washed out, faded, low contrast, foggy, deformed face, ugly, "
                "distorted eyes, extra fingers, watermark, noise"
            ),
            image=base,
            control_image=img_control,
            strength=fuerza,
            controlnet_conditioning_scale=0.75,
            guidance_scale=7.5,
            num_inference_steps=pasos,
            generator=generador,
        ).images[0]

        salida = resultado.resize((ancho_orig * 2, alto_orig * 2), Image.LANCZOS)
        _ULTIMO_RESULTADO_SDXL["clave"] = clave_cache
        _ULTIMO_RESULTADO_SDXL["imagen"] = salida.copy()
        return salida


def cargar_estilo(nombre):
    """Carga el modelo de AnimeGANv3 del estilo seleccionado."""
    clave = "estilo " + nombre
    with _CANDADO_MODELOS:
        if clave not in MODELOS:
            ruta = modelo_de_estilo(ESTILOS_DE_VIDEO[nombre]["archivo"])
            MODELOS[clave] = onnxruntime.InferenceSession(
                ruta, sess_options=opciones_onnx(),
                providers=["CPUExecutionProvider"])
    return MODELOS[clave]


def retocar(cuadro, saturacion=1.18, nitidez=0.6):
    """Aumenta la saturación y la nitidez después del estilo anime."""
    hsv = cv2.cvtColor(cuadro, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturacion, 0, 255)
    cuadro = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    borroso = cv2.GaussianBlur(cuadro, (0, 0), 1.2)
    return cv2.addWeighted(cuadro, 1 + nitidez, borroso, -nitidez, 0)


def _pasar_animegan(sesion, cuadro):
    """Ejecuta una pasada de AnimeGANv3 sobre un fotograma."""
    entrada = cuadro.astype(np.float32) / 127.5 - 1.0
    salida = sesion.run(
        None, {sesion.get_inputs()[0].name: entrada[np.newaxis]}
    )[0][0]
    salida = ((np.clip(salida, -1.0, 1.0) + 1.0) * 127.5).round().astype(np.uint8)
    if salida.shape[:2] != cuadro.shape[:2]:
        salida = cv2.resize(salida, (cuadro.shape[1], cuadro.shape[0]),
                            interpolation=cv2.INTER_AREA)
    return retocar(salida)


def aplicar_estilo(cuadro, nombre):
    """Aplica a un fotograma el estilo elegido.

    Corresponde a los estilos que se resuelven dentro de esta aplicación, es
    decir AnimeGANv3 y Real-ESRGAN. El estilo Ghibli Pro no pasa por aquí,
    puesto que trata la secuencia completa y no cuadro por cuadro.
    """
    tipo = ESTILOS_DE_VIDEO[nombre]["tipo"]
    if tipo == "anime":
        sesion = cargar_estilo(nombre)
        return _pasar_animegan(sesion, cuadro)
    if tipo == "esrgan":
        return np.asarray(mejorar_imagen(Image.fromarray(cuadro), "Rápida"))
    return cuadro


# ---------------------------------------------------------------------------
# Integración con ComfyUI para el estilo de animación en video
# ---------------------------------------------------------------------------

def comfyui_disponible():
    """Indica si el servidor local de ComfyUI se encuentra en ejecución.

    Se consulta antes de emplear el estilo Ghibli Pro, de modo que la ausencia
    del servidor se comunique con un aviso comprensible y no con una falla de
    red a media ejecución.
    """
    try:
        req = urllib.request.Request(COMFYUI_URL + "/system_stats")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def ruta_workflow_comfyui(nombre_archivo):
    """Localiza el archivo del flujo de trabajo que se enviará a ComfyUI.

    Se busca primero en la carpeta workflows y después junto a app.py, para
    admitir las dos formas en que suele distribuirse el proyecto.
    """
    for base in (CARPETA_WORKFLOWS, CARPETA):
        ruta = os.path.join(base, nombre_archivo)
        if os.path.isfile(ruta):
            return ruta
    raise gr.Error(
        "No se encontró el archivo %s. Guárdalo en la carpeta 'workflows' "
        "o junto a app.py." % nombre_archivo
    )


def buscar_nodos_por_clase(wf, clase):
    """Devuelve los nodos del flujo de trabajo que son de la clase indicada.

    Un flujo de ComfyUI se describe como un conjunto de nodos numerados, y
    esos números cambian cada vez que el flujo se edita. Localizar los nodos
    por su clase evita que el programa dependa de ellos.
    """
    return [nodo for nodo in wf.values() if nodo.get("class_type") == clase]


def clip_tiene_rostros(ruta_video, muestras=6):
    """Indica si en el video aparecen rostros.

    Se examinan varios fotogramas repartidos a lo largo del clip y no
    únicamente el primero, puesto que una persona puede entrar en escena
    después del inicio.

    El resultado decide cuál de los dos flujos de trabajo se emplea, ya que
    las escenas con personas reciben un tratamiento facial adicional.
    """
    captura = cv2.VideoCapture(ruta_video)
    if not captura.isOpened():
        return False
    total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        if total > 0:
            indices = sorted(set(
                int(round(i * (total - 1) / float(max(1, muestras - 1))))
                for i in range(min(total, muestras))
            ))
            for idx in indices:
                captura.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, cuadro = captura.read()
                if not ok:
                    continue
                rgb = cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB)
                if buscar_caras(Image.fromarray(rgb)):
                    return True
        else:
            leidos = 0
            while leidos < muestras * 8:
                ok, cuadro = captura.read()
                if not ok:
                    break
                if leidos % 8 == 0:
                    rgb = cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB)
                    if buscar_caras(Image.fromarray(rgb)):
                        return True
                leidos += 1
    finally:
        captura.release()
    return False


def preparar_workflow_wan(ruta_video, clip, nombre_archivo_comfy):
    """Ajusta el flujo de trabajo a las características del clip.

    Se escriben en el flujo la duración, las medidas y el número de fotogramas
    del video, y se asigna una semilla distinta en cada ejecución para que dos
    corridas del mismo clip no entreguen un resultado idéntico.
    """
    hay_rostros = clip_tiene_rostros(ruta_video)
    archivo_json = (
        "wan_vace_ghibli_rostros.json"
        if hay_rostros
        else "wan_vace_ghibli.json"
    )
    ruta_json = ruta_workflow_comfyui(archivo_json)
    with open(ruta_json, "r", encoding="utf-8") as f:
        wf = json.load(f)

    if any("inputs" not in v or "class_type" not in v
           for v in wf.values() if isinstance(v, dict)):
        raise gr.Error(
            "El archivo %s no está en formato API. En ComfyUI expórtalo con "
            "Workflow → Export (API)." % archivo_json
        )

    ancho, alto = clip["medidas"]
    cuadros_wan = max(5, ((int(clip["cuadros"]) - 1) // 4) * 4 + 1)
    fps = int(round(clip["fps_salida"]))

    nodos_load = buscar_nodos_por_clase(wf, "VHS_LoadVideo")
    if not nodos_load:
        raise gr.Error("El workflow %s no contiene un nodo VHS_LoadVideo." % archivo_json)
    nodo_load = nodos_load[0]
    nodo_load["inputs"]["video"] = nombre_archivo_comfy
    nodo_load["inputs"]["force_rate"] = fps
    nodo_load["inputs"]["custom_width"] = ancho
    nodo_load["inputs"]["custom_height"] = alto
    nodo_load["inputs"]["frame_load_cap"] = cuadros_wan

    nodos_lineart = buscar_nodos_por_clase(wf, "LineartStandardPreprocessor")
    if nodos_lineart:
        nodos_lineart[0]["inputs"]["resolution"] = min(ancho, alto)

    nodos_vace = buscar_nodos_por_clase(wf, "WanVaceToVideo")
    if not nodos_vace:
        raise gr.Error("El workflow %s no contiene un nodo WanVaceToVideo." % archivo_json)
    nodo_vace = nodos_vace[0]
    nodo_vace["inputs"]["width"] = ancho
    nodo_vace["inputs"]["height"] = alto
    nodo_vace["inputs"]["length"] = cuadros_wan

    nodos_combine = buscar_nodos_por_clase(wf, "VHS_VideoCombine")
    if nodos_combine:
        nodos_combine[0]["inputs"]["frame_rate"] = fps

    for ksampler in buscar_nodos_por_clase(wf, "KSamplerAdvanced"):
        ksampler["inputs"]["noise_seed"] = random.randint(1, 2**50)

    return wf, hay_rostros


def subir_video_comfyui(ruta_video):
    """Transfiere el clip a la carpeta de entrada de ComfyUI.

    El servidor únicamente procesa archivos que ya se encuentran en su propio
    sistema, de manera que el video debe enviarse antes de encolar el trabajo.
    """
    boundary = "----PortarretratoBoundary" + uuid.uuid4().hex
    nombre_remoto = "portarretrato_%s_%s" % (
        uuid.uuid4().hex[:8], os.path.basename(ruta_video)
    )
    with open(ruta_video, "rb") as f:
        contenido = f.read()

    cuerpo = (
        ("--%s\r\n"
         'Content-Disposition: form-data; name="image"; filename="%s"\r\n'
         "Content-Type: video/mp4\r\n\r\n" % (boundary, nombre_remoto)).encode("utf-8")
        + contenido
        + ("\r\n--%s\r\n"
           'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'
           "--%s--\r\n" % (boundary, boundary)).encode("utf-8")
    )

    req = urllib.request.Request(
        COMFYUI_URL + "/upload/image",
        data=cuerpo,
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            datos = json.loads(resp.read().decode("utf-8"))
    except Exception as falla:
        raise gr.Error("No se pudo subir el video a ComfyUI: %s" % falla)

    subcarpeta = datos.get("subfolder", "")
    nombre = datos.get("name", nombre_remoto)
    return "%s/%s" % (subcarpeta, nombre) if subcarpeta else nombre


def descargar_salida_comfyui(info_archivo, destino):
    """Recupera del servidor el video ya procesado."""
    params = urllib.parse.urlencode({
        "filename": info_archivo["filename"],
        "subfolder": info_archivo.get("subfolder", ""),
        "type": info_archivo.get("type", "output"),
    })
    url = "%s/view?%s" % (COMFYUI_URL, params)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(destino, "wb") as f:
            shutil.copyfileobj(resp, f)
    except Exception as falla:
        raise gr.Error("No se pudo descargar el video terminado desde ComfyUI: %s" % falla)


def liberar_vram_comfyui():
    """Solicita a ComfyUI que libere la memoria de la tarjeta gráfica.

    Los modelos permanecen cargados una vez terminado el procesamiento, y esa
    memoria hace falta para las etapas que siguen.
    """
    try:
        datos = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            COMFYUI_URL + "/free",
            data=datos,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5).close()
    except Exception:
        pass


def estilizar_video_comfyui(ruta_video, clip, ruta_final):
    """Aplica el estilo de animación al video mediante Wan 2.1 VACE.

    A diferencia del tratamiento cuadro por cuadro, el modelo considera la
    secuencia completa, con lo cual mantiene la coherencia entre fotogramas y
    evita el parpadeo que delata a los métodos anteriores.

    Se entregan mensajes de avance conforme el servidor progresa, porque el
    proceso tarda varios minutos y de otro modo la interfaz parecería
    detenida.
    """
    if not comfyui_disponible():
        raise gr.Error(
            "ComfyUI no está abierto en %s. Inícialo primero para usar "
            "el estilo Ghibli Pro." % COMFYUI_URL
        )

    yield "analizando rostros y preparando workflow..."
    nombre_comfy = subir_video_comfyui(ruta_video)
    wf, hay_rostros = preparar_workflow_wan(ruta_video, clip, nombre_comfy)
    etiqueta = "con refuerzo facial" if hay_rostros else "escena general"

    client_id = uuid.uuid4().hex
    payload = json.dumps({"prompt": wf, "client_id": client_id}).encode("utf-8")
    req = urllib.request.Request(
        COMFYUI_URL + "/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            respuesta = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detalle = err.read().decode("utf-8", errors="ignore")
        raise gr.Error("ComfyUI rechazó el workflow: %s" % detalle[:240])
    except Exception as falla:
        raise gr.Error("Error al enviar el workflow a ComfyUI: %s" % falla)

    prompt_id = respuesta.get("prompt_id")
    if not prompt_id:
        raise gr.Error("ComfyUI no devolvió un identificador de tarea válido.")

    inicio = time.perf_counter()
    archivo_salida = None
    while True:
        time.sleep(1.5)
        transcurrido = int(time.perf_counter() - inicio)
        yield "Wan 2.1 VACE (%s), %d s..." % (etiqueta, transcurrido)

        try:
            with urllib.request.urlopen(
                "%s/history/%s" % (COMFYUI_URL, prompt_id), timeout=10
            ) as resp:
                historial = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue

        if prompt_id not in historial:
            continue

        tarea = historial[prompt_id]
        estado = tarea.get("status", {})
        if estado.get("status_str") == "error":
            raise gr.Error(
                "Ocurrió un error en ComfyUI al generar el video. "
                "Revisa la consola de ComfyUI para ver el detalle."
            )

        salidas = tarea.get("outputs", {})
        for nodo_out in salidas.values():
            for clave_media in ("gifs", "videos"):
                lista = nodo_out.get(clave_media) or []
                for item in lista:
                    if item.get("filename", "").lower().endswith(
                        (".mp4", ".webm", ".mkv", ".mov")
                    ):
                        archivo_salida = item
                        break
                if archivo_salida:
                    break
            if archivo_salida:
                break

        if archivo_salida:
            break

        if estado.get("completed"):
            raise gr.Error(
                "ComfyUI terminó el flujo pero no generó ningún archivo MP4 "
                "en VHS_VideoCombine."
            )

    yield "descargando video generado..."
    descargar_salida_comfyui(archivo_salida, ruta_final)


def agregar_narracion(ruta_video, ruta_audio, destino):
    """Integra la narración dentro del archivo de video.

    Se genera una copia con el audio incorporado, destinada a la descarga, y
    se conserva aparte el video sin narración, que es el que se reproduce en
    la página.
    """
    import subprocess

    import imageio_ffmpeg
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-i", ruta_video, "-i", ruta_audio, "-c:v", "copy", "-c:a", "aac",
         destino],
        check=True, capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def leer_creditos():
    """Lee los créditos de los videos, indexados por nombre de archivo."""
    creditos = {}
    try:
        with open(RUTA_CREDITOS, encoding="utf-8") as archivo:
            lineas = archivo.read().splitlines()
    except OSError:
        return creditos
    actual = None
    for linea in lineas:
        limpia = linea.strip()
        if limpia and not linea.startswith(" ") and es_video(limpia):
            actual = nombre_limpio(limpia)
        elif actual and limpia.startswith("Autor:"):
            limpia = re.sub(r"\s*\(.*?\)", "", limpia)
            autor, _, licencia = limpia.partition("Licencia:")
            licencia = re.split(r"\.\s", licencia.strip() + " ")[0]
            creditos[actual] = "%s Licencia: %s." % (
                autor.strip(), licencia.strip().rstrip("."))
    return creditos


CREDITOS_VIDEO = leer_creditos()


def archivos_de_la_carpeta():
    """Devuelve las fotografías y videos de multimedia/ en orden alfabético."""
    if not os.path.isdir(CARPETA_MULTIMEDIA):
        return []
    rutas = [os.path.join(CARPETA_MULTIMEDIA, nombre)
             for nombre in sorted(os.listdir(CARPETA_MULTIMEDIA))
             if not nombre.startswith(".")]
    fotos = [r for r in rutas
             if os.path.splitext(r)[1].lower() in EXTENSIONES_FOTO]
    videos = [r for r in rutas if es_video(r)]
    return fotos[:MAXIMO_FOTOS] + videos[:MAXIMO_VIDEOS]


_HUELLAS_CONTENIDO = {}


def huella_de_contenido(ruta):
    """Identifica un archivo por su contenido, no por su nombre."""
    llave = _huella(ruta)
    if llave not in _HUELLAS_CONTENIDO:
        suma = hashlib.sha1()
        with open(ruta, "rb") as archivo:
            for bloque in iter(lambda: archivo.read(1 << 20), b""):
                suma.update(bloque)
        _HUELLAS_CONTENIDO[llave] = suma.hexdigest()[:16]
    return _HUELLAS_CONTENIDO[llave]


def ajustes_de_foto(nombre_modelo, limite, arreglar_caras, colorear,
                    en_espanol, narrar_en_voz, estilo_foto="Natural"):
    """Devuelve los ajustes que determinan el resultado de una fotografía."""
    return {"tipo": "foto", "calidad": nombre_modelo, "lado": limite,
            "caras": bool(arreglar_caras), "color": bool(colorear),
            "colorizador": 3, "oraciones": ORACIONES_NARRADAS,
            "espanol": bool(en_espanol), "voz": bool(narrar_en_voz),
            "estilo_foto": estilo_foto}


def ajustes_de_video(estilo_video, en_espanol, narrar_en_voz):
    """Devuelve los ajustes que determinan el resultado de un video."""
    estilo = ESTILOS_DE_VIDEO[estilo_video]
    return {"tipo": "video", "estilo": estilo_video,
            "modelo": estilo.get("archivo", estilo["tipo"]),
            "lado": estilo.get("lado", LADO_VIDEO),
            "fps": estilo.get("fps", FPS_VIDEO),
            "segundos": estilo.get("segundos_maximos", SEGUNDOS_VIDEO),
            "retoque": estilo["tipo"] == "anime",
            "espanol": bool(en_espanol), "voz": bool(narrar_en_voz)}


def clave_guardada(ruta, ajustes):
    """Devuelve el nombre de la carpeta de resultados de una pieza."""
    ajustes = dict(ajustes, version=VERSION_GUARDADOS)
    texto = json.dumps(ajustes, sort_keys=True)
    return "%s_%s_%s" % (ajustes["tipo"], huella_de_contenido(ruta),
                         hashlib.sha1(texto.encode("utf-8")).hexdigest()[:10])


CAMPOS_GUARDADOS = ("tipo", "descripcion", "descripcion_ingles", "objetos",
                    "corregida", "caras_arregladas", "coloreada",
                    "duracion_narracion", "ancho_entrada", "alto_entrada",
                    "ancho_salida", "alto_salida", "duracion_video", "estilo",
                    "estilo_foto", "clip")
ARCHIVOS_GUARDADOS = ("mejorada", "narracion", "descarga", "antes")


def leer_guardado(clave):
    """Devuelve la pieza guardada con esa clave, o None si está incompleta."""
    carpeta = os.path.join(CARPETA_GUARDADOS, clave)
    try:
        with open(os.path.join(carpeta, "ficha.json"), encoding="utf-8") as f:
            ficha = json.load(f)
    except (OSError, ValueError):
        return None
    dato = {campo: ficha[campo] for campo in CAMPOS_GUARDADOS
            if campo in ficha}
    for campo in ARCHIVOS_GUARDADOS:
        dato[campo] = None
        if ficha.get(campo):
            ruta = os.path.join(carpeta, ficha[campo])
            if not os.path.exists(ruta):
                return None
            dato[campo] = ruta
    if not dato["mejorada"]:
        return None
    if dato.get("clip"):
        dato["clip"]["medidas"] = tuple(dato["clip"]["medidas"])
    return dato


def guardar_resultado(clave, dato):
    """Copia los resultados de una pieza a su carpeta de guardados."""
    carpeta = os.path.join(CARPETA_GUARDADOS, clave)
    try:
        if not os.path.isdir(carpeta):
            os.makedirs(carpeta)
        for viejo in os.listdir(carpeta):
            os.remove(os.path.join(carpeta, viejo))
        ficha = {campo: dato[campo] for campo in CAMPOS_GUARDADOS
                 if campo in dato}
        for campo in ARCHIVOS_GUARDADOS:
            ruta = dato.get(campo)
            if ruta and os.path.exists(ruta):
                nombre = campo + os.path.splitext(ruta)[1]
                shutil.copyfile(ruta, os.path.join(carpeta, nombre))
                ficha[campo] = nombre
        with open(os.path.join(carpeta, "ficha.json"), "w",
                  encoding="utf-8") as f:
            json.dump(ficha, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


def resumen_de_objetos(conteo):
    """Construye la frase que enumera los objetos detectados."""
    if not conteo:
        return "El detector no encontró objetos reconocibles."
    orden = sorted(conteo.items(), key=lambda par: -par[1])
    partes = ["%d %s" % (cantidad, nombre) for nombre, cantidad in orden[:5]]
    return "El detector encontró " + ", ".join(partes) + "."


_CARAS_ESTIMADAS = {}
_GRIS_ESTIMADO = {}


def _huella(ruta):
    """Identifica un archivo por su ruta, fecha de modificación y tamaño."""
    datos = os.stat(ruta)
    return (ruta, datos.st_mtime_ns, datos.st_size)


def caras_estimadas(ruta, chica, escala):
    """Devuelve cuántas caras se reconstruirán en la fotografía."""
    clave = _huella(ruta) + (chica.size, escala)
    if clave not in _CARAS_ESTIMADAS:
        grande = chica.resize((chica.size[0] * escala,
                               chica.size[1] * escala), Image.NEAREST)
        _CARAS_ESTIMADAS[clave] = len(buscar_caras(grande))
    return _CARAS_ESTIMADAS[clave]


def gris_estimado(ruta):
    """Indica si la fotografía es monocroma, con el resultado en caché."""
    clave = _huella(ruta)
    if clave not in _GRIS_ESTIMADO:
        with Image.open(ruta) as imagen:
            _GRIS_ESTIMADO[clave] = esta_en_blanco_y_negro(
                imagen.convert("RGB"))
    return _GRIS_ESTIMADO[clave]


ICONOS = {
    "mejorar": '<path d="M12 3l1.8 4.7 4.7 1.8-4.7 1.8L12 16l-1.8-4.7L5.5 9.5l4.7-1.8z"/>'
               '<path d="M19 14.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z"/>',
    "detectar": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2'
                'M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/>'
                '<circle cx="12" cy="10.5" r="3"/><path d="M7.5 17a5 5 0 0 1 9 0"/>',
    "caras": '<circle cx="12" cy="12" r="9"/><path d="M8.5 14.5a4.5 4.5 0 0 0 7 0"/>'
             '<path d="M9 9.5h.01M15 9.5h.01"/>',
    "color": '<path d="M12 3a9 9 0 1 0 0 18c1.1 0 1.6-.8 1.6-1.6 0-.5-.2-.9-.5-1.2'
             '-.3-.3-.5-.7-.5-1.2 0-.9.7-1.6 1.6-1.6H16a5 5 0 0 0 5-5c0-4-4-7.4-9-7.4z"/>'
             '<circle cx="7.5" cy="11" r="1"/><circle cx="10" cy="7" r="1"/>'
             '<circle cx="15" cy="7.5" r="1"/>',
    "describir": '<path d="M21 15a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
                 '<path d="M8 8h8M8 12h5"/>',
    "contar": '<circle cx="9" cy="8" r="3.5"/><path d="M2.5 20a6.5 6.5 0 0 1 13 0"/>'
              '<path d="M16 4.6a3.5 3.5 0 0 1 0 6.8M18 14a6 6 0 0 1 3.5 6"/>',
    "traducir": '<path d="M4 5h8M8 3v2M6 5c.5 3 2.5 5.5 5 7M10 5c-.7 3.5-3 6.5-6 8"/>'
                '<path d="M13 21l4-10 4 10M14.5 17.5h5"/>',
    "narrar": '<path d="M11 5L6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7"/>'
              '<path d="M18.5 5.5a9 9 0 0 1 0 13"/>',
    "reloj": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "tamano": '<path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3'
              'M8 21H5a2 2 0 0 1-2-2v-3M16 21h3a2 2 0 0 0 2-2v-3"/>',
    "alerta": '<path d="M12 3.5l9 16H3z"/><path d="M12 10v4M12 17h.01"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "video": '<rect x="2.5" y="6" width="13" height="12" rx="2.5"/>'
             '<path d="M15.5 10.5l6-3.5v10l-6-3.5z"/>',
    "imagen": '<rect x="3" y="3" width="18" height="18" rx="3"/>'
              '<circle cx="9" cy="9" r="2"/><path d="M21 15l-5-5L5 21"/>',
    "comparar": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 4v16"/>',
    "subir": '<path d="M12 15V4M7 9l5-5 5 5"/><path d="M4 15v4a2 2 0 0 0 2 2h12'
             'a2 2 0 0 0 2-2v-4"/>',
}


def icono(nombre, tam=20):
    """Devuelve el ícono como SVG en línea con el color del texto circundante."""
    return ('<svg class="ico" width="%d" height="%d" viewBox="0 0 24 24" '
            'fill="none" stroke="currentColor" stroke-width="1.75" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '%s</svg>') % (tam, tam, ICONOS[nombre])


def chip(nombre_icono, texto, ayuda="", clase=""):
    """Construye una pastilla con ícono; el detalle se muestra en el tooltip."""
    return ('<span class="chip %s" title="%s">%s<span>%s</span></span>'
            % (clase, ayuda.replace('"', "'"), icono(nombre_icono, 16), texto))


def estimar(archivos, nombre_modelo, lado, tamano_original=False,
            arreglar_caras=True, narrar_en_voz=True, colorear=True,
            estilo_video="Ghibli Pro", en_espanol=True, usar_guardados=True,
            estilo_foto="Natural"):
    """Estima el tiempo de procesamiento y el tamaño de salida."""
    fotos, videos = separar(archivos)
    if not fotos and not videos:
        return ""

    datos = MODELOS_MEJORA[nombre_modelo]
    escala = datos["escala"]
    limite = None if tamano_original else int(lado)
    segundos = 0.0

    guardadas = 0
    if usar_guardados:
        de_foto = ajustes_de_foto(nombre_modelo, limite, arreglar_caras,
                                  colorear, en_espanol, narrar_en_voz,
                                  estilo_foto)
        de_video = ajustes_de_video(estilo_video, en_espanol, narrar_en_voz)
        nuevas_fotos = [r for r in fotos
                        if not leer_guardado(clave_guardada(r, de_foto))]
        nuevos_videos = [r for r in videos
                         if not leer_guardado(clave_guardada(r, de_video))]
        guardadas = len(fotos) + len(videos) - len(nuevas_fotos) - \
            len(nuevos_videos)
        fotos, videos = nuevas_fotos, nuevos_videos

    total_caras = 0
    mayor_salida = 0
    mas_chicas = 0
    detalle = []
    escala_final = escala * (2 if estilo_foto == "Ghibli (SDXL)" else 1)
    usar_codeformer = arreglar_caras and estilo_foto != "Ghibli (SDXL)"
    for ruta in fotos:
        with Image.open(ruta) as imagen:
            original = imagen.size
            chica = reducir(imagen.convert("RGB"), limite)
            entrada = chica.size
            if usar_codeformer:
                total_caras += caras_estimadas(ruta, chica, escala)
        salida = (entrada[0] * escala_final, entrada[1] * escala_final)
        mayor_salida = max(mayor_salida, max(salida))
        segundos += (datos["segundos_por_megapixel"] *
                     entrada[0] * entrada[1] / 1000000.0)
        if nombre_modelo != "Rápida":
            segundos += (MODELOS_MEJORA["Rápida"]["segundos_por_megapixel"] *
                         entrada[0] * entrada[1] / 1000000.0)
        if max(salida) < max(original):
            mas_chicas += 1
        detalle.append("%s: %d×%d → %d×%d" % (
            nombre_limpio(ruta), original[0], original[1],
            salida[0], salida[1]))

    if fotos and estilo_foto == "Ghibli (SDXL)":
        segundos += 18.0 * len(fotos)

    en_gris = 0
    if colorear:
        en_gris = sum(1 for ruta in fotos if gris_estimado(ruta))
        segundos += SEGUNDOS_POR_COLOR * en_gris

    estilo = ESTILOS_DE_VIDEO[estilo_video]
    cuadros = 0
    segundos_de_video = 0.0
    for ruta in videos:
        try:
            clip = datos_del_clip(ruta, estilo_video)
        except Exception:
            continue
        cuadros += clip["cuadros"]
        segundos_de_video += clip["cuadros"] / clip["fps_salida"]
        detalle.append("%s: clip de %.0f s a %.0f fps, %d×%d" % (
            nombre_limpio(ruta), clip["cuadros"] / clip["fps_salida"],
            clip["fps_salida"], clip["medidas"][0], clip["medidas"][1]))
    segundos += estilo["segundos_por_cuadro"] * cuadros

    piezas = len(fotos) + len(videos)
    segundos += SEGUNDOS_DE_TEXTO * piezas
    if narrar_en_voz:
        segundos += SEGUNDOS_POR_NARRACION * piezas
    if usar_codeformer:
        segundos += SEGUNDOS_POR_CARA * total_caras

    chips = [chip("reloj", "~%d s" % round(segundos),
                  "Tiempo estimado con %s, más la primera carga de los "
                  "modelos" % datos["explicacion"], "c-azul")]
    if guardadas:
        chips.append(chip("check", "%d ya guardada%s" % (
            guardadas, "" if guardadas == 1 else "s"),
            "Ya se procesaron antes con estos mismos ajustes y aparecen al "
            "instante. Para volver a procesarlas apaga «Usar los resultados "
            "guardados» en Ajustes.", "c-teal"))
    if fotos:
        chips.append(chip("tamano", "hasta %d px" % mayor_salida,
                          "\n".join(detalle), "c-teal"))
        if estilo_foto == "Ghibli (SDXL)":
            chips.append(chip("imagen", "%d foto%s, %s" % (
                len(fotos), "" if len(fotos) == 1 else "s", estilo_foto),
                "Transforma las fotografías al estilo Ghibli usando SDXL, "
                "LoRA y ControlNet Canny.", "c-rosa"))
    if videos:
        chips.append(chip("video", "%d video%s, %s" % (
            len(videos), "" if len(videos) == 1 else "s", estilo_video),
            "Clips de hasta %.0f s, %.0f s de video en total. %s" % (
                estilo.get("segundos_maximos", SEGUNDOS_VIDEO),
                segundos_de_video,
                "Wan 2.1 VACE en ComfyUI con detección automática de rostros."
                if estilo_video == "Ghibli Pro" else ""), "c-rosa"))
    if usar_codeformer:
        chips.append(chip("caras", "%d %s" % (
            total_caras, "cara" if total_caras == 1 else "caras"),
            "Caras de frente que CodeFormer va a reconstruir, unos %d s "
            "cada una" % SEGUNDOS_POR_CARA, "c-violeta"))
    if en_gris:
        chips.append(chip("color", "%d a color" % en_gris,
                          "Fotografías en blanco y negro o sepia que DDColor "
                          "va a colorear. Los colores son una estimación.",
                          "c-naranja"))
    if mas_chicas:
        chips.append(chip("alerta", "%d sale%s más chica%s" % (
            mas_chicas, "" if mas_chicas == 1 else "n",
            "" if mas_chicas == 1 else "s"),
            "La foto se reduce antes de mejorarla y queda más chica que el "
            "original. Activa «Procesar al tamaño original» en Ajustes.",
            "aviso-chip"))
    return '<div class="chips">%s</div>' % "".join(chips)


def armar_zip(resultados):
    """Empaqueta los resultados en un archivo ZIP."""
    if not resultados:
        return None
    destino = os.path.join(CARPETA_SALIDA, "fotografias_mejoradas.zip")
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as paquete:
        for dato in resultados:
            ruta = dato.get("descarga") or dato["mejorada"]
            paquete.write(ruta, os.path.basename(ruta))
    return destino


def ficha_vacia():
    """Devuelve la ficha inicial, antes de procesar."""
    return ('<div class="ficha ficha-vacia">'
            '<div class="descripcion">Sube tus fotos o videos y pulsa '
            '<b>Procesar</b> para empezar.</div></div>')


def puntos_de_avance(posicion, total):
    """Dibuja un indicador por pieza y resalta la que se muestra."""
    return "".join('<span class="punto%s"></span>'
                   % (" activo" if numero == posicion else "")
                   for numero in range(total))


def texto_de_la_ficha(dato, posicion, total):
    """Construye la ficha que acompaña a la pieza en el portarretrato."""
    pastillas = ['<span class="mini m-gris">%d×%d</span>'
                 % (dato["ancho_salida"], dato["alto_salida"])]
    if dato.get("coloreada"):
        pastillas.append('<span class="mini m-naranja">%scolor IA</span>'
                         % icono("color", 13))
    if dato.get("caras_arregladas"):
        pastillas.append('<span class="mini m-violeta">%s%d %s</span>' % (
            icono("caras", 13), dato["caras_arregladas"],
            "cara" if dato["caras_arregladas"] == 1 else "caras"))
    if dato["corregida"]:
        pastillas.append('<span class="mini m-verde">%sconteo corregido</span>'
                         % icono("contar", 13))
    if (dato.get("tipo") != "video" and dato.get("estilo_foto")
            and dato["estilo_foto"] != "Natural"):
        pastillas.append('<span class="mini m-rosa">%s%s</span>'
                         % (icono("imagen", 13), dato["estilo_foto"]))
    if dato.get("tipo") == "video":
        pastillas.append('<span class="mini m-gris">%d s</span>'
                         % round(dato.get("duracion_video") or 0))
        if dato.get("estilo"):
            pastillas.append('<span class="mini m-rosa">%s%s</span>'
                             % (icono("video", 13), dato["estilo"]))

    detalles = ""
    if dato["descripcion_ingles"] or dato["objetos"]:
        detalles = ('<details class="detalles"><summary>Detalles</summary>'
                    '<div>%s</div><div>%s</div></details>'
                    % (dato["descripcion_ingles"], dato["objetos"]))

    if dato["descripcion"]:
        partes = oraciones(dato["descripcion"])
        descripcion = '<div class="descripcion">%s</div>' % partes[0]
        if len(partes) > 1:
            descripcion += ('<div class="descripcion-resto">%s</div>'
                            % " ".join(partes[1:]))
    else:
        descripcion = ('<div class="descripcion pendiente">'
                       'La descripción llega en un momento.</div>')

    if dato.get("credito"):
        descripcion += '<div class="credito">Video: %s</div>' % dato["credito"]

    return ('<div class="ficha">%s'
            '<div class="ficha-pie">'
            '<div class="pastillas">%s</div>'
            '<div class="avance-fotos"><span class="contador">%d / %d</span>'
            '<span class="puntos">%s</span></div>'
            '</div>%s</div>') % (
                descripcion, "".join(pastillas), posicion + 1, total,
                puntos_de_avance(posicion, total), detalles)


def pasos_de_la_foto(nombre_modelo, arreglar_caras, colorear_esta,
                     narrar_en_voz, estilo_foto="Natural"):
    """Devuelve los pasos de una fotografía, todos pendientes."""
    pasos = []
    if nombre_modelo != "Rápida":
        pasos.append(["previa", "Vista previa", "pendiente"])
    pasos.append(["mejora", nombre_modelo, "pendiente"])
    if arreglar_caras and estilo_foto != "Ghibli (SDXL)":
        pasos.append(["caras", "Caras", "pendiente"])
    if colorear_esta:
        pasos.append(["color", "Color", "pendiente"])
    if estilo_foto == "Ghibli (SDXL)":
        pasos.append(["estilo_foto", "Ghibli SDXL", "pendiente"])
    pasos.append(["texto", "Descripción", "pendiente"])
    if narrar_en_voz:
        pasos.append(["voz", "Voz", "pendiente"])
    return pasos


def pasos_del_video(estilo_video, narrar_en_voz):
    """Devuelve los pasos de un video en orden de ejecución."""
    pasos = []
    if estilo_video != "Original":
        pasos.append(["estilo", estilo_video, "pendiente"])
    pasos.append(["texto", "Descripción", "pendiente"])
    if narrar_en_voz:
        pasos.append(["voz", "Voz", "pendiente"])
    return pasos


def mostrar_en_marco(dato):
    """Muestra la fotografía o el video en el marco y oculta el otro."""
    if dato.get("tipo") == "video":
        return (gr.update(visible=False),
                gr.update(value=dato["mejorada"], visible=True))
    return (gr.update(value=dato["mejorada"], visible=True),
            gr.update(value=None, visible=False))


def marcar(dato, clave, estado):
    """Actualiza el estado de un paso, si existe."""
    for paso in dato.get("pasos", []):
        if paso[0] == clave:
            paso[2] = estado


def sello_de(dato):
    """Construye el sello de pasos que se superpone a la pieza."""
    pasos = (dato or {}).get("pasos")
    if not pasos or all(estado == "hecho" for _, _, estado in pasos):
        return ""
    partes = []
    for _, nombre, estado in pasos:
        if estado == "hecho":
            marca = icono("check", 11)
        elif estado == "en_curso":
            marca = '<span class="latido"></span>'
        else:
            marca = '<span class="hueco"></span>'
        partes.append('<span class="paso %s">%s%s</span>'
                      % (estado, marca, nombre))
    return '<div class="sello-foto">%s</div>' % "".join(partes)


ETAPAS = [
    ("mejorar", "Mejorar"),
    ("caras", "Caras"),
    ("color", "Color"),
    ("video", "Video"),
    ("describir", "Describir"),
    ("contar", "Contar"),
    ("traducir", "Traducir"),
    ("narrar", "Narrar"),
]

NOMBRE_ESTADO = {
    "pendiente": "pendiente",
    "cargando": "cargando el modelo",
    "activa": "procesando",
    "hecha": "terminada",
    "omitida": "omitida",
}


def porcentaje_de_avance(estados):
    """Calcula el porcentaje de avance considerando solo las etapas activas."""
    valor = {"hecha": 1.0, "activa": 0.5, "cargando": 0.15, "pendiente": 0.0}
    corren = [e for e in estados.values() if e != "omitida"]
    if not corren:
        return 100
    return int(round(100 * sum(valor[e] for e in corren) / len(corren)))


def dibujar_avance(estados, aviso):
    """Dibuja la barra de avance por etapas."""
    partes = []
    for numero, (clave, nombre) in enumerate(ETAPAS):
        estado = estados[clave]
        dibujo = icono("check", 18) if estado == "hecha" else icono(clave, 18)
        if numero:
            anterior = estados[ETAPAS[numero - 1][0]]
            partes.append('<span class="tramo %s"></span>'
                          % ("lleno" if anterior in ("hecha", "omitida")
                             else ""))
        partes.append(
            '<div class="etapa %s" title="%s, %s">'
            '<span class="burbuja">%s</span><span class="nombre">%s</span>'
            '</div>' % (estado, nombre, NOMBRE_ESTADO[estado], dibujo, nombre))
    porcentaje = porcentaje_de_avance(estados)
    return ('<div class="avance-tarjeta%s"><div class="etapas">%s</div>'
            '<div class="barra"><div class="relleno" style="width: %d%%">'
            '</div></div>'
            '<div class="avance-nota"><b>%d %%</b> · %s</div></div>'
            % (" completo" if porcentaje == 100 else "", "".join(partes),
               porcentaje, porcentaje, aviso))


# Tarjetas de la pestaña Cómo funciona, una por modelo. Cada una lleva la
# clave del ícono, el nombre del modelo, la tarea que realiza y su descripción.
MODELOS_EXPLICADOS = [
    ("mejorar", "Real-ESRGAN", "Mejora de resolución",
     "Utiliza superresolución para aumentar el tamaño de las fotografías y "
     "mejorar su nitidez mediante la reconstrucción de detalles visuales."),
    ("detectar", "YuNet", "Detección facial",
     "Detecta y localiza rostros en las fotografías para permitir su "
     "restauración individual, y determina el tratamiento que recibe cada "
     "video según aparezcan o no personas en él."),
    ("caras", "CodeFormer", "Restauración facial",
     "Restaura los detalles faciales para mejorar la apariencia de rostros "
     "borrosos o deteriorados."),
    ("color", "DDColor", "Colorización de fotografías",
     "Aplica colorización automática a fotografías en blanco y negro o sepia "
     "mediante colores estimados por inteligencia artificial."),
    ("imagen", "SDXL con LoRA", "Estilo de animación en fotografías",
     "Transforma la fotografía al estilo de la animación japonesa mediante "
     "un modelo de difusión guiado por los bordes de la imagen original, lo "
     "cual conserva la composición de la escena."),
    ("describir", "Florence-2", "Descripción de imágenes",
     "Analiza el contenido visual de las fotografías y genera descripciones "
     "en lenguaje natural."),
    ("contar", "RT-DETR", "Detección de objetos",
     "Detecta objetos y personas para verificar y ajustar la cantidad de "
     "personas mencionada en las descripciones."),
    ("traducir", "Marian", "Traducción automática",
     "Traduce automáticamente al español las descripciones generadas "
     "originalmente en inglés."),
    ("narrar", "MMS-TTS", "Síntesis de voz",
     "Convierte las descripciones en español en narraciones mediante "
     "síntesis de voz artificial."),
    ("video", "AnimeGANv3", "Transformación de videos",
     "Transforma los fotogramas de los videos para aplicar estilos visuales "
     "inspirados en la animación japonesa, como Hayao y Shinkai."),
    ("video", "Wan 2.1 VACE", "Estilo de animación con coherencia temporal",
     "Aplica el estilo de animación considerando el video completo y no cada "
     "fotograma por separado, con lo que se evita el parpadeo propio del "
     "tratamiento cuadro por cuadro. Requiere una tarjeta gráfica."),
]


def explicacion_html():
    """Construye la cuadrícula de la pestaña Cómo funciona."""
    tarjetas = "".join(
        '<div class="modelo"><span class="modelo-ico t-%s">%s</span>'
        '<div><div class="modelo-nombre">%s</div>'
        '<div class="modelo-rol">%s</div>'
        '<div class="modelo-frase">%s</div></div></div>'
        % (clave, icono(clave, 22), nombre, rol, frase)
        for clave, nombre, rol, frase in MODELOS_EXPLICADOS)
    return ('<div class="explicacion">'
            '<div class="seccion-titulo">Modelos de inteligencia artificial '
            'utilizados</div>'
            '<div class="seccion-bajada">Cada modelo realiza una tarea '
            'específica dentro del procesamiento de fotografías y '
            'videos.</div>'
            '<div class="modelos">%s</div>'
            '<div class="nota-suave">La opción <b>Suave</b> utiliza Swin2SR '
            'como alternativa para mejorar la resolución de las fotografías '
            'y comparar resultados. AnimeGANv3 permite aplicar estilos de '
            'animación a los videos y está destinado a uso académico y no '
            'comercial.</div>'
            '<div class="nota-suave"><b>Resolución de imagen.</b> Indica las '
            'dimensiones en píxeles (ancho × alto). Una mayor resolución '
            'permite representar más detalles, aunque no garantiza por sí '
            'sola una mejor calidad.</div>'
            '<div class="advertencia">%s<span>Las caras reconstruidas son '
            'verosímiles, no la cara original recuperada.</span></div>'
            '</div>') % (tarjetas, icono("alerta", 18))


def procesar(archivos, nombre_modelo, lado, en_espanol,
             tamano_original=False, arreglar_caras=True,
             narrar_en_voz=True, colorear=True, estilo_video="Ghibli Pro",
             usar_guardados=True, estilo_foto="Natural"):
    """Procesa las fotografías y los videos y entrega resultados parciales."""
    fotos, videos = separar(archivos)
    if not fotos and not videos:
        raise gr.Error("Primero carga al menos una fotografía o un video.")

    archivos = fotos
    if not os.path.isdir(CARPETA_SALIDA):
        os.makedirs(CARPETA_SALIDA)

    resultados = []
    comparacion = []
    inicio_total = time.perf_counter()
    limite = None if tamano_original else int(lado)

    estados = {clave: "pendiente" for clave, _ in ETAPAS}
    if not arreglar_caras:
        estados["caras"] = "omitida"
    if not colorear:
        estados["color"] = "omitida"
    if not en_espanol:
        estados["traducir"] = "omitida"
    if not narrar_en_voz:
        estados["narrar"] = "omitida"
    if not videos or estilo_video == "Original":
        estados["video"] = "omitida"
    if not fotos:
        estados["mejorar"] = estados["caras"] = estados["color"] = "omitida"

    ya_rota = [False]

    def entregar(aviso, listo=False, mostrar=0):
        avance = dibujar_avance(estados, aviso)
        if not resultados:
            return (comparacion, [], 0, None, ficha_vacia(),
                    gr.update(active=False), avance, None, "",
                    gr.update(value=None, visible=False))
        if ya_rota[0]:
            return (comparacion, resultados, gr.skip(), gr.skip(),
                    gr.skip(), gr.skip(), avance, gr.skip(), gr.skip(),
                    gr.skip())
        rota = len(resultados) > 1
        ya_rota[0] = rota
        if rota:
            mostrar = 0
        dato = resultados[mostrar]
        imagen_marco, video_marco = mostrar_en_marco(dato)
        return (comparacion, resultados, mostrar, imagen_marco,
                texto_de_la_ficha(dato, mostrar, len(resultados)),
                gr.update(active=rota, value=espera_de(dato)),
                avance,
                gr.update(value=dato.get("narracion"), autoplay=True),
                sello_de(dato), video_marco)

    carpeta_avance = os.path.join(CARPETA_SALIDA, "avance")
    if not os.path.isdir(carpeta_avance):
        os.makedirs(carpeta_avance)
    for viejo in os.listdir(carpeta_avance):
        try:
            os.remove(os.path.join(carpeta_avance, viejo))
        except OSError:
            pass

    originales = [Image.open(r).convert("RGB") for r in archivos]
    entradas = [reducir(o, limite) for o in originales]

    a_colorear = [colorear and esta_en_blanco_y_negro(o) for o in originales]

    de_foto = ajustes_de_foto(nombre_modelo, limite, arreglar_caras,
                              colorear, en_espanol, narrar_en_voz,
                              estilo_foto)
    de_video = ajustes_de_video(estilo_video, en_espanol, narrar_en_voz)
    claves = []
    guardadas = set()

    def tomar_guardado(ruta, clave):
        dato = leer_guardado(clave) if usar_guardados else None
        if dato is None:
            return None
        nombre = nombre_limpio(ruta)
        for campo in ("descripcion", "descripcion_ingles"):
            if dato.get(campo):
                dato[campo] = " ".join(
                    oraciones(dato[campo])[:ORACIONES_NARRADAS])
        dato.update({"nombre": nombre, "original": ruta, "pasos": [],
                     "segundos": 0.0, "guardada": True,
                     "credito": CREDITOS_VIDEO.get(nombre)})
        return dato

    for numero, ruta in enumerate(archivos):
        claves.append(clave_guardada(ruta, de_foto))
        dato = tomar_guardado(ruta, claves[-1])
        if dato is not None:
            guardadas.add(numero)
            resultados.append(dato)
            comparacion.append((ruta, "Imagen original · %d × %d px"
                                % originales[numero].size))
            comparacion.append((dato["mejorada"],
                                "Imagen mejorada · %d × %d px"
                                % (dato["ancho_salida"],
                                   dato["alto_salida"])))
            continue
        resultados.append({
            "nombre": nombre_limpio(ruta),
            "descripcion": "",
            "pasos": pasos_de_la_foto(nombre_modelo, arreglar_caras,
                                      a_colorear[numero], narrar_en_voz,
                                      estilo_foto),
            "descripcion_ingles": "",
            "objetos": "",
            "corregida": False,
            "caras_arregladas": 0,
            "coloreada": False,
            "estilo_foto": "Natural",
            "narracion": None,
            "duracion_narracion": 0.0,
            "original": ruta,
            "mejorada": ruta,
            "ancho_entrada": entradas[numero].size[0],
            "alto_entrada": entradas[numero].size[1],
            "ancho_salida": originales[numero].size[0],
            "alto_salida": originales[numero].size[1],
            "segundos": 0.0,
        })
        # La comparación usa la imagen original cargada por el usuario, no la
        # versión reducida.
        comparacion.append((ruta, "Imagen original · %d × %d px"
                            % originales[numero].size))
        comparacion.append((ruta, "Imagen mejorada · en proceso"))

    videos_guardados = usar_guardados and all(
        leer_guardado(clave_guardada(ruta, de_video)) for ruta in videos)
    if not videos_guardados:
        yield entregar("Abriendo las fotografías.")

    para_texto = list(entradas)
    datos_estilo = ESTILOS_DE_VIDEO[estilo_video]
    for cuenta, ruta in enumerate(videos, 1):
        claves.append(clave_guardada(ruta, de_video))
        dato = tomar_guardado(ruta, claves[-1])
        if dato is not None:
            guardadas.add(len(resultados))
            resultados.append(dato)
            comparacion.append((dato["antes"] or dato["mejorada"],
                                "Video original · clip de %.0f s"
                                % (dato.get("duracion_video") or 0)))
            comparacion.append((dato["mejorada"], "Video procesado · %s"
                                % (dato.get("estilo") or "sin estilo")))
            para_texto.append(None)
            continue
        yield entregar("Recortando el video %d de %d." % (cuenta, len(videos)))
        clip = datos_del_clip(ruta, estilo_video)
        nombre = nombre_limpio(ruta)
        ruta_clip = os.path.join(CARPETA_SALIDA, nombre + "_clip.mp4")
        escritor = escritor_de_video(ruta_clip, clip["medidas"],
                                     clip["fps_salida"])
        central = None
        leidos = 0
        try:
            for numero, cuadro in enumerate(leer_video(ruta, clip)):
                escritor.send(np.ascontiguousarray(cuadro))
                if central is None or numero == clip["cuadros"] // 2:
                    central = cuadro
                leidos += 1
        finally:
            escritor.close()
        if not leidos:
            raise gr.Error("No se pudo leer ningún cuadro del video %s."
                           % os.path.basename(ruta))
        clip["cuadros"] = leidos
        duracion = leidos / clip["fps_salida"]
        resultados.append({
            "tipo": "video",
            "nombre": nombre,
            "descripcion": "",
            "pasos": pasos_del_video(estilo_video, narrar_en_voz),
            "descripcion_ingles": "",
            "objetos": "",
            "corregida": False,
            "caras_arregladas": 0,
            "coloreada": False,
            "narracion": None,
            "duracion_narracion": 0.0,
            "original": ruta,
            "mejorada": ruta_clip,
            "antes": ruta_clip,
            "clip": clip,
            "duracion_video": duracion,
            "estilo": None,
            "credito": CREDITOS_VIDEO.get(nombre),
            "ancho_entrada": clip["medidas"][0],
            "alto_entrada": clip["medidas"][1],
            "ancho_salida": clip["medidas"][0],
            "alto_salida": clip["medidas"][1],
            "segundos": 0.0,
        })
        comparacion.append((ruta_clip, "Video original · clip de %.0f s"
                            % duracion))
        comparacion.append((ruta_clip, "Video procesado · en proceso"))
        para_texto.append(Image.fromarray(central))
    if videos_guardados:
        yield entregar("Abriendo las fotografías.")
    elif videos:
        yield entregar("Videos listos para rotar.")

    nuevas = [n for n in range(len(resultados)) if n not in guardadas]
    fotos_nuevas = [n for n in nuevas if n < len(archivos)]
    if not fotos_nuevas:
        for etapa in ("mejorar", "caras", "color"):
            if estados[etapa] != "omitida":
                estados[etapa] = "hecha"

    if colorear and fotos_nuevas and not any(a_colorear[n]
                                             for n in fotos_nuevas):
        estados["color"] = "omitida"
    ultima_color = max((n for n in fotos_nuevas if a_colorear[n]),
                       default=-1)
    ultima_foto = fotos_nuevas[-1] if fotos_nuevas else -1
    nombre_mejora = MODELOS_MEJORA[nombre_modelo]["explicacion"].split(",")[0]
    total_fotos = len(entradas)

    def mostrar_paso(numero, imagen, paso):
        ruta_paso = os.path.join(carpeta_avance, "%s_%s.png"
                                 % (resultados[numero]["nombre"], paso))
        imagen.save(ruta_paso)
        resultados[numero]["mejorada"] = ruta_paso
        resultados[numero]["ancho_salida"] = imagen.size[0]
        resultados[numero]["alto_salida"] = imagen.size[1]
        comparacion[numero * 2 + 1] = (
            ruta_paso, "%s · %d × %d px" % (
                "Vista previa" if paso == "0_previa" else "Imagen mejorada",
                imagen.size[0], imagen.size[1]))

    usar_codeformer = arreglar_caras and estilo_foto != "Ghibli (SDXL)"
    if not usar_codeformer:
        estados["caras"] = "omitida"

    if fotos_nuevas and nombre_modelo != "Rápida":
        estados["mejorar"] = "cargando"
        yield entregar("Preparando una vista previa rápida.")
        cargar_mejora("Rápida")
        estados["mejorar"] = "activa"
        for numero, entrada in enumerate(entradas):
            if numero in guardadas:
                continue
            marcar(resultados[numero], "previa", "en_curso")
            yield entregar("Vista previa de la %d de %d."
                           % (numero + 1, total_fotos))
            mostrar_paso(numero, mejorar_imagen(entrada, "Rápida"),
                         "0_previa")
            marcar(resultados[numero], "previa", "hecho")
        liberar("mejora Rápida")

    for numero, entrada in enumerate(entradas):
        if numero in guardadas:
            continue
        de = "%d de %d" % (numero + 1, total_fotos)
        dato = resultados[numero]

        modelo_efectivo = "Rápida" if estilo_foto == "Ghibli (SDXL)" else nombre_modelo
        marcar(dato, "mejora", "en_curso")
        estados["mejorar"] = "cargando"
        yield entregar("Cargando %s para la %s." % (nombre_mejora, de),
                       mostrar=numero)
        cargar_mejora(modelo_efectivo)
        estados["mejorar"] = "activa"
        yield entregar("Mejorando la fotografía %s." % de, mostrar=numero)
        imagen = mejorar_imagen(entrada, modelo_efectivo)
        liberar("mejora " + modelo_efectivo)
        if numero == ultima_foto:
            estados["mejorar"] = "hecha"
        mostrar_paso(numero, imagen, "1_mejorada")
        marcar(dato, "mejora", "hecho")

        if usar_codeformer:
            marcar(dato, "caras", "en_curso")
            estados["caras"] = "cargando"
            yield entregar("Cargando CodeFormer para la %s." % de,
                           mostrar=numero)
            cargar_caras()
            estados["caras"] = "activa"
            yield entregar("Reconstruyendo las caras de la %s." % de,
                           mostrar=numero)
            imagen, dato["caras_arregladas"] = restaurar_caras(imagen)
            liberar("caras")
            if numero == ultima_foto:
                estados["caras"] = "hecha"
            mostrar_paso(numero, imagen, "2_caras")
            marcar(dato, "caras", "hecho")

        if a_colorear[numero]:
            marcar(dato, "color", "en_curso")
            estados["color"] = "cargando"
            yield entregar("Cargando DDColor para la %s." % de, mostrar=numero)
            cargar_colorizador()
            estados["color"] = "activa"
            yield entregar("Coloreando la fotografía %s." % de, mostrar=numero)
            antes = color_propio(imagen)
            coloreada = colorizar_imagen(imagen)
            dato["coloreada"] = color_propio(coloreada) > max(antes + 1.0,
                                                              LIMITE_GRIS)
            if dato["coloreada"]:
                imagen = coloreada
            liberar("color")
            marcar(dato, "color", "hecho")
            if numero == ultima_color:
                estados["color"] = "hecha"

        if estilo_foto == "Ghibli (SDXL)":
            marcar(dato, "estilo_foto", "en_curso")
            yield entregar("Aplicando estilo Ghibli (SDXL) a la %s." % de,
                           mostrar=numero)
            imagen = estilizar_foto_sdxl(imagen)
            dato["estilo_foto"] = estilo_foto
            marcar(dato, "estilo_foto", "hecho")

        ruta_mejorada = os.path.join(CARPETA_SALIDA,
                                     dato["nombre"] + "_mejorada.png")
        imagen.save(ruta_mejorada)
        dato["mejorada"] = ruta_mejorada
        dato["ancho_salida"], dato["alto_salida"] = imagen.size
        comparacion[numero * 2 + 1] = (ruta_mejorada,
                                       "Imagen mejorada · %d × %d px"
                                       % imagen.size)
        imagen = None
        gc.collect()
        yield entregar("La fotografía %s ya está lista." % de, mostrar=numero)

    if fotos_nuevas and estilo_foto == "Ghibli (SDXL)":
        liberar("sdxl_foto", "mejora Rápida")

    piezas_video = [n for n, dato in enumerate(resultados)
                    if dato.get("tipo") == "video" and n not in guardadas]
    if not piezas_video and estados["video"] != "omitida":
        estados["video"] = "hecha"

    if piezas_video and estilo_video != "Original":
        estados["video"] = "cargando"
        yield entregar("Preparando el estilo %s para los videos." % estilo_video)
        if datos_estilo["tipo"] == "anime":
            cargar_estilo(estilo_video)
        elif datos_estilo["tipo"] == "esrgan":
            cargar_mejora("Rápida")
        elif datos_estilo["tipo"] == "comfy":
            liberar("sdxl_foto", "mejora Rápida")

        estados["video"] = "activa"
        escala_video = 2 if datos_estilo["tipo"] == "esrgan" else 1
        for cuenta, numero in enumerate(piezas_video, 1):
            dato = resultados[numero]
            clip = dato["clip"]
            de = "%d de %d" % (cuenta, len(piezas_video))
            marcar(dato, "estilo", "en_curso")
            yield entregar("Estilo %s en el video %s." % (estilo_video, de),
                           mostrar=numero)
            medidas = (clip["medidas"][0] * escala_video,
                       clip["medidas"][1] * escala_video)
            ruta_final = os.path.join(CARPETA_SALIDA, "%s_%s.mp4" % (
                dato["nombre"], estilo_video.lower().replace(" ", "_")))

            if datos_estilo["tipo"] == "comfy":
                fuente_video = dato.get("antes") or dato["original"]
                for estado_comfy in estilizar_video_comfyui(
                    fuente_video, clip, ruta_final
                ):
                    yield entregar(
                        "Video %s: %s" % (de, estado_comfy), mostrar=numero
                    )

                cap_out = cv2.VideoCapture(ruta_final)
                if cap_out.isOpened():
                    w_out = int(cap_out.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h_out = int(cap_out.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps_out = cap_out.get(cv2.CAP_PROP_FPS) or clip["fps_salida"]
                    n_out = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    cap_out.release()
                    if w_out > 0 and h_out > 0:
                        medidas = (w_out, h_out)
                    if n_out > 0 and fps_out > 0:
                        dato["duracion_video"] = n_out / float(fps_out)
            else:
                escritor = escritor_de_video(ruta_final, medidas,
                                             clip["fps_salida"])
                try:
                    for cuadro_numero, cuadro in enumerate(
                            leer_video(dato["original"], clip), 1):
                        escritor.send(np.ascontiguousarray(
                            aplicar_estilo(cuadro, estilo_video)))
                        if cuadro_numero % 10 == 0:
                            yield entregar(
                                "Estilo %s en el video %s, cuadro %d de %d."
                                % (estilo_video, de, cuadro_numero,
                                   clip["cuadros"]), mostrar=numero)
                finally:
                    escritor.close()

            dato["mejorada"] = ruta_final
            dato["estilo"] = estilo_video
            dato["ancho_salida"], dato["alto_salida"] = medidas
            comparacion[numero * 2 + 1] = (
                ruta_final, "Video procesado · estilo %s" % estilo_video)
            marcar(dato, "estilo", "hecho")
            yield entregar("El video %s ya tiene el estilo %s."
                           % (de, estilo_video), mostrar=numero)

        if datos_estilo["tipo"] == "comfy":
            liberar_vram_comfyui()
        else:
            liberar("estilo " + estilo_video, "mejora Rápida")
        estados["video"] = "hecha"

    yield entregar("Imágenes listas. Ahora las descripciones.", listo=True)

    if not nuevas:
        for etapa in ("describir", "contar", "traducir", "narrar"):
            if estados[etapa] != "omitida":
                estados[etapa] = "hecha"

    ingleses = {}
    if nuevas:
        estados["describir"] = "cargando"
        yield entregar("Cargando Florence-2.", listo=True)
        cargar_descripcion()
        estados["describir"] = "activa"
        for cuenta, numero in enumerate(nuevas, 1):
            marcar(resultados[numero], "texto", "en_curso")
            yield entregar("Describiendo la %d de %d."
                           % (cuenta, len(nuevas)), listo=True)
            ingleses[numero] = describir_imagen(para_texto[numero])
        liberar("descripcion")
        estados["describir"] = "hecha"

    conteos = {}
    if nuevas:
        estados["contar"] = "cargando"
        yield entregar("Cargando RT-DETR.", listo=True)
        cargar_detector()
        estados["contar"] = "activa"
        for cuenta, numero in enumerate(nuevas, 1):
            yield entregar("Contando objetos en la %d de %d."
                           % (cuenta, len(nuevas)), listo=True)
            conteos[numero] = detectar(para_texto[numero])
        liberar("deteccion")
        estados["contar"] = "hecha"

    for numero in nuevas:
        ingleses[numero], corregida = corregir_conteo(
            ingleses[numero], conteos[numero].get("person", 0))
        if resultados[numero]["coloreada"]:
            ingleses[numero] = quitar_blanco_y_negro(ingleses[numero])
        resultados[numero]["descripcion_ingles"] = ingleses[numero]
        resultados[numero]["objetos"] = resumen_de_objetos(conteos[numero])
        resultados[numero]["corregida"] = corregida
        resultados[numero]["descripcion"] = ingleses[numero]
        if not en_espanol:
            marcar(resultados[numero], "texto", "hecho")

    if en_espanol and nuevas:
        estados["traducir"] = "cargando"
        yield entregar("Cargando el traductor.", listo=True)
        cargar_traductor()
        estados["traducir"] = "activa"
        for cuenta, numero in enumerate(nuevas, 1):
            yield entregar("Traduciendo la %d de %d."
                           % (cuenta, len(nuevas)), listo=True)
            espanol = traducir(ingleses[numero])
            if resultados[numero].get("tipo") == "video":
                espanol = re.sub(r"^En la foto ", "En el video ", espanol)
                espanol = re.sub(r"^Es una (?:vieja |antigua )foto(?:grafía)? ",
                                 "Es un video antiguo ", espanol)
                espanol = re.sub(r"^Es una foto(?:grafía)? ", "Es un video ",
                                 espanol)
            resultados[numero]["descripcion"] = espanol
            marcar(resultados[numero], "texto", "hecho")
        liberar("traduccion")
        estados["traducir"] = "hecha"

    if narrar_en_voz and nuevas:
        estados["narrar"] = "cargando"
        yield entregar("Cargando la voz.", listo=True)
        cargar_voz()
        estados["narrar"] = "activa"
        for cuenta, numero in enumerate(nuevas, 1):
            dato = resultados[numero]
            marcar(dato, "voz", "en_curso")
            yield entregar("Narrando la %d de %d."
                           % (cuenta, len(nuevas)), listo=True)
            ruta_audio = os.path.join(CARPETA_SALIDA,
                                      dato["nombre"] + "_narracion.wav")
            try:
                narrado = " ".join(
                    oraciones(dato["descripcion"])[:ORACIONES_NARRADAS])
                dato["narracion"], dato["duracion_narracion"] = narrar(
                    narrado, ruta_audio)
            except Exception:
                dato["narracion"] = None
                dato["duracion_narracion"] = 0.0
            marcar(dato, "voz", "hecho")
        liberar("voz")
        estados["narrar"] = "hecha"

    for numero in nuevas:
        dato = resultados[numero]
        if dato.get("tipo") == "video" and dato.get("narracion"):
            destino = os.path.splitext(dato["mejorada"])[0] + "_narrado.mp4"
            if os.path.dirname(destino) != CARPETA_SALIDA:
                destino = os.path.join(CARPETA_SALIDA,
                                       os.path.basename(destino))
            try:
                agregar_narracion(dato["mejorada"], dato["narracion"], destino)
                dato["descarga"] = destino
            except Exception:
                pass

    for numero in nuevas:
        guardar_resultado(claves[numero], resultados[numero])

    total = time.perf_counter() - inicio_total
    for dato in resultados:
        dato["segundos"] = total / len(resultados)

    for numero, dato in enumerate(resultados):
        if dato.get("tipo") == "video":
            comparacion[numero * 2 + 1] = (
                dato["mejorada"], "Video procesado · %s"
                % (dato.get("estilo") or "sin estilo"))
        else:
            comparacion[numero * 2 + 1] = (
                dato["mejorada"], "Imagen mejorada · %d × %d px" % (
                    dato["ancho_salida"], dato["alto_salida"]))

    partes = []
    if fotos:
        partes.append("%d fotografía%s" % (len(fotos),
                                           "" if len(fotos) == 1 else "s"))
    if videos:
        partes.append("%d video%s" % (len(videos),
                                      "" if len(videos) == 1 else "s"))
    if not nuevas:
        aviso_final = "Listo. %s, ya estaban guardadas." % " y ".join(partes)
    else:
        aviso_final = "Listo. %s en %.0f segundos." % (" y ".join(partes),
                                                      total)
        if guardadas:
            aviso_final += " %d ya estaban guardadas." % len(guardadas)
    yield entregar(aviso_final, listo=True)


def al_abrir():
    """Devuelve los archivos de multimedia/ al abrir la página."""
    return archivos_de_la_carpeta() or None


def procesar_al_abrir(archivos, *ajustes):
    """Procesa el contenido de multimedia/ al abrir la página, si existe."""
    if not archivos:
        yield tuple(gr.skip() for _ in range(10))
        return
    yield from procesar(archivos, *ajustes)


def avanzar(indice, resultados):
    """Muestra la siguiente pieza del portarretrato."""
    if not resultados:
        return (gr.update(), gr.update(), 0, gr.update(), gr.update(),
                gr.update(), gr.update())
    siguiente = (indice + 1) % len(resultados)
    dato = resultados[siguiente]
    imagen_marco, video_marco = mostrar_en_marco(dato)
    return (imagen_marco,
            texto_de_la_ficha(dato, siguiente, len(resultados)),
            siguiente,
            gr.update(value=dato.get("narracion"), autoplay=True),
            gr.update(value=espera_de(dato)),
            sello_de(dato), video_marco)


def descargar(resultados):
    """Prepara el archivo ZIP con los resultados."""
    if not resultados:
        raise gr.Error("Todavía no hay fotografías procesadas.")
    return gr.update(value=armar_zip(resultados), visible=True)


# ---------------------------------------------------------------------------
# Diseño de la interfaz
#
# Modo claro por omisión y modo oscuro opcional, con un botón en la barra
# superior. La preferencia se recuerda en el navegador.
#
# Tipografía Inter e Inter Display para los títulos e IBM Plex Mono para las
# etiquetas técnicas, servidas desde la carpeta fuentes/ para funcionar sin
# conexión. Si la carpeta no está, se usan las fuentes del sistema.
#
# Los colores se definen como variables CSS una sola vez para cada modo; el
# modo oscuro solo cambia sus valores.
# ---------------------------------------------------------------------------

CARPETA_FUENTES = os.path.join(CARPETA, "fuentes")

# Archivos de fuente: familia, peso y nombre del archivo.
FUENTES = [
    ("Inter Local", 400, "Inter-Regular.otf"),
    ("Inter Local", 500, "Inter-Medium.otf"),
    ("Inter Local", 600, "Inter-SemiBold.otf"),
    ("Inter Local", 700, "Inter-Bold.otf"),
    ("Inter Local", 800, "Inter-ExtraBold.otf"),
    ("Inter Local", 900, "Inter-Black.otf"),
    ("Inter Display Local", 800, "InterDisplay-ExtraBold.otf"),
    ("Inter Display Local", 900, "InterDisplay-Black.otf"),
    ("Plex Mono Local", 400, "IBMPlexMono-Regular.ttf"),
    ("Plex Mono Local", 500, "IBMPlexMono-Medium.ttf"),
    ("Plex Mono Local", 600, "IBMPlexMono-SemiBold.ttf"),
]


def reglas_de_fuentes():
    """Construye las reglas @font-face de las fuentes disponibles en fuentes/.

    Gradio sirve los archivos de la carpeta registrada como estática. Las rutas
    se codifican porque pueden tener espacios y acentos.
    """
    if not os.path.isdir(CARPETA_FUENTES):
        return ""
    import urllib.parse
    gr.set_static_paths(paths=[CARPETA_FUENTES])
    reglas = []
    for familia, peso, archivo in FUENTES:
        ruta = os.path.join(CARPETA_FUENTES, archivo)
        if not os.path.exists(ruta):
            continue
        url = "/gradio_api/file=" + urllib.parse.quote(
            ruta.replace("\\", "/"), safe="/:")
        formato = "opentype" if archivo.endswith(".otf") else "truetype"
        reglas.append(
            '@font-face { font-family: "%s"; font-weight: %d; '
            'font-style: normal; font-display: swap; '
            'src: url("%s") format("%s"); }' % (familia, peso, url, formato))
    return "\n".join(reglas)


LETRA = ('"Inter Local", "Inter", "Segoe UI", system-ui, sans-serif')
LETRA_TITULOS = ('"Inter Display Local", "Inter Local", "Inter", '
                 '"Segoe UI", system-ui, sans-serif')
LETRA_MONO = ('"Plex Mono Local", "IBM Plex Mono", Consolas, '
              '"DejaVu Sans Mono", monospace')

# Tema de Gradio para sus propios componentes (cargador, casillas, control
# deslizante, desplegables, audio y galería), en los dos modos.
TEMA = gr.themes.Soft(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.Font("Inter Local"), gr.themes.Font("Inter"),
          gr.themes.Font("Segoe UI"), gr.themes.Font("system-ui"),
          gr.themes.Font("sans-serif")],
    font_mono=[gr.themes.Font("Plex Mono Local"), gr.themes.Font("Consolas"),
               gr.themes.Font("monospace")],
).set(
    body_background_fill="#f4f6fb",
    body_background_fill_dark="#05080f",
    body_text_color="#0f172a",
    body_text_color_dark="#e9effb",
    body_text_color_subdued="#5b6578",
    body_text_color_subdued_dark="#a3abba",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#12151c",
    background_fill_secondary="#f5f7fb",
    background_fill_secondary_dark="#181c25",
    block_background_fill="#ffffff",
    block_background_fill_dark="#12151c",
    block_border_color="#e3e8f0",
    block_border_color_dark="#262c38",
    border_color_primary="#e3e8f0",
    border_color_primary_dark="#262c38",
    block_label_text_color="#5b6578",
    block_label_text_color_dark="#a3abba",
    block_title_text_color="#0f172a",
    block_title_text_color_dark="#e9effb",
    input_background_fill="#ffffff",
    input_background_fill_dark="#181c25",
    input_border_color="#e3e8f0",
    input_border_color_dark="#333b4b",
    block_radius="18px",
    button_large_radius="999px",
    button_small_radius="999px",
    button_primary_background_fill="#0716ed",
    button_primary_background_fill_dark="#0716ed",
    button_primary_background_fill_hover="#0510c2",
    button_primary_background_fill_hover_dark="#2a37ff",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_dark="#181c25",
    button_secondary_text_color="#0f172a",
    button_secondary_text_color_dark="#e9effb",
    checkbox_border_color="#c5cfdd",
    checkbox_border_color_dark="#424b5e",
    checkbox_background_color="#ffffff",
    checkbox_background_color_dark="#181c25",
    checkbox_background_color_selected="#0716ed",
    checkbox_background_color_selected_dark="#0716ed",
    checkbox_border_color_selected="#0716ed",
    checkbox_border_color_selected_dark="#0716ed",
    slider_color="#0716ed",
    slider_color_dark="#3a46ff",
)

ESTILOS = reglas_de_fuentes() + """
/* ======================================================================
   Variables de color: modo claro
   ====================================================================== */
:root {
    --letra: %(letra)s;
    --letra-titulos: %(titulos)s;
    --letra-mono: %(mono)s;

    --azul: #0716ed;
    --azul-2: #3a46ff;
    --azul-fuerte: #0510c2;
    --azul-texto: #0716ed;
    --azul-claro: #6b78ff;
    --azul-tenue: #eef0ff;
    --azul-borde: #c9cdfd;
    --tinta: #0f172a;
    --tinta-2: #5b6578;
    --tinta-3: #95a0b4;
    --borde: #e3e8f0;
    --borde-fuerte: #d2d9e4;
    --fondo: #f4f6fb;
    --tarjeta: #ffffff;
    --superficie: #f5f7fb;
    --superficie-2: #eef2f8;
    --resplandor-1: rgba(7, 22, 237, 0.13);
    --resplandor-2: rgba(14, 165, 233, 0.10);
    --resplandor-3: rgba(139, 92, 246, 0.08);
    --puntos: rgba(7, 22, 237, 0.16);

    --verde: #16a34a;     --verde-claro: #dcfce7;    --verde-texto: #15803d;
    --ambar: #d97706;     --ambar-claro: #fef3c7;
    --violeta: #7c3aed;   --violeta-claro: #ede9fe;  --violeta-texto: #6d28d9;
    --naranja: #ea580c;   --naranja-claro: #ffedd5;  --naranja-texto: #c2410c;
    --teal: #0d9488;      --teal-claro: #ccfbf1;     --teal-texto: #0f766e;
    --rosa: #db2777;      --rosa-claro: #fce7f3;     --rosa-texto: #be185d;
    --indigo: #4f46e5;    --indigo-claro: #e0e7ff;
    --cian: #0891b2;      --cian-claro: #cffafe;
    --rojo: #e11d48;      --rojo-claro: #ffe4e6;     --rojo-texto: #be123c;
    --amarillo: #ca8a04;  --amarillo-claro: #fef9c3; --amarillo-texto: #a16207;
    --aviso-fondo: #fff7e6; --aviso-borde: #f6d79b; --aviso-texto: #7a5000;

    --bisel: #17171b;
    --paspartu: #f8f6f1;
    --vacio-texto: #a89a83;
    --sombra: 0 1px 2px rgba(16, 24, 40, 0.06),
              0 12px 32px -16px rgba(16, 24, 40, 0.18);
    --sombra-alta: 0 2px 4px rgba(16, 24, 40, 0.06),
                   0 22px 44px -20px rgba(16, 24, 40, 0.28);
}

/* ======================================================================
   Variables de color: modo oscuro. Gradio pone la clase dark en el body
   ====================================================================== */
body.dark, .dark {
    /* fondo casi negro; tarjetas en gris grafito y el azul solo como acento */
    --azul: #0716ed;
    --azul-2: #3a46ff;
    --azul-fuerte: #2a37ff;
    /* el texto azul necesita algo más de luz para leerse sobre fondo oscuro */
    --azul-texto: #7480ff;
    --azul-claro: #7480ff;
    --azul-tenue: rgba(7, 22, 237, 0.24);
    --azul-borde: rgba(84, 98, 255, 0.55);
    --tinta: #e9effb;
    --tinta-2: #a3abba;
    --tinta-3: #6f7889;
    --borde: #262c38;
    --borde-fuerte: #333b4b;
    --fondo: #05080f;
    --tarjeta: #12151c;
    --superficie: #181c25;
    --superficie-2: #1e232e;
    --resplandor-1: rgba(76, 125, 255, 0.30);
    --resplandor-2: rgba(56, 189, 248, 0.14);
    --resplandor-3: rgba(139, 92, 246, 0.16);
    --puntos: rgba(157, 184, 255, 0.16);

    --verde: #22c55e;     --verde-claro: rgba(34, 197, 94, 0.15);   --verde-texto: #4ade80;
    --ambar: #f59e0b;     --ambar-claro: rgba(245, 158, 11, 0.15);
    --violeta: #a78bfa;   --violeta-claro: rgba(167, 139, 250, 0.16); --violeta-texto: #c4b5fd;
    --naranja: #fb923c;   --naranja-claro: rgba(251, 146, 60, 0.15); --naranja-texto: #fdba74;
    --teal: #2dd4bf;      --teal-claro: rgba(45, 212, 191, 0.14);    --teal-texto: #5eead4;
    --rosa: #f472b6;      --rosa-claro: rgba(244, 114, 182, 0.15);   --rosa-texto: #f9a8d4;
    --indigo: #818cf8;    --indigo-claro: rgba(129, 140, 248, 0.16);
    --cian: #22d3ee;      --cian-claro: rgba(34, 211, 238, 0.14);
    --rojo: #fb7185;      --rojo-claro: rgba(251, 113, 133, 0.15);  --rojo-texto: #fda4af;
    --amarillo: #facc15;  --amarillo-claro: rgba(250, 204, 21, 0.14); --amarillo-texto: #fde047;
    --aviso-fondo: rgba(245, 158, 11, 0.11); --aviso-borde: rgba(245, 158, 11, 0.36);
    --aviso-texto: #fcd34d;

    --bisel: #0a0d14;
    --paspartu: #1a1d24;
    --vacio-texto: #6f7889;
    --sombra: 0 1px 0 rgba(255, 255, 255, 0.04) inset,
              0 14px 36px -18px rgba(3, 8, 24, 0.75);
    --sombra-alta: 0 1px 0 rgba(255, 255, 255, 0.05) inset,
                   0 26px 50px -22px rgba(3, 8, 24, 0.85);
}

/* ======================================================================
   Base
   ====================================================================== */
body, .gradio-container {
    font-family: var(--letra) !important;
    color: var(--tinta);
    -webkit-font-smoothing: antialiased;
}
.gradio-container {
    max-width: 1320px !important;
    width: 100%% !important;
    margin-left: auto !important;
    margin-right: auto !important;
    background: transparent !important;
}
/* resplandores en la página completa, para que no se corten a los lados */
body {
    background:
        radial-gradient(ellipse 45%% 420px at 72%% -120px,
                        var(--resplandor-1), transparent 70%%),
        radial-gradient(ellipse 35%% 360px at 8%% 40px,
                        var(--resplandor-2), transparent 70%%),
        radial-gradient(ellipse 30%% 340px at 98%% 360px,
                        var(--resplandor-3), transparent 70%%),
        var(--fondo) !important;
    background-repeat: no-repeat !important;
    transition: background-color 0.3s ease;
}
footer { display: none !important; }

.html-container { padding: 0 !important; }
.ico { flex: none; }

/* ======================================================================
   Barra superior: marca y botón de tema
   ====================================================================== */
.barra-superior {
    align-items: center !important;
    justify-content: space-between !important;
    padding: 18px 4px 0 4px;
    gap: 12px !important;
}
.barra-superior { flex-wrap: nowrap !important; }
.barra-superior > div { flex: 1 1 auto !important; min-width: 0 !important; }
.marca { display: flex; align-items: center; gap: 12px; }
.marca .logo {
    width: 38px; height: 38px; border-radius: 11px;
    display: grid; place-items: center; flex: none;
    color: #ffffff;
    background: linear-gradient(135deg, var(--azul) 0%%, var(--azul-2) 100%%);
    box-shadow: 0 8px 18px -8px rgba(7, 22, 237, 0.7);
}
.marca .logo svg { color: #ffffff !important; stroke: #ffffff !important; }
.marca .nombre-app {
    font-family: var(--letra-titulos);
    font-weight: 800; font-size: 17px; letter-spacing: -0.3px;
    color: var(--tinta);
}
.marca .nombre-app b { color: var(--azul-texto); font-weight: 800; }
.marca .etiqueta-mono {
    font-family: var(--letra-mono);
    font-size: 11px; font-weight: 500; letter-spacing: 0.4px;
    color: var(--tinta-2);
    padding: 4px 10px;
    border: 1px solid var(--borde);
    border-radius: 999px;
    background: var(--tarjeta);
}
.boton-tema {
    flex: none !important;
    width: auto !important;
    min-width: 0 !important;
    display: inline-flex !important; align-items: center; gap: 8px;
    padding: 8px 16px !important;
    border-radius: 999px !important;
    background: var(--tarjeta) !important;
    color: var(--tinta) !important;
    border: 1px solid var(--borde) !important;
    box-shadow: var(--sombra) !important;
    font-weight: 600 !important; font-size: 13.5px !important;
}
.boton-tema:hover { border-color: var(--azul-borde) !important; color: var(--azul-texto) !important; }
/* el ícono es una máscara: luna en modo claro, sol en modo oscuro */
.boton-tema::before {
    content: "";
    width: 16px; height: 16px; flex: none;
    background-color: currentColor;
    -webkit-mask: url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%%3E%%3Cpath d='M20.5 14.5A8.5 8.5 0 1 1 9.5 3.5a7 7 0 0 0 11 11z'/%%3E%%3C/svg%%3E") center / contain no-repeat;
            mask: url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%%3E%%3Cpath d='M20.5 14.5A8.5 8.5 0 1 1 9.5 3.5a7 7 0 0 0 11 11z'/%%3E%%3C/svg%%3E") center / contain no-repeat;
}
.dark .boton-tema::before {
    -webkit-mask-image: url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'%%3E%%3Ccircle cx='12' cy='12' r='4.2'/%%3E%%3Cpath d='M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6'/%%3E%%3C/svg%%3E");
            mask-image: url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'%%3E%%3Ccircle cx='12' cy='12' r='4.2'/%%3E%%3Cpath d='M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6'/%%3E%%3C/svg%%3E");
}

/* ======================================================================
   Hero: título en dos tonos y cuatro datos del proyecto
   ====================================================================== */
.hero {
    position: relative;
    align-items: center !important;
    gap: 32px !important;
    padding: 34px 4px 26px 4px;
}
/* retícula de puntos que se desvanece */
.hero::before {
    content: "";
    position: absolute; inset: 0 0 0 30%%;
    background-image: radial-gradient(var(--puntos) 1px, transparent 1.5px);
    background-size: 22px 22px;
    -webkit-mask-image: radial-gradient(ellipse 60%% 70%% at 60%% 50%%, #000 15%%, transparent 75%%);
            mask-image: radial-gradient(ellipse 60%% 70%% at 60%% 50%%, #000 15%%, transparent 75%%);
    pointer-events: none;
    z-index: 0;
}
.hero > * { position: relative; z-index: 1; }
.hero-texto { gap: 0 !important; }
.ceja {
    display: inline-flex; align-items: center; gap: 8px;
    font-family: var(--letra-mono);
    font-size: 11.5px; font-weight: 600; letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #ffffff;
    background: var(--azul);
    padding: 6px 13px;
    border-radius: 999px;
    box-shadow: 0 8px 20px -10px rgba(7, 22, 237, 0.8);
}
.titulo-hero {
    font-family: var(--letra-titulos) !important;
    font-size: clamp(44px, 5.6vw, 76px) !important;
    font-weight: 900 !important;
    letter-spacing: -2.4px !important;
    line-height: 0.98 !important;
    margin: 20px 0 0 0 !important;
    color: var(--tinta) !important;
    /* Gradio pinta los h1 con su propio fondo */
    background: none !important;
    -webkit-text-fill-color: currentColor !important;
}
.titulo-hero .acento {
    display: block;
    background-image: linear-gradient(100deg, var(--azul-texto) 0%%, var(--azul-2) 70%%,
                                      #5b3df5 100%%);
    -webkit-background-clip: text;
            background-clip: text;
    -webkit-text-fill-color: transparent;
    padding-bottom: 6px;
}
.bajada {
    font-size: 18px; line-height: 1.55;
    color: var(--tinta-2);
    margin: 18px 0 0 0;
    max-width: 560px;
}
.bajada b { color: var(--tinta); font-weight: 650; }
.institucion {
    margin-top: 16px;
    font-family: var(--letra-mono);
    font-size: 12px; color: var(--tinta-3); letter-spacing: 0.3px;
}
.botones-hero {
    justify-content: flex-start !important;
    gap: 12px !important;
    margin: 24px 0 0 0;
}
.botones-hero button {
    flex: none !important;
    width: auto !important;
    min-width: 0 !important;
    padding: 13px 26px !important;
    font-size: 15px !important;
    font-weight: 650 !important;
    border-radius: 999px !important;
}
.boton-tonal {
    background: var(--tarjeta) !important;
    color: var(--tinta) !important;
    border: 1px solid var(--borde-fuerte) !important;
}
.boton-tonal:hover { border-color: var(--azul-texto) !important; color: var(--azul-texto) !important; }
.boton-relleno {
    background: var(--azul) !important;
    box-shadow: 0 10px 24px -10px rgba(7, 22, 237, 0.85) !important;
}
.boton-relleno:hover { background: var(--azul-fuerte) !important; }

/* tarjetas de datos, como las de la presentación */
.datos {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
}
.dato {
    background: var(--tarjeta);
    border: 1px solid var(--borde);
    border-radius: 18px;
    padding: 18px 18px 16px 18px;
    box-shadow: var(--sombra);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.dato:hover { transform: translateY(-3px); box-shadow: var(--sombra-alta); }
.dato { position: relative; overflow: hidden; }

.datos .dato:nth-child(1) { --color-dato: var(--azul-texto); }
.datos .dato:nth-child(2) { --color-dato: var(--verde); }
.datos .dato:nth-child(3) { --color-dato: var(--naranja); }
.datos .dato .cifra { color: var(--color-dato, var(--azul)); }
.dato .cifra {
    font-family: var(--letra-titulos);
    font-size: 40px; font-weight: 900; letter-spacing: -1.4px;
    line-height: 1; color: var(--azul-texto);
}
.dato .cifra small { font-size: 22px; letter-spacing: -0.5px; margin-left: 2px; }
.dato .que {
    margin-top: 10px;
    font-size: 13.5px; line-height: 1.4; color: var(--tinta-2);
}
.dato .que b { color: var(--tinta); font-weight: 650; }
.dato.lleno {
    background: linear-gradient(140deg, var(--azul) 0%%, var(--azul-2) 100%%);
    border-color: transparent;
    box-shadow: 0 18px 36px -18px rgba(7, 22, 237, 0.9);
}
.datos .dato.lleno .cifra, .datos .dato.lleno .cifra small,
.dato.lleno .que, .dato.lleno .que b { color: #ffffff; }
.dato.lleno .que { opacity: 0.92; }

/* ======================================================================
   Tarjetas base
   ====================================================================== */
.tarjeta {
    background: var(--tarjeta) !important;
    border: 1px solid var(--borde) !important;
    border-radius: 20px !important;
    box-shadow: var(--sombra) !important;
}

/* ======================================================================
   Panel de control
   ====================================================================== */
.panel-control {
    padding: 20px !important;
    gap: 12px !important;
}
.titulo-panel {
    display: flex; align-items: center; gap: 10px;
    font-family: var(--letra-mono);
    font-size: 12px; font-weight: 600;
    letter-spacing: 1.2px; text-transform: uppercase;
    color: var(--tinta-2);
    margin: 4px 0 -4px 0;
}
.titulo-panel.separada {
    border-top: 1px solid var(--borde);
    padding-top: 16px;
    margin-top: 6px;
}
.titulo-panel .num {
    width: 24px; height: 24px; border-radius: 50%%;
    display: grid; place-items: center;
    background: var(--azul); color: #ffffff;
    font-family: var(--letra); font-size: 12px; font-weight: 700;
    letter-spacing: 0;
    box-shadow: 0 6px 14px -6px rgba(7, 22, 237, 0.8);
}
.cargador {
    border: 1.5px dashed var(--borde-fuerte) !important;
    background: var(--superficie) !important;
    border-radius: 14px !important;
    box-shadow: none !important;
}
.cargador * { color: var(--tinta-2); }
.cargador a, .cargador .file-size, .cargador td { color: var(--tinta) !important; }

/* opciones como control segmentado */
.calidad .wrap {
    display: grid !important;
    grid-template-columns: repeat(3, 1fr);
    gap: 4px !important;
    background: var(--superficie);
    border: 1px solid var(--borde);
    padding: 4px;
    border-radius: 16px;
}
/* con cuatro opciones, como el estilo de los videos, van en dos filas de dos */
.calidad .wrap:has(label:nth-of-type(4)) { grid-template-columns: repeat(2, 1fr); }
.calidad label {
    justify-content: center !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    color: var(--tinta-2) !important;
    padding: 9px 4px !important;
    transition: background 0.2s ease, color 0.2s ease;
}
.calidad label:hover { color: var(--tinta) !important; }
.calidad label input { display: none !important; }
.calidad label.selected {
    background: var(--tarjeta) !important;
    color: var(--azul-texto) !important;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.14), 0 0 0 1px var(--borde) !important;
}

/* pastillas de la estimación */
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    background: var(--superficie);
    border: 1px solid var(--borde);
    font-size: 13px; font-weight: 600;
    color: var(--tinta);
    cursor: default;
}
.chip .ico { color: var(--azul-texto); }
.chip.c-azul { background: var(--azul-tenue); border-color: var(--azul-borde); color: var(--azul-texto); }
.chip.c-teal { background: var(--teal-claro); border-color: transparent; color: var(--teal-texto); }
.chip.c-teal .ico { color: var(--teal); }
.chip.c-violeta { background: var(--violeta-claro); border-color: transparent; color: var(--violeta-texto); }
.chip.c-violeta .ico { color: var(--violeta); }
.chip.c-naranja { background: var(--naranja-claro); border-color: transparent; color: var(--naranja-texto); }
.chip.c-naranja .ico { color: var(--naranja); }
.chip.c-rosa { background: var(--rosa-claro); border-color: transparent; color: var(--rosa-texto); }
.chip.c-rosa .ico { color: var(--rosa); }
.chip.aviso-chip { background: var(--aviso-fondo); border-color: var(--aviso-borde); color: var(--aviso-texto); }
.chip.aviso-chip .ico { color: var(--ambar); }

.boton-procesar {
    font-size: 16px !important;
    font-weight: 700 !important;
    padding: 14px !important;
    background: linear-gradient(135deg, var(--azul) 0%%, var(--azul-2) 100%%) !important;
    box-shadow: 0 12px 26px -12px rgba(7, 22, 237, 0.9) !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.boton-procesar:hover {
    transform: translateY(-1px);
    box-shadow: 0 16px 30px -12px rgba(7, 22, 237, 1) !important;
}
.panel-control .label-wrap span { font-weight: 600; }
/* la etiqueta del control deslizante va en gris, sin el recuadro azul */
.panel-control [data-testid="block-info"] {
    background: var(--superficie-2) !important;
    color: var(--tinta-2) !important;
    border: 1px solid var(--borde) !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 3px 9px !important;
}
.panel-control .gr-accordion, .panel-control .accordion {
    background: var(--superficie) !important;
    border: 1px solid var(--borde) !important;
    border-radius: 14px !important;
    box-shadow: none !important;
}

/* ======================================================================
   Avance por etapas
   ====================================================================== */
.avance-tarjeta {
    background: var(--tarjeta);
    border: 1px solid var(--borde);
    border-radius: 20px;
    box-shadow: var(--sombra);
    padding: 16px 20px 12px 20px;
    margin-bottom: 4px;
}
.etapas { display: flex; align-items: flex-start; }
.etapa {
    display: flex; flex-direction: column; align-items: center; gap: 7px;
    width: 64px; flex: none;
}
.etapa .burbuja {
    width: 38px; height: 38px; border-radius: 12px;
    display: grid; place-items: center;
    background: var(--superficie);
    border: 1.5px solid var(--borde);
    color: var(--tinta-3);
    transition: all 0.3s ease;
}
.etapa .nombre { font-size: 12px; font-weight: 600; color: var(--tinta-3); }
.tramo {
    flex: 1; height: 2px; margin-top: 19px;
    background: var(--borde); border-radius: 2px;
}
.tramo.lleno { background: linear-gradient(90deg, var(--verde), #34d399); }
.etapa.hecha .burbuja {
    background: linear-gradient(135deg, #22c55e, #16a34a);
    border-color: transparent; color: #fff;
    box-shadow: 0 6px 14px -6px rgba(22, 163, 74, 0.8);
}
.etapa.hecha .nombre { color: var(--tinta); }
.etapa.activa .burbuja {
    background: linear-gradient(135deg, var(--azul), var(--azul-2));
    border-color: transparent; color: #fff;
    animation: pulso 1.6s infinite;
}
.etapa.activa .nombre { color: var(--azul-texto); }
.etapa.cargando .nombre { color: var(--ambar); }
.etapa.cargando .burbuja {
    border-radius: 50%%;
    background: var(--ambar-claro); color: var(--ambar);
    border: 2px solid rgba(245, 158, 11, 0.35);
    border-top-color: var(--ambar);
    animation: girar 0.9s linear infinite;
}
.etapa.cargando .burbuja .ico { animation: girar 0.9s linear infinite reverse; }
.etapa.omitida { opacity: 0.45; }
.etapa.omitida .burbuja { border-style: dashed; }
@keyframes pulso {
    0%% { box-shadow: 0 0 0 0 rgba(7, 22, 237, 0.45); }
    70%% { box-shadow: 0 0 0 10px rgba(7, 22, 237, 0); }
    100%% { box-shadow: 0 0 0 0 rgba(7, 22, 237, 0); }
}
@keyframes girar { to { transform: rotate(360deg); } }
.barra {
    margin-top: 14px;
    height: 8px;
    border-radius: 999px;
    background: var(--superficie-2);
    overflow: hidden;
}
.barra .relleno {
    height: 100%%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--azul) 0%%, var(--azul-2) 100%%);
    position: relative;
    transition: width 0.6s ease;
}
.barra .relleno::after {
    content: "";
    position: absolute; inset: 0;
    background: linear-gradient(90deg, rgba(255, 255, 255, 0) 0%%,
                                rgba(255, 255, 255, 0.55) 50%%,
                                rgba(255, 255, 255, 0) 100%%);
    animation: brillo 1.6s linear infinite;
    transform: translateX(-100%%);
}
.avance-tarjeta.completo .relleno { background: linear-gradient(90deg, #22c55e, #16a34a); }
.avance-tarjeta.completo .relleno::after { display: none; }
.avance-tarjeta.completo .avance-nota b { color: var(--verde); }
@keyframes brillo { to { transform: translateX(100%%); } }
.avance-nota b { color: var(--tinta); font-family: var(--letra-mono); }
.avance-nota {
    margin-top: 9px;
    font-size: 13px; color: var(--tinta-2);
    text-align: center;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}

/* ======================================================================
   Pestañas
   ====================================================================== */
.pestanas .tab-wrapper { border: none !important; padding: 0 !important; }
.pestanas .tab-container[role="tablist"] {
    display: inline-flex !important;
    width: auto !important;
    gap: 2px;
    padding: 4px;
    background: var(--superficie-2);
    border-radius: 999px;
    border: 1px solid var(--borde);
}
.pestanas button[role="tab"] {
    font-weight: 600; font-size: 14px;
    color: var(--tinta-2) !important;
    padding: 7px 18px !important;
    border-radius: 999px !important;
    border: none !important;
    background: transparent;
}
.pestanas button[role="tab"]::after { display: none !important; }
.pestanas button[role="tab"].selected {
    background: var(--tarjeta) !important;
    color: var(--azul-texto) !important;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.16);
}

/* ======================================================================
   El portarretrato
   ====================================================================== */
.portarretrato {
    position: relative;
    padding: 18px 22px 14px 22px !important;
    gap: 14px !important;
    background:
        radial-gradient(ellipse 70%% 45%% at 50%% 0%%, var(--azul-tenue) 0%%,
                        transparent 70%%),
        var(--tarjeta) !important;
}
.cabeza-marco {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 4px;
}
.cabeza-marco .hora {
    font-family: var(--letra-titulos);
    font-size: 30px; font-weight: 900; letter-spacing: -1px;
    color: var(--tinta);
}
.cabeza-marco .fecha {
    font-size: 13.5px; color: var(--tinta-2); margin-left: 10px;
}
.cabeza-marco .estado {
    display: inline-flex; align-items: center; gap: 7px;
    font-family: var(--letra-mono);
    font-size: 11.5px; font-weight: 600; letter-spacing: 0.4px;
    text-transform: uppercase;
    color: var(--tinta-2);
    background: var(--superficie);
    border: 1px solid var(--borde);
    padding: 5px 12px;
    border-radius: 999px;
}
.cabeza-marco .estado::before {
    content: ""; width: 7px; height: 7px; border-radius: 50%%;
    background: var(--tinta-3);
}
.cabeza-marco .estado.en-vivo { color: var(--azul-texto); background: var(--azul-tenue); border-color: var(--azul-borde); }
.cabeza-marco .estado.en-vivo::before { background: #22c55e; box-shadow: 0 0 6px #22c55e; }

/* el marco físico: bisel negro con reflejo, nombre grabado y foquito */
.bisel {
    position: relative;
    padding: 12px 12px 28px 12px !important;
    border-radius: 16px;
    background: linear-gradient(150deg, #2c2c31 0%%, var(--bisel) 45%%, #0b0b0d 100%%) !important;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.10) inset,
        0 0 0 1px #000,
        0 30px 50px -26px rgba(15, 23, 42, 0.55),
        0 14px 20px -12px rgba(15, 23, 42, 0.35);
    gap: 0 !important;
    flex: none !important;
}
.bisel::before {
    content: "PORTARRETRATO  IA";
    position: absolute; left: 0; right: 0; bottom: 9px;
    text-align: center;
    font-family: var(--letra-mono);
    font-size: 9px; letter-spacing: 3.5px; font-weight: 600;
    color: #5b5b62;
}
.bisel::after {
    content: "";
    position: absolute; right: 18px; bottom: 11px;
    width: 6px; height: 6px; border-radius: 50%%;
    background: #4ade80; box-shadow: 0 0 7px #4ade80;
}
.marco {
    height: clamp(300px, calc(100vh - 420px), 560px) !important;
    background: var(--paspartu) !important;
    border-radius: 3px !important;
    padding: 16px !important;
    box-shadow:
        inset 0 3px 8px rgba(0, 0, 0, 0.35),
        inset 0 0 0 1px rgba(0, 0, 0, 0.5) !important;
    overflow: hidden;
    position: relative !important;
    transition: background-color 0.3s ease;
}
.marco, .marco > div, .marco .image-container, .marco .image-frame {
    background: var(--paspartu) !important;
    border: none !important;
}
.marco .image-container, .marco .image-frame, .marco button {
    height: 100%% !important;
    overflow: hidden;
}
.marco img {
    object-fit: contain;
    height: 100%% !important;
    box-shadow: 0 0 0 1px rgba(0, 0, 0, 0.12), 0 2px 6px rgba(0, 0, 0, 0.18);
}
.marco::after {
    content: "";
    position: absolute; inset: 0;
    pointer-events: none;
    background: linear-gradient(118deg, rgba(255, 255, 255, 0.16) 0%%,
                                rgba(255, 255, 255, 0.04) 28%%,
                                rgba(255, 255, 255, 0) 42%%);
}
.marco img.entra { animation: aparecer 1.1s ease both, acercar 9s ease-out both; }
@keyframes aparecer { from { opacity: 0; } to { opacity: 1; } }
@keyframes acercar { from { transform: scale(1.0); } to { transform: scale(1.035); } }
.marco .empty {
    display: flex !important; flex-direction: column;
    align-items: center; justify-content: center; gap: 10px;
    color: var(--vacio-texto) !important;
}
.marco .empty svg { opacity: 0.5; }
.marco .icon-button-wrapper { display: none !important; }
.marco .empty::after {
    content: "Tus fotos aparecerán aquí";
    font-size: 16px; font-weight: 600; color: var(--vacio-texto);
}

/* la ficha de cada pieza */
.ficha { padding: 2px 6px 0 6px; }
.ficha .descripcion {
    font-family: var(--letra-titulos);
    font-size: 21px; font-weight: 800; line-height: 1.3; letter-spacing: -0.3px;
    color: var(--tinta);
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
    overflow: hidden;
}
.ficha-vacia .descripcion {
    font-family: var(--letra);
    font-weight: 500; color: var(--tinta-2); font-size: 16px; letter-spacing: 0;
}
.ficha .descripcion-resto {
    margin-top: 5px; font-size: 15px; line-height: 1.5;
    color: var(--tinta-2);
    display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical;
    overflow: hidden;
}
.pantalla-completa .ficha .descripcion-resto { color: #cbd5e1; font-size: 17px; }
.marco-video video {
    width: 100%% !important; height: 100%% !important;
    object-fit: contain; background: #111;
}
.ficha .credito { margin-top: 5px; font-size: 11.5px; color: var(--tinta-3); }
.ficha .descripcion.pendiente {
    font-family: var(--letra);
    font-weight: 500; font-size: 15px; color: var(--tinta-2); opacity: 0.7;
}

/* sello discreto en la esquina mientras se procesa */
.bisel .sello {
    position: absolute !important; left: 34px; top: 34px; z-index: 5;
    pointer-events: none; width: auto !important; min-width: 0 !important;
}
.sello-foto {
    display: flex; flex-wrap: wrap; align-items: center; gap: 4px;
    max-width: 440px;
    padding: 5px 7px; border-radius: 12px;
    background: rgba(15, 23, 42, 0.6); color: #f8fafc;
    font-size: 11.5px; font-weight: 600; letter-spacing: 0.2px;
    backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.25);
}
.sello-foto .paso {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 2px 8px 2px 6px; border-radius: 999px;
}
.sello-foto .paso.hecho { color: #bbf7d0; }
.sello-foto .paso.hecho svg { color: #4ade80; stroke: #4ade80; }
.sello-foto .paso.en_curso { background: rgba(92, 187, 246, 0.22); color: #ffffff; }
.sello-foto .paso.pendiente { color: rgba(248, 250, 252, 0.55); font-weight: 500; }
.sello-foto .latido {
    width: 7px; height: 7px; border-radius: 50%%; background: #5cbbf6;
    animation: latido 1.4s ease-in-out infinite;
}
.sello-foto .hueco {
    width: 6px; height: 6px; border-radius: 50%%;
    border: 1.5px solid rgba(248, 250, 252, 0.5);
}
@keyframes latido { 0%%, 100%% { opacity: 0.35; transform: scale(0.8); }
                    50%% { opacity: 1; transform: scale(1.1); } }
.ficha-pie {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; margin-top: 12px; flex-wrap: wrap;
}
.pastillas { display: flex; gap: 6px; flex-wrap: wrap; }
.mini {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 3px 10px; border-radius: 999px;
    background: var(--azul-tenue); color: var(--azul-texto);
    font-size: 12px; font-weight: 600;
}
.mini.m-gris {
    background: var(--superficie); color: var(--tinta-2);
    border: 1px solid var(--borde);
    font-family: var(--letra-mono); font-weight: 500;
}
.mini.m-naranja { background: var(--naranja-claro); color: var(--naranja-texto); }
.mini.m-violeta { background: var(--violeta-claro); color: var(--violeta-texto); }
.mini.m-verde { background: var(--verde-claro); color: var(--verde-texto); }
.mini.m-rosa { background: var(--rosa-claro); color: var(--rosa-texto); }
.avance-fotos { display: flex; align-items: center; gap: 10px; }
.contador { font-family: var(--letra-mono); font-size: 12px; font-weight: 500; color: var(--tinta-3); }
.puntos { display: flex; gap: 5px; }
.punto {
    width: 7px; height: 7px; border-radius: 999px;
    background: var(--borde-fuerte); transition: all 0.3s ease;
}
.punto.activo { width: 22px; background: var(--azul); }
.detalles { margin-top: 6px; font-size: 12px; color: var(--tinta-3); }
.detalles summary { cursor: pointer; font-weight: 600; width: fit-content; }
.detalles div { margin-top: 3px; }

.controles-marco {
    align-items: center !important;
    justify-content: flex-end !important;
    gap: 10px !important;
}
.narracion:has(.empty) { display: none !important; }
.narracion {
    background: var(--superficie) !important;
    border: 1px solid var(--borde) !important;
    border-radius: 999px !important;
    box-shadow: none !important;
    padding: 2px 14px !important;
    min-height: 0 !important;
}
.narracion label[data-testid="block-label"],
.narracion .icon-button-wrapper,
.narracion .waveform-container,
.narracion .timestamps { display: none !important; }
.narracion .component-wrapper { padding: 0 !important; }
.narracion .controls { margin: 0 !important; padding: 2px 0 !important; }
.narracion button { color: var(--tinta-2) !important; }
.boton-completo {
    flex: none !important;
    width: auto !important;
    padding: 8px 18px !important;
    border-radius: 999px !important;
    background: var(--azul-tenue) !important;
    color: var(--azul-texto) !important;
    border: 1px solid var(--azul-borde) !important;
    font-weight: 650 !important;
}

/* ======================================================================
   Pantalla completa, siempre oscura
   ====================================================================== */
.portarretrato.pantalla-completa {
    position: fixed !important;
    inset: 0;
    z-index: 1000;
    border-radius: 0 !important;
    border: none !important;
    justify-content: center;
    padding: 3vh 6vw !important;
    background:
        radial-gradient(ellipse 60%% 50%% at 50%% 0%%,
                        rgba(76, 125, 255, 0.30), rgba(76, 125, 255, 0) 70%%),
        #05080f !important;
}
.pantalla-completa .bisel { max-width: min(1240px, 112vh); margin: 0 auto; width: 100%%; }
.pantalla-completa .marco { height: 64vh !important; }
.pantalla-completa .cabeza-marco .hora { color: #f1f5f9; }
.pantalla-completa .cabeza-marco .fecha { color: #94a3b8; }
.pantalla-completa .cabeza-marco .estado {
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(255, 255, 255, 0.12);
    color: #cbd5e1;
}
.pantalla-completa .ficha { text-align: center; }
.pantalla-completa .ficha .descripcion { color: #f1f5f9; font-size: 24px; }
.pantalla-completa .ficha-pie { justify-content: center; }
.pantalla-completa .mini { background: rgba(255, 255, 255, 0.10) !important; color: #e2e8f0 !important; border-color: transparent !important; }
.pantalla-completa .punto { background: rgba(255, 255, 255, 0.25); }
.pantalla-completa .punto.activo { background: #8fb0ff; }
.pantalla-completa .detalles { display: none; }
.pantalla-completa .sello { display: none !important; }
.pantalla-completa .marco-video { height: 64vh !important; }
.pantalla-completa .ficha .credito { color: #94a3b8; }
.pantalla-completa .descripcion.pendiente { visibility: hidden; }
.pantalla-completa .controles-marco {
    position: absolute;
    right: 24px; bottom: 20px;
}
.pantalla-completa .narracion {
    position: absolute !important;
    width: 1px !important; height: 1px !important;
    overflow: hidden !important;
    visibility: hidden !important;
    pointer-events: none;
}
.pantalla-completa .mini svg { color: #e2e8f0 !important; stroke: #e2e8f0 !important; }
.pantalla-completa .boton-completo {
    background: rgba(255, 255, 255, 0.08) !important;
    border-color: rgba(255, 255, 255, 0.16) !important;
    color: #cbd5e1 !important;
}

/* ======================================================================
   Antes y después
   Cada fila es una pareja: a la izquierda el original y a la derecha el
   resultado. La galería alterna antes y después, así que los impares son
   originales y los pares resultados.
   ====================================================================== */
.comparacion-cabeza {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
    background: var(--tarjeta);
    border: 1px solid var(--borde);
    border-radius: 20px;
    box-shadow: var(--sombra);
}
.leyenda { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.leyenda .lado {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 14px 7px 8px;
    border-radius: 999px;
    font-size: 13.5px; font-weight: 650;
}
.leyenda .lado .marca-lado {
    font-family: var(--letra-mono);
    font-size: 10.5px; font-weight: 600; letter-spacing: 1.2px;
    padding: 3px 9px; border-radius: 999px;
}
.leyenda .lado.antes {
    background: var(--superficie); color: var(--tinta-2);
    border: 1.5px dashed var(--borde-fuerte);
}
.leyenda .lado.antes .marca-lado { background: var(--tinta-2); color: var(--tarjeta); }
.leyenda .lado.despues {
    background: var(--azul-tenue); color: var(--azul-texto);
    border: 1.5px solid var(--azul-borde);
}
.leyenda .lado.despues .marca-lado {
    background: linear-gradient(135deg, var(--azul), var(--azul-2)); color: #ffffff;
}
.leyenda .flecha {
    width: 30px; height: 30px; border-radius: 50%%;
    display: grid; place-items: center;
    background: var(--azul); color: #ffffff;
    box-shadow: 0 6px 14px -6px rgba(7, 22, 237, 0.9);
}
.leyenda .flecha svg { color: #ffffff !important; stroke: #ffffff !important; }
.comparacion-nota { font-size: 13px; color: var(--tinta-2); }

.galeria {
    border-radius: 20px !important;
    background: var(--tarjeta) !important;
    border: 1px solid var(--borde) !important;
    box-shadow: var(--sombra) !important;
}
.galeria .grid-container {
    counter-reset: pareja;
    column-gap: 46px !important;
    row-gap: 30px !important;
    padding: 18px 18px 22px 18px !important;
}
.galeria .gallery-item { position: relative; overflow: visible !important; }
.galeria button, .galeria img, .galeria video, .galeria .thumbnail-item {
    border-radius: 14px !important;
}
.galeria .thumbnail-item {
    background: var(--superficie) !important;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.galeria .thumbnail-item:hover { transform: translateY(-2px); }

/* original: marco punteado y neutro */
.galeria .gallery-item:nth-child(odd) { counter-increment: pareja; }
.galeria .gallery-item:nth-child(odd) .thumbnail-item {
    border: 2px dashed var(--borde-fuerte) !important;
    box-shadow: none !important;
}
/* resultado: marco azul sólido con resplandor */
.galeria .gallery-item:nth-child(even) .thumbnail-item {
    border: 2px solid var(--azul) !important;
    box-shadow: 0 0 0 4px var(--azul-tenue),
                0 18px 36px -18px rgba(7, 22, 237, 0.75) !important;
}

/* etiquetas en la esquina de cada imagen */
.galeria .gallery-item::before {
    position: absolute; top: 12px; left: 12px; z-index: 3;
    font-family: var(--letra-mono);
    font-size: 11px; font-weight: 600; letter-spacing: 1.3px;
    padding: 5px 11px; border-radius: 999px;
    pointer-events: none;
    backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
}
.galeria .gallery-item:nth-child(odd)::before {
    content: counter(pareja, decimal-leading-zero) "  ·  ANTES";
    background: rgba(15, 23, 42, 0.72); color: #e2e8f0;
}
.galeria .gallery-item:nth-child(even)::before {
    content: "DESPUÉS  ·  CON IA";
    background: linear-gradient(135deg, var(--azul), var(--azul-2)); color: #ffffff;
    box-shadow: 0 6px 14px -6px rgba(7, 22, 237, 0.9);
}
/* flecha entre el original y el resultado */
.galeria .gallery-item:nth-child(even)::after {
    content: "";
    position: absolute; top: 50%%; left: -38px; z-index: 4;
    width: 30px; height: 30px; margin-top: -15px;
    border-radius: 50%%;
    background-color: var(--azul);
    background-image: url("data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%%3E%%3Cpath d='M5 12h14M13 6l6 6-6 6'/%%3E%%3C/svg%%3E");
    background-size: 16px 16px; background-position: center; background-repeat: no-repeat;
    box-shadow: 0 0 0 4px var(--tarjeta), 0 6px 14px -6px rgba(7, 22, 237, 0.9);
    pointer-events: none;
}

/* leyendas inferiores: gris en el original, azul en el resultado */
.galeria .caption-label {
    font-size: 12.5px !important; font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 5px 10px !important;
    max-width: calc(100%% - 20px) !important;
    opacity: 1 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}
.galeria .gallery-item:nth-child(odd) .caption-label {
    background: rgba(15, 23, 42, 0.72) !important; color: #e2e8f0 !important;
}
.galeria .gallery-item:nth-child(even) .caption-label {
    background: rgba(7, 22, 237, 0.88) !important; color: #ffffff !important;
}

/* ======================================================================
   Cómo funciona: tarjetas con íconos en degradado
   ====================================================================== */
.explicacion {
    background: var(--tarjeta);
    border: 1px solid var(--borde);
    border-radius: 22px;
    box-shadow: var(--sombra);
    padding: 22px 22px 22px 22px;
}
.seccion-titulo {
    font-family: var(--letra-titulos);
    font-size: 24px; font-weight: 900; letter-spacing: -0.6px;
    margin: 2px 0 6px 2px;
    color: var(--tinta);
}
.seccion-bajada {
    font-size: 14.5px; color: var(--tinta-2);
    margin: 0 2px 16px 2px; line-height: 1.5;
}
.modelos {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(310px, 1fr));
    gap: 12px;
}
.modelo {
    display: flex; gap: 12px; align-items: flex-start;
    background: var(--superficie);
    border: 1px solid var(--borde);
    border-radius: 16px;
    padding: 14px;
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}
.modelo:hover {
    transform: translateY(-3px);
    box-shadow: var(--sombra-alta);
    border-color: var(--azul-borde);
}
.modelo-ico {
    width: 42px; height: 42px; flex: none; border-radius: 13px;
    display: grid; place-items: center;
    color: #ffffff;
    box-shadow: 0 8px 18px -10px rgba(15, 23, 42, 0.6);
}
.modelo-ico svg { color: #ffffff !important; stroke: #ffffff !important; }
.modelo-ico.t-mejorar  { background: linear-gradient(135deg, #0716ed, #3a46ff); }
.modelo-ico.t-detectar { background: linear-gradient(135deg, #0d9488, #34d399); }
.modelo-ico.t-caras    { background: linear-gradient(135deg, #7c3aed, #c084fc); }
.modelo-ico.t-color    { background: linear-gradient(135deg, #ea580c, #fbbf24); }
.modelo-ico.t-imagen   { background: linear-gradient(135deg, #be185d, #fb7185); }
.modelo-ico.t-describir{ background: linear-gradient(135deg, #4f46e5, #818cf8); }
.modelo-ico.t-contar   { background: linear-gradient(135deg, #16a34a, #84cc16); }
.modelo-ico.t-traducir { background: linear-gradient(135deg, #0891b2, #38bdf8); }
.modelo-ico.t-narrar   { background: linear-gradient(135deg, #db2777, #f472b6); }
.modelo-ico.t-video    { background: linear-gradient(135deg, #e11d48, #f59e0b); }
.modelo-nombre { font-weight: 700; font-size: 15px; color: var(--tinta); }
.modelo-rol {
    font-size: 11.5px; font-weight: 700; letter-spacing: 0.3px;
    text-transform: uppercase;
    color: var(--azul); margin-top: 2px;
}
.modelo-frase { font-size: 13.5px; color: var(--tinta-2); margin-top: 5px; line-height: 1.45; }
.nota-suave { margin: 16px 2px 0 2px; font-size: 13.5px; color: var(--tinta-2); }
.advertencia {
    display: flex; align-items: center; gap: 10px;
    margin-top: 12px;
    padding: 11px 14px;
    border-radius: 12px;
    background: var(--aviso-fondo); border: 1px solid var(--aviso-borde);
    color: var(--aviso-texto); font-weight: 600; font-size: 14px;
}
.advertencia .ico { color: var(--ambar); flex: none; }

/* ======================================================================
   Pantallas chicas y proyectores
   ====================================================================== */
@media (max-height: 800px) {
    .hero { padding-top: 22px; padding-bottom: 18px; }
    .bajada { font-size: 16.5px; margin-top: 14px; }
    .titulo-hero { font-size: clamp(40px, 5vw, 62px) !important; }
}
@media (max-width: 900px) {
    .hero::before { inset: 0; }
    .marca .etiqueta-mono { display: none; }
}

/* transición suave al cambiar de modo */
.tarjeta, .dato, .modelo, .avance-tarjeta, .explicacion, .chip, .boton-tema {
    transition: background-color 0.3s ease, border-color 0.3s ease,
                color 0.3s ease, transform 0.25s ease, box-shadow 0.25s ease;
}
""" % {"letra": LETRA, "titulos": LETRA_TITULOS, "mono": LETRA_MONO}

# Clave con la que el navegador recuerda el modo elegido.
CLAVE_TEMA = "portarretrato-tema"

# JavaScript de inicio: modo claro u oscuro según la preferencia guardada,
# reloj, animación al cambiar de imagen y salida de pantalla completa con Esc.
SCRIPT = """
() => {
    // el modo por omisión es el claro; si el usuario eligió el oscuro, se
    // recuerda en el navegador
    let preferido = 'light';
    try { preferido = localStorage.getItem('%(clave)s') || 'light'; } catch (e) {}
    const url = new URL(window.location);
    if (url.searchParams.get('__theme') !== preferido) {
        url.searchParams.set('__theme', preferido);
        window.location.replace(url.href);
        return;
    }
    const nombrarBoton = () => {
        const oscuro = document.body.classList.contains('dark');
        document.querySelectorAll('.boton-tema').forEach(b => {
            b.textContent = oscuro ? 'Modo claro' : 'Modo oscuro';
            b.setAttribute('aria-label', oscuro ? 'Cambiar a modo claro'
                                                : 'Cambiar a modo oscuro');
        });
    };
    setTimeout(nombrarBoton, 50);

    const ponerHora = () => {
        const ahora = new Date();
        const hora = document.querySelector('.cabeza-marco .hora');
        const fecha = document.querySelector('.cabeza-marco .fecha');
        if (hora) {
            hora.textContent = ahora.toLocaleTimeString('es-MX',
                {hour: '2-digit', minute: '2-digit'});
        }
        if (fecha) {
            const texto = ahora.toLocaleDateString('es-MX',
                {weekday: 'long', day: 'numeric', month: 'long'});
            fecha.textContent = texto.charAt(0).toUpperCase() + texto.slice(1);
        }
    };
    ponerHora();
    setInterval(ponerHora, 15000);

    let anterior = null;
    const revisar = () => {
        const img = document.querySelector('.marco img');
        const video = document.querySelector('.marco-video video');
        const hay = img || (video && video.offsetParent !== null);
        const estado = document.querySelector('.cabeza-marco .estado');
        if (estado) {
            const texto = hay ? 'En reproducción' : 'En espera';
            if (estado.textContent !== texto) {
                estado.textContent = texto;
                estado.classList.toggle('en-vivo', !!hay);
            }
        }
        if (img && img.src !== anterior) {
            anterior = img.src;
            img.classList.remove('entra');
            void img.offsetWidth;
            img.classList.add('entra');
        }
    };
    new MutationObserver(revisar).observe(document.body,
        {subtree: true, childList: true, attributes: true,
         attributeFilter: ['src']});

    document.addEventListener('fullscreenchange', () => {
        if (!document.fullscreenElement) {
            document.querySelectorAll('.pantalla-completa')
                .forEach(el => el.classList.remove('pantalla-completa'));
            const boton = document.querySelector('.boton-completo');
            if (boton) boton.textContent = 'Pantalla completa';
        }
    });
}
""" % {"clave": CLAVE_TEMA}

# Alterna entre modo claro y oscuro sin recargar la página. Gradio aplica los
# colores oscuros con la clase dark del body; la preferencia se guarda y se
# escribe en la dirección para que una recarga la conserve.
CAMBIAR_TEMA = """
() => {
    const oscuro = !document.body.classList.contains('dark');
    document.body.classList.toggle('dark', oscuro);
    const modo = oscuro ? 'dark' : 'light';
    try { localStorage.setItem('%(clave)s', modo); } catch (e) {}
    const url = new URL(window.location);
    url.searchParams.set('__theme', modo);
    history.replaceState(null, '', url.href);
    document.querySelectorAll('.boton-tema').forEach(b => {
        b.textContent = oscuro ? 'Modo claro' : 'Modo oscuro';
    });
}
""" % {"clave": CLAVE_TEMA}

PANTALLA_COMPLETA = """
() => {
    const marco = document.querySelector('.portarretrato');
    if (!marco) return;
    if (marco.classList.contains('pantalla-completa')) {
        marco.classList.remove('pantalla-completa');
        if (document.fullscreenElement) document.exitFullscreen();
    } else {
        marco.classList.add('pantalla-completa');
        if (marco.requestFullscreen) marco.requestFullscreen().catch(() => {});
    }
    const boton = document.querySelector('.boton-completo');
    if (boton) {
        boton.textContent = marco.classList.contains('pantalla-completa')
            ? 'Salir' : 'Pantalla completa';
    }
}
"""

SUBIR_FOTOS = """
() => {
    document.querySelector('.area-trabajo')
        ?.scrollIntoView({behavior: 'smooth', block: 'start'});
    document.querySelector('.cargador input[type=file]')?.click();
}
"""


def ir_a_pestana(nombre):
    """Devuelve el JavaScript que cambia de pestaña y desplaza la vista."""
    return """
() => {
    const pestana = [...document.querySelectorAll('button[role=tab]')]
        .find(b => b.textContent.trim() === '%s');
    if (pestana) pestana.click();
    document.querySelector('.area-trabajo')
        ?.scrollIntoView({behavior: 'smooth', block: 'start'});
}
""" % nombre


MARCA = """
<div class="marca">
  <span class="logo">%s</span>
  <span class="nombre-app">Portarretrato <b>IA</b></span>
  <span class="etiqueta-mono">TecNM · Campus Culiacán</span>
</div>
""" % icono("imagen", 20)

HERO = """
<div class="hero-encabezado">
  <span class="ceja">Proyecto final · Inteligencia Artificial</span>
  <h1 class="titulo-hero">Portarretrato
    <span class="acento">inteligente</span></h1>
  <p class="bajada">Mejora la calidad de tus fotografías, restaura y
    colorea imágenes antiguas, transforma videos a estilo anime y genera
    descripciones y narraciones automáticas mediante
    <b>Inteligencia Artificial</b>.</p>
  <div class="institucion">Ingeniería en Sistemas Computacionales</div>
</div>
"""

# Cuatro datos del proyecto, tomados de las mediciones del README.
DATOS_HERO = """
<div class="datos">
  <div class="dato">
    <div class="cifra">11</div>
    <div class="que"><b>modelos de IA</b> encadenados: mejorar, reconstruir,
      colorear, describir, narrar y estilizar</div>
  </div>
  <div class="dato">
    <div class="cifra">2</div>
    <div class="que">estilos que piden <b>tarjeta gráfica</b>; todo lo demás
      corre en el procesador</div>
  </div>
  <div class="dato">
    <div class="cifra">~2<small>GB</small></div>
    <div class="que">de RAM en el <b>pico de memoria</b>, un modelo a la vez</div>
  </div>
  <div class="dato lleno">
    <div class="cifra">1<small>s</small></div>
    <div class="que">para mostrar <b>lo ya procesado</b>, sin cargar modelos</div>
  </div>
</div>
"""

# Encabezado de la pestaña Antes y después: explica cómo leer cada fila.
CABEZA_COMPARACION = """
<div class="comparacion-cabeza">
  <div class="leyenda">
    <span class="lado antes"><span class="marca-lado">ANTES</span>Lo que subiste</span>
    <span class="flecha">%s</span>
    <span class="lado despues"><span class="marca-lado">DESPUÉS</span>Lo que hizo la IA</span>
  </div>
  <div class="comparacion-nota">Cada fila corresponde a una fotografía o
    a un video. Al hacer clic sobre una imagen se muestra ampliada, y la
    descripción completa aparece debajo de cada pieza en el
    portarretrato.</div>
</div>
""" % ('<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
       'stroke="currentColor" stroke-width="2.4" stroke-linecap="round" '
       'stroke-linejoin="round" aria-hidden="true">'
       '<path d="M5 12h14M13 6l6 6-6 6"/></svg>')

CABEZA_MARCO = """
<div class="cabeza-marco">
  <div><span class="hora">--:--</span><span class="fecha"></span></div>
  <span class="estado">En espera</span>
</div>
"""


def titulo_panel(numero, texto):
    """Encabezado numerado de cada sección del panel de control."""
    return ('<div class="titulo-panel%s"><span class="num n%d">%d</span>%s'
            '</div>' % ("" if numero == 1 else " separada", numero, numero,
                        texto))


# Opciones de launch(). En Gradio 6, el tema, los estilos y el script se
# pasan aquí y no a gr.Blocks().
OPCIONES_LANZAMIENTO = {"inbrowser": True, "theme": TEMA, "css": ESTILOS,
                        "js": SCRIPT}

with gr.Blocks(title="Portarretrato digital inteligente") as demo:
    with gr.Row(elem_classes="barra-superior"):
        gr.HTML(MARCA, container=False, padding=False)
        boton_tema = gr.Button("Modo oscuro", size="sm", scale=0,
                               elem_classes="boton-tema")

    with gr.Row(equal_height=False, elem_classes="hero"):
        with gr.Column(scale=7, min_width=320, elem_classes="hero-texto"):
            gr.HTML(HERO, container=False, padding=False)
            with gr.Row(elem_classes="botones-hero"):
                boton_subir = gr.Button("Subir fotos y videos",
                                        variant="primary",
                                        elem_classes="boton-relleno")
                boton_como = gr.Button("Cómo funciona", variant="secondary",
                                       elem_classes="boton-tonal")
        with gr.Column(scale=5, min_width=320, elem_classes="hero-datos"):
            gr.HTML(DATOS_HERO, container=False, padding=False)

    estado_resultados = gr.State([])
    estado_indice = gr.State(0)

    with gr.Row(equal_height=False, elem_classes="area-trabajo"):
        with gr.Column(scale=3, min_width=300,
                       elem_classes=["tarjeta", "panel-control"]):
            gr.HTML(titulo_panel(1, "Tus fotos y videos"), container=False,
                    padding=False)
            entrada_archivos = gr.File(
                show_label=False,
                file_count="multiple",
                file_types=["image", "video"],
                type="filepath",
                height=140,
                elem_classes="cargador")

            gr.HTML(titulo_panel(2, "Calidad"), container=False,
                    padding=False)
            control_modelo = gr.Radio(
                show_label=False,
                choices=list(MODELOS_MEJORA.keys()),
                value="Nítida",
                container=False,
                elem_classes="calidad")

            gr.HTML(titulo_panel(3, "Estilo de las fotos"), container=False,
                    padding=False)
            control_estilo_foto = gr.Radio(
                show_label=False,
                choices=list(ESTILOS_DE_FOTO),
                value="Ghibli (SDXL)",
                container=False,
                elem_classes="calidad")

            gr.HTML(titulo_panel(4, "Estilo de los videos"), container=False,
                    padding=False)
            control_estilo_video = gr.Radio(
                show_label=False,
                choices=list(ESTILOS_DE_VIDEO.keys()),
                value="Ghibli Pro",
                container=False,
                elem_classes="calidad")

            estimacion = gr.HTML("", container=False, padding=False)

            boton_procesar = gr.Button("Procesar", variant="primary",
                                       size="lg",
                                       elem_classes="boton-procesar")

            with gr.Accordion("Ajustes", open=False):
                control_voz = gr.Checkbox(label="Narrar en voz alta",
                                          value=True)
                control_caras = gr.Checkbox(label="Reconstruir rostros",
                                            value=True)
                control_color = gr.Checkbox(label="Colorear fotos antiguas",
                                            value=True)
                control_espanol = gr.Checkbox(label="Descripción en español",
                                              value=True)
                control_original = gr.Checkbox(
                    label="Procesar al tamaño original", value=False)
                control_guardados = gr.Checkbox(
                    label="Usar los resultados guardados", value=True)
                control_lado = gr.Slider(
                    label="Lado máximo de entrada",
                    minimum=LADO_MINIMO, maximum=LADO_MAXIMO, step=32,
                    value=LADO_INICIAL)

            with gr.Accordion("Descargar", open=False):
                boton_descargar = gr.Button("Preparar el archivo")
                archivo_descarga = gr.File(label="Fotografías mejoradas",
                                           visible=False)

        with gr.Column(scale=9, min_width=480):
            aviso = gr.HTML("", container=False, padding=False)
            with gr.Tabs(elem_classes="pestanas"):
                with gr.Tab("Portarretrato"):
                    with gr.Column(elem_classes=["tarjeta", "portarretrato"]):
                        gr.HTML(CABEZA_MARCO, container=False, padding=False)
                        with gr.Column(elem_classes="bisel"):
                            marco = gr.Image(
                                height=520, show_label=False,
                                elem_classes="marco", container=False,
                                buttons=[])
                            marco_video = gr.Video(
                                height=520, show_label=False,
                                autoplay=True, loop=True, visible=False,
                                interactive=False, container=False,
                                elem_classes=["marco", "marco-video"])
                            sello = gr.HTML("", container=False,
                                            padding=False,
                                            elem_classes="sello")
                        ficha = gr.HTML(ficha_vacia(), container=False,
                                        padding=False)
                        with gr.Row(elem_classes="controles-marco"):
                            narracion = gr.Audio(
                                label="Narración", type="filepath",
                                autoplay=True, scale=4,
                                elem_classes="narracion",
                                waveform_options=gr.WaveformOptions(
                                    waveform_color="#bbf7d0",
                                    waveform_progress_color="#16a34a"))
                            boton_completo = gr.Button(
                                "Pantalla completa", size="sm", scale=1,
                                min_width=140, elem_classes="boton-completo")
                    reloj = gr.Timer(SEGUNDOS_POR_FOTO, active=False)
                with gr.Tab("Antes y después"):
                    gr.HTML(CABEZA_COMPARACION, container=False,
                            padding=False)
                    galeria = gr.Gallery(show_label=False, columns=2,
                                         height=560, object_fit="contain",
                                         elem_classes="galeria")
                with gr.Tab("Cómo funciona"):
                    gr.HTML(explicacion_html(), container=False,
                            padding=False)

    control_original.change(
        fn=lambda marcado: gr.update(interactive=not marcado),
        inputs=[control_original], outputs=[control_lado])

    for control, evento in [(entrada_archivos, "change"),
                            (control_modelo, "change"),
                            (control_lado, "release"),
                            (control_original, "change"),
                            (control_caras, "change"),
                            (control_voz, "change"),
                            (control_color, "change"),
                            (control_estilo_video, "change"),
                            (control_espanol, "change"),
                            (control_guardados, "change"),
                            (control_estilo_foto, "change")]:
        getattr(control, evento)(
            fn=estimar,
            inputs=[entrada_archivos, control_modelo, control_lado,
                    control_original, control_caras, control_voz,
                    control_color, control_estilo_video, control_espanol,
                    control_guardados, control_estilo_foto],
            outputs=[estimacion], show_progress="hidden")

    entradas_procesar = [entrada_archivos, control_modelo, control_lado,
                         control_espanol, control_original, control_caras,
                         control_voz, control_color, control_estilo_video,
                         control_guardados, control_estilo_foto]
    salidas_procesar = [galeria, estado_resultados, estado_indice, marco,
                        ficha, reloj, aviso, narracion, sello, marco_video]

    carga_inicial = demo.load(fn=al_abrir, outputs=[entrada_archivos]).then(
        fn=procesar_al_abrir, inputs=entradas_procesar,
        outputs=salidas_procesar, show_progress="hidden")

    boton_procesar.click(
        fn=procesar,
        inputs=entradas_procesar,
        outputs=[galeria, estado_resultados, estado_indice, marco, ficha,
                 reloj, aviso, narracion, sello, marco_video],
        cancels=[carga_inicial],
        show_progress="hidden")
    boton_procesar.click(fn=None, js=ir_a_pestana("Portarretrato"))

    reloj.tick(fn=avanzar,
               inputs=[estado_indice, estado_resultados],
               outputs=[marco, ficha, estado_indice, narracion, reloj,
                        sello, marco_video])

    boton_descargar.click(fn=descargar,
                          inputs=[estado_resultados],
                          outputs=[archivo_descarga])

    boton_completo.click(fn=None, js=PANTALLA_COMPLETA)
    boton_subir.click(fn=None, js=SUBIR_FOTOS)
    boton_como.click(fn=None, js=ir_a_pestana("Cómo funciona"))
    boton_tema.click(fn=None, js=CAMBIAR_TEMA)

if __name__ == "__main__":
    threading.Thread(target=librerias, daemon=True).start()
    demo.launch(**OPCIONES_LANZAMIENTO)
