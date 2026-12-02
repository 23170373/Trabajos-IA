# Tarea 9. Proyecto final: Portarretrato Digital Inteligente con Inteligencia Artificial

**Asignatura:** Inteligencia Artificial  
**Docente:** José Mario Ríos Félix  
**Programa académico:** Ingeniería en Sistemas Computacionales  
**Institución:** Instituto Tecnológico de Culiacán

## Descripción general

El Portarretrato Digital Inteligente con IA es una aplicación web desarrollada en Python con Gradio que permite visualizar, mejorar y transformar fotografías y videos de manera automática. El sistema carga archivos multimedia desde una carpeta local o desde la interfaz y los presenta de forma rotativa, mientras distintos modelos de inteligencia artificial realizan tareas especializadas de superresolución, restauración facial, colorización, descripción de imágenes, detección de objetos, traducción y síntesis de voz.

Las fotografías pueden recuperar claridad visual y recibir colores estimados cuando son monocromáticas. Los videos pueden conservar su apariencia original, mejorar su resolución o adquirir estilos inspirados en la animación japonesa. Además, el sistema genera descripciones en español y puede reproducirlas como narraciones de voz.

Las funciones principales se ejecutan localmente, sin enviar las fotografías a servicios externos. La aplicación puede funcionar sin conexión a internet una vez descargados los modelos y recursos necesarios. Las transformaciones avanzadas basadas en difusión constituyen opciones adicionales y requieren recursos gráficos específicos.

## Integrantes del equipo

- Kitzia Marisol Crespo Hernández
- Emir Gabino Pérez Villarreal
- Oscar Antonio Sánchez Lara
- Jonathan Daniel Valencia

## 1. Problema que aborda y solución propuesta

Las fotografías antiguas o de baja calidad pueden presentar resolución limitada, desenfoque, deterioro visual y ausencia de información de color. También es frecuente que no cuenten con una descripción de las personas, los objetos o el entorno que aparece en ellas. Por su parte, los portarretratos digitales convencionales suelen limitarse a reproducir archivos, sin analizarlos ni mejorarlos.

Este proyecto integra diferentes modelos especializados en un flujo de procesamiento multimedia. En lugar de aplicar una única transformación, cada etapa aporta una función concreta: mejora la resolución, identifica y restaura rostros, incorpora color cuando corresponde, interpreta el contenido visual y produce una descripción que puede traducirse y narrarse.

El procesamiento se realiza de manera incremental: el portarretrato comienza a mostrar el contenido original y actualiza cada elemento conforme se obtiene su resultado. De esta forma, la presentación permanece disponible durante las operaciones de inteligencia artificial.

### Flujo principal de una fotografía

```
Fotografía original
       │
       ├─ Superresolución y mejora visual ─── Real-ESRGAN / Swin2SR
       ├─ Detección de rostros ────────────── YuNet
       ├─ Restauración facial ─────────────── CodeFormer
       ├─ Colorización, si corresponde ────── DDColor
       ├─ Descripción del contenido ───────── Florence-2
       ├─ Detección y conteo de personas ──── RT-DETR
       ├─ Traducción al español ───────────── MarianMT
       └─ Síntesis de voz ─────────────────── MMS-TTS
       │
Fotografía procesada + descripción + narración
       │
Portarretrato con reproducción automática
```

Los videos siguen una ruta de procesamiento propia: se recortan, se ajustan a una resolución manejable y pueden transformarse fotograma por fotograma. Después se incorporan a la misma secuencia de reproducción que las fotografías.

## 2. Modelos de inteligencia artificial utilizados

La aplicación emplea modelos preentrenados para resolver tareas distintas y complementarias. Se distinguen los modelos del procesamiento local de las alternativas avanzadas que necesitan GPU, ya que no todas las opciones tienen los mismos requisitos de ejecución.

### 2.1. Mejora y transformación de imágenes

| Modelo | Repositorio | Función |
|---|---|---|
| Real-ESRGAN | `SceneWorks/real-esrgan-onnx` | Aplica superresolución para aumentar las dimensiones de las fotografías y reconstruir detalles visuales plausibles. |
| Swin2SR | `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr` | Ofrece una alternativa de superresolución que permite comparar resultados con Real-ESRGAN. |
| YuNet | `opencv/face_detection_yunet` | Detecta y localiza los rostros que pueden pasar por la etapa de restauración facial. |
| CodeFormer | `yuvraj108c/codeformer-onnx` | Reconstruye detalles faciales en regiones con desenfoque o degradación. |
| DDColor | `edgetools/ddcolor` | Estima y aplica colores a fotografías en blanco y negro o sepia. |

### 2.2. Análisis visual, traducción y voz

| Modelo | Repositorio | Función |
|---|---|---|
| Florence-2 | `florence-community/Florence-2-base` | Genera descripciones en lenguaje natural a partir del contenido visual. |
| RT-DETR | `PekingU/rtdetr_r50vd` | Detecta objetos y personas; su resultado se utiliza para revisar el conteo mencionado en las descripciones. |
| MarianMT | `Helsinki-NLP/opus-mt-en-es` | Traduce del inglés al español las descripciones generadas. |
| MMS-TTS | `facebook/mms-tts-spa` | Convierte las descripciones en español en audio mediante síntesis de voz. |

### 2.3. Transformación de videos

| Modelo o herramienta | Origen | Función |
|---|---|---|
| AnimeGANv3 | `TachibanaYoshino/AnimeGANv3` | Aplica a cada fotograma estilos visuales inspirados en la animación japonesa, con variantes Hayao y Shinkai. |
| Wan 2.1 VACE | Integración mediante ComfyUI | Permite una transformación estilística avanzada del video, con atención a la coherencia visual entre fotogramas; requiere GPU compatible. |

Opción adicional para fotografías: SDXL con el adaptador LoRA `artificialguybr/StudioGhibli.Redmond-V2`, destinado a generar una reinterpretación visual inspirada en la animación japonesa. Esta opción no forma parte de la ruta básica de restauración y puede requerir una GPU de mayor capacidad.

## 3. Funcionamiento de los componentes

### 3.1. Superresolución y mejora de fotografías

La superresolución es una técnica de visión por computadora que busca generar una imagen de mayor resolución a partir de otra con menos píxeles. Como la imagen original no contiene todos los detalles de la versión ampliada, el modelo estima información visual a partir de patrones aprendidos durante su entrenamiento. Por ello, el resultado puede verse más definido, pero no representa necesariamente una recuperación exacta de todos los detalles originales.

La interfaz dispone de tres opciones:

| Calidad | Modelo | Escala | Características |
|---|---|---|---|
| Nítida | Real-ESRGAN | 4× | Prioriza una mayor resolución y detalle visual; requiere más tiempo de procesamiento. |
| Rápida | Real-ESRGAN | 2× | Reduce el tiempo de ejecución y permite obtener resultados preliminares con mayor rapidez. |
| Suave | Swin2SR | 4× | Ofrece una reconstrucción alternativa, que puede presentar texturas más uniformes. |

Real-ESRGAN utiliza un enfoque de entrenamiento adversarial para favorecer texturas visualmente plausibles. Swin2SR emplea una arquitectura diferente, orientada a la reconstrucción de imágenes. La inclusión de ambos permite comparar el equilibrio entre nitidez aparente, fidelidad visual y tiempo de procesamiento, sin asumir que una opción será superior para todas las fotografías.

### 3.2. Detección y restauración de rostros

Al ampliar fotografías deterioradas, algunos rostros pueden presentar distorsiones en ojos, boca y contornos faciales. Para tratarlos de forma específica, el sistema combina dos modelos:

1. YuNet identifica la ubicación de los rostros y aplica un umbral mínimo de confianza de 0.8. También se omiten regiones faciales menores de 48 píxeles, ya que contienen información insuficiente para una reconstrucción confiable.
2. CodeFormer procesa cada rostro detectado en una región de 512 × 512 píxeles y genera una versión con mayor coherencia facial. Después, esa región se integra de nuevo a la fotografía mediante una máscara de transición suave, que reduce la visibilidad de los bordes del recorte.

**Limitación importante:** la restauración facial genera una reconstrucción aproximada basada en las características disponibles. No puede garantizar la recuperación de la identidad o de los rasgos exactos que tenía el rostro en la fotografía original.

### 3.3. Identificación de imágenes monocromáticas y colorización

Antes de aplicar color, el programa determina si la fotografía es monocromática (por ejemplo, en blanco y negro o sepia). Este paso evita modificar innecesariamente imágenes que ya contienen colores naturales.

Para realizar la clasificación, se utiliza una medida denominada `color_propio`. El algoritmo convierte la imagen al espacio de color CIELAB, agrupa los píxeles en 32 intervalos de luminosidad y mide cuánto varían sus componentes cromáticas dentro de cada grupo. Una fotografía sepia suele mantener un tinte relativamente uniforme para niveles similares de luminosidad; en cambio, una imagen a color puede contener tonalidades diferentes aun cuando las regiones tengan una iluminación parecida.

Según la calibración documentada, se considera candidata a colorización una fotografía cuyo valor de `color_propio` sea inferior a 3.0.

El modelo DDColor recibe una representación de la imagen de 512 × 512 píxeles y predice los componentes cromáticos. Estos se ajustan al tamaño de la fotografía y se combinan con su luminosidad original para conservar, en lo posible, la información estructural ya existente. Después se verifica que el cambio cromático sea apreciable.

**Nota:** los colores resultantes son estimaciones generadas por IA; no necesariamente corresponden a los colores reales de la escena fotografiada.

### 3.4. Descripción automática y verificación del conteo

Florence-2 analiza la fotografía y genera una descripción en inglés, generalmente de dos o tres oraciones, sobre las personas, objetos y elementos visibles. Sin embargo, los modelos de descripción pueden producir cantidades incorrectas o incluir detalles que no aparecen en la imagen.

Para reducir los errores de conteo, RT-DETR detecta personas y objetos mediante un modelo especializado. Cuando se cumplen las condiciones definidas en el programa, su conteo se utiliza para ajustar la cantidad de personas mencionada en la primera oración de Florence-2.

Un ejemplo documentado durante las pruebas fue el siguiente:

| Etapa | Resultado |
|---|---|
| Descripción inicial (Florence-2) | two young girls sitting on the floor in front of a christmas tree |
| Detección (RT-DETR) | Tres personas |
| Descripción ajustada | three young girls sitting on the floor in front of a christmas tree |
| Traducción (MarianMT) | Tres jovencitas sentadas en el suelo frente a un árbol de Navidad. |

Esta corrección depende de la precisión del detector y no garantiza que todos los conteos sean exactos. También se filtran descripciones que se refieren exclusivamente a fechas impresas, marcas de agua u otros textos ajenos al contenido principal de la escena.

Finalmente, MarianMT traduce la descripción al español y MMS-TTS genera una narración de voz. Para mantener una duración equilibrada en el portarretrato, la narración utiliza únicamente las dos primeras oraciones, mientras que la descripción completa permanece disponible en la interfaz.

### 3.5. Procesamiento y estilos de video

La aplicación admite archivos de video y genera clips de hasta 8 segundos, con una frecuencia objetivo de 15 fotogramas por segundo (fps) y un lado máximo de 640 píxeles. Los fotogramas se leen y procesan de manera secuencial, lo que evita almacenar todo el video en memoria.

Las opciones documentadas son:

| Opción | Procesamiento | Tiempo aproximado por clip |
|---|---|---|
| Hayao | AnimeGANv3; estilo inspirado en la animación de Hayao Miyazaki. | 4 minutos |
| Shinkai | AnimeGANv3; estilo inspirado en la animación de Makoto Shinkai. | 4 minutos |
| Ghibli Pro | Wan 2.1 VACE mediante ComfyUI; transformación avanzada del video. | Depende de la GPU |
| Mejorar | Real-ESRGAN 2× aplicado fotograma por fotograma. | 3.5 minutos |
| Original | Conserva la apariencia visual y realiza únicamente el recorte. | 2 segundos |

Con AnimeGANv3, los fotogramas se transforman de forma individual. Este procedimiento puede ocasionar variaciones visuales entre cuadros consecutivos, conocidas como parpadeo temporal. La opción Ghibli Pro busca una mayor coherencia entre fotogramas mediante un procesamiento de video más completo, aunque tampoco garantiza la eliminación absoluta de estas variaciones.

Ghibli Pro necesita ComfyUI y una tarjeta gráfica NVIDIA compatible. Las funciones locales que utilizan CPU pueden ejecutarse sin esa tarjeta. Los resultados previamente procesados se pueden reutilizar desde el almacenamiento del proyecto.

## 4. Decisiones técnicas y optimización

### 4.1. Orden de las etapas de procesamiento

El orden de ejecución se definió para evitar transformaciones innecesarias y mantener la coherencia de los resultados:

- **Superresolución antes de restauración facial:** primero se mejora la imagen general y después se tratan específicamente las regiones faciales que lo requieren.
- **Colorización después de restauración facial:** se incorporan colores estimados sobre una fotografía que ya pasó por las etapas principales de mejora visual.
- **Descripción basada en la imagen sin colorización generada:** Florence-2 analiza una versión que no incorpora los colores añadidos por DDColor. Así se reduce el riesgo de describir como originales colores que fueron estimados por otro modelo.
- **Traducción antes de síntesis de voz:** MMS-TTS recibe el texto final en español, no la descripción inicial en inglés.

### 4.2. Gestión de memoria en equipos de 8 GB de RAM

La aplicación está diseñada para cargar los modelos conforme se necesitan y liberar sus referencias después de cada etapa. Esta estrategia disminuye la cantidad de memoria utilizada simultáneamente y permite trabajar con hardware limitado, aunque el rendimiento depende del tamaño de los archivos y de los recursos disponibles.

En las pruebas documentadas, el consumo máximo del proceso se mantuvo cerca de 2 GB. Una de las optimizaciones importantes consistió en deshabilitar el área de memoria (CPU memory arena) de ONNX Runtime:

```python
def opciones_onnx():
    opciones = onnxruntime.SessionOptions()
    opciones.enable_cpu_mem_arena = False
    return opciones
```

De forma predeterminada, ONNX Runtime puede reservar bloques de memoria para reutilizarlos en inferencias posteriores. Al desactivar esta reserva en los modelos utilizados por el proyecto, se reduce la retención de memoria entre etapas, a cambio de posibles variaciones en el rendimiento.

Según las mediciones registradas, la memoria utilizada durante la colorización pasó de aproximadamente 1.77 GB a 0.29 GB con este ajuste, sin cambios observables en la calidad del resultado.

### 4.3. Procesamiento de imágenes grandes por mosaicos

Cuando se activa la opción Procesar al tamaño original, las fotografías de alta resolución pueden consumir demasiada memoria si se procesan completas. Para evitarlo, el sistema utiliza un procesamiento por mosaicos: divide la imagen en regiones de 512 píxeles e incorpora un solapamiento de 32 píxeles entre regiones vecinas.

El solapamiento proporciona contexto adicional al modelo en los bordes de cada mosaico. Al recomponer la fotografía, las zonas compartidas se combinan mediante una transición ponderada, en lugar de un corte directo. Esto reduce la aparición de líneas visibles entre los fragmentos procesados.

Durante el desarrollo se registró una diferencia de 3.64 niveles entre columnas vecinas en las uniones, frente a 2.29 niveles en otras zonas. Después del ajuste, la diferencia residual se situó alrededor de −4 % respecto a la referencia utilizada, con un incremento aproximado del 21 % en el tiempo de ejecución.

La reducción previa de una fotografía a un tamaño menor se ofrece para disminuir el tiempo y el consumo de recursos, no como una técnica que aumente por sí misma la calidad de la imagen.

### 4.4. Almacenamiento y reutilización de resultados

Los archivos procesados se almacenan en `multimedia/.procesado/`. Cada resultado se identifica a partir del contenido del archivo y la configuración utilizada, lo que permite reconocer si una fotografía o un video ya fue procesado bajo los mismos parámetros.

Si no se detectan cambios, la aplicación recupera el resultado almacenado sin volver a ejecutar los modelos. Si se incorpora un archivo nuevo o se modifica un ajuste, solo se reprocesan los elementos afectados. En las pruebas documentadas, la carga de una colección completa ya procesada tardó aproximadamente un segundo.

Esta carpeta no se publica en el repositorio. Su contenido lo genera la aplicación, pesa cientos de megabytes y pierde validez en cuanto cambia la versión del formato o alguno de los ajustes, de modo que se comparte por separado junto con el material de la demostración.

### 4.5. Compatibilidad con rutas y nombres de archivo

Durante las pruebas en Windows se identificaron dificultades con algunas funciones de lectura y escritura de OpenCV al utilizar rutas que contenían caracteres acentuados. Para mejorar la compatibilidad, se adoptó una lectura basada en bytes con NumPy y decodificación mediante OpenCV, utilizando funciones como `np.fromfile` y `cv2.imdecode`.

Este procedimiento permite manejar archivos ubicados en rutas con caracteres Unicode sin depender exclusivamente de las funciones tradicionales `cv2.imread` y `cv2.imwrite`.

## 5. Rendimiento observado

### 5.1. Equipos utilizados en las pruebas

El proyecto se probó en dos equipos con características distintas, ya que no todas las funciones tienen los mismos requisitos:

| Equipo | RAM | Tarjeta gráfica | Funciones evaluadas |
|---|---|---|---|
| Equipo principal de pruebas | 8 GB | Sin GPU dedicada | Flujo completo de fotografías y videos, salvo las transformaciones basadas en difusión. |
| Equipo con tarjeta gráfica dedicada | 32 GB | 16 GB de memoria de video | Estilo Ghibli Pro mediante Wan 2.1 VACE en ComfyUI, y estilo Ghibli (SDXL) en fotografías. |

Los resultados generados en el equipo con tarjeta gráfica quedaron almacenados en `multimedia/.procesado/`. Gracias a ello, el estilo Ghibli Pro puede mostrarse desde el equipo sin GPU recuperando el resultado guardado, sin volver a ejecutar el modelo.

### 5.2. Tiempos medidos

Las siguientes cifras corresponden al equipo principal de pruebas, con Windows 11, 8 GB de RAM y sin GPU dedicada. Son valores orientativos y pueden variar según el tamaño del archivo, la configuración elegida y la carga del equipo.

| Prueba | Tiempo aproximado |
|---|---|
| Una fotografía en calidad Nítida | 2 a 3 minutos |
| Un video de 8 segundos con estilo anime | 4 minutos |
| Tres fotografías y tres videos, procesados por primera vez | 20 minutos |
| La misma colección, con resultados previamente almacenados | 1 segundo |

Durante la optimización, el tiempo de procesamiento de tres fotografías se redujo de 767 segundos a aproximadamente 400 segundos. Estas mediciones permiten comparar el impacto de las mejoras realizadas sobre la configuración de prueba.

## 6. Requisitos e instalación

### 6.1. Entorno de ejecución

Se requiere Python 3.12 y la instalación de las dependencias especificadas en `requirements.txt`. La aplicación principal puede ejecutarse mediante CPU; las funciones avanzadas basadas en difusión necesitan hardware gráfico compatible.

En la primera ejecución se necesita conexión a internet para obtener los pesos de los modelos y otros recursos, cuya descarga total se estima en aproximadamente 3 GB, según la configuración utilizada. Después de descargarlos, las funciones locales pueden operar sin conexión, siempre que todos los archivos necesarios estén disponibles.

### 6.2. Instalación en Windows

Crear el entorno virtual:

```
py -3.12 -m venv .venv
```

Instalar las dependencias:

```
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Iniciar la aplicación:

```
.\.venv\Scripts\python.exe app.py
```

Al ejecutarse, la aplicación abre su interfaz web y puede cargar automáticamente los archivos disponibles en `multimedia/`, hasta un máximo de cuatro fotografías y tres videos. También permite seleccionar archivos desde el navegador.

### 6.3. Versiones registradas durante las pruebas

| Componente | Versión | Componente | Versión |
|---|---|---|---|
| Python | 3.12.4 | Gradio | 6.31.0 |
| PyTorch | 2.12.0 | Torchvision | 0.27.0 |
| Transformers | 5.12.0 | ONNX Runtime | 1.26.0 |
| OpenCV | 4.13.0.92 | NumPy | 2.3.5 |
| Pillow | 11.3.0 | Hugging Face Hub | 1.19.0 |
| SentencePiece | 0.2.3 | imageio-ffmpeg | 0.8.2 |

Estas versiones se transcriben del registro del proyecto; deben contrastarse con el entorno virtual y el archivo `requirements.txt` antes de publicar la entrega definitiva.

## 7. Controles de la interfaz

| Control | Función |
|---|---|
| Calidad de imagen | Selecciona entre Nítida, Rápida y Suave, según la resolución y el tipo de reconstrucción deseados. |
| Estilo de las fotos | Natural conserva la apariencia de la fotografía restaurada; Ghibli (SDXL) aplica una reinterpretación estilística cuando están disponibles los recursos necesarios. |
| Estilo de los videos | Permite elegir Hayao, Shinkai, Ghibli Pro, Mejorar u Original. |
| Procesar al tamaño original | Conserva las dimensiones de entrada y utiliza mosaicos cuando la imagen requiere procesamiento por regiones. |
| Lado máximo | Limita el tamaño de entrada entre 128 y 448 píxeles; el valor predeterminado es 320. Solo se aplica cuando está desactivado el procesamiento al tamaño original. |
| Reconstruir rostros | Activa o desactiva la detección y restauración facial. |
| Colorear fotos antiguas | Activa la identificación de fotografías monocromáticas y su colorización automática cuando corresponde. |
| Descripción en español | Traduce al español el texto generado por Florence-2; si se desactiva, se conserva la descripción en inglés. |
| Narrar en voz alta | Genera archivos de audio `.wav` a partir de las descripciones. |
| Usar los resultados guardados | Reutiliza archivos ya procesados con la misma configuración. Al desactivarlo, se ejecuta nuevamente el procesamiento. |

## 8. Estructura del proyecto

```
Tarea #9. Proyecto Final - Portarretrato Digital Inteligente con IA/
├── 0_Portarretrato_IA_-_Descripcion_avance_y_tecnologias.txt
├── app.py                      # Aplicación principal e interfaz Gradio
├── requirements.txt            # Dependencias de Python
├── README.md                   # Documentación del proyecto
├── .gitignore                  # Archivos que no se publican
├── workflows/                  # Flujos de ComfyUI para transformaciones avanzadas
├── modelos/                    # Modelos de AnimeGANv3 en formato ONNX
├── multimedia/                 # Fotografías y videos de entrada
│   ├── .procesado/             # Resultados almacenados para su reutilización
│   ├── anteriores/             # Videos de prueba con licencia libre
│   ├── opciones_adicionales/   # Fotografías de reserva para las pruebas
│   └── CREDITOS.txt            # Autoría y licencias del material utilizado
└── salidas/                    # Se crea al ejecutar, con los resultados generados
```

## 9. Uso responsable del material y licencias

Las fotografías personales incluidas en `multimedia/` no deben publicarse en el repositorio. El proyecto contempla reglas en `.gitignore` para excluir los archivos privados; se recomienda verificar el estado del repositorio antes de cada publicación.

Las fotografías de prueba que provienen de descargas sin licencia documentada reciben el mismo tratamiento: permanecen en la computadora para la demostración y quedan excluidas de la publicación, ya que no es posible acreditar su autoría.

Los fragmentos de películas utilizados exclusivamente como material de demostración se consideran contenido protegido por derechos de autor y no se incluyen en el repositorio público. La información de atribución se conserva en `multimedia/CREDITOS.txt`.

Los videos de prueba ubicados en `multimedia/anteriores/` se documentan como materiales con licencias que permiten su reutilización. Cuando corresponde una licencia CC BY-SA, la aplicación muestra los créditos del autor; su redistribución debe respetar todas las condiciones aplicables.

AnimeGANv3 se utiliza en el marco académico y no comercial señalado para el proyecto. Antes de distribuir el software o los modelos, deben revisarse las condiciones de licencia de cada componente y de los materiales empleados.

## 11. Referencias y repositorios

- Real-ESRGAN: https://huggingface.co/SceneWorks/real-esrgan-onnx
- Swin2SR: https://huggingface.co/caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr
- YuNet: https://huggingface.co/opencv/face_detection_yunet
- CodeFormer: https://huggingface.co/yuvraj108c/codeformer-onnx
- DDColor: https://huggingface.co/edgetools/ddcolor
- SDXL Ghibli LoRA: https://huggingface.co/artificialguybr/StudioGhibli.Redmond-V2
- Florence-2: https://huggingface.co/florence-community/Florence-2-base
- RT-DETR: https://huggingface.co/PekingU/rtdetr_r50vd
- MarianMT: https://huggingface.co/Helsinki-NLP/opus-mt-en-es
- MMS-TTS: https://huggingface.co/facebook/mms-tts-spa
- AnimeGANv3: https://github.com/TachibanaYoshino/AnimeGANv3
- ComfyUI: https://github.com/comfyanonymous/ComfyUI
