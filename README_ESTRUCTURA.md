# Estructura de CRNN-CTC

El proyecto recibe un recorte de una matrícula y devuelve el texto, una
estimación de confianza y el resultado de una comprobación opcional de formato.

| Ubicación | Función |
|---|---|
| `src/dataset.py` | Lee las etiquetas de los nombres, prepara las imágenes y arma los lotes CTC. |
| `src/model.py` | Define la CNN tipo VGG, la conversión a secuencia, las dos BiLSTM y el clasificador. |
| `src/train.py` | Entrena con recortes reales y, opcionalmente, sintéticos. Usa Adam y decaimiento coseno. Guarda el checkpoint de mayor exactitud por placa, con desempate por menor CER. |
| `src/utils.py` | Decodifica CTC, valida el formato y calcula exactitud y CER. |
| `src/infer.py` | Carga los pesos y reconoce imágenes desde RAM, disco, URL, Kax SHM o Kax Cloud. |
| `src/evaluate.py` | Evalúa un checkpoint y escribe predicciones, métricas y errores por tipo. |
| `src/cache.py` | Implementa FIFO y LFU en RAM y mide las operaciones de la caché. |
| `scripts/benchmark_cache.py` | Compara cachés en CPU y guarda CSV y gráficas de aciertos, tiempos y ocupación. |
| `scripts/generate_synthetic.py` | Genera placas etiquetadas, una cuadrícula opcional y frecuencias de caracteres. |
| `scripts/audit_dataset.py` | Diagnóstico de las etiquetas, caracteres y proporciones. Lee los recortes existentes. |
| `scripts/preview_augmentations.py` | Genera una vista de los aumentos en `data/processed/debug/aumentos/`. |
| `scripts/check_overfitting.py` | Diagnóstico de aprendizaje en un lote fijo. |
| `scripts/check_inference_sources.py` | Compara disco, Kax SHM y HTTP local. |
| `scripts/test_kax_cloud.py` | Prueba una subida, descarga, inferencia y limpieza en Kax Cloud. |
| `scripts/benchmark_memory.py` | Compara RAM, disco, Kax SHM y Cloud e incluye buffering. |
| `scripts/benchmark_streaming.py` | Mide streaming con bloques reutilizables en RAM y SHM y reciclaje de cuota en Kax Cloud. |
| `tests/test_cache.py`, `tests/test_model.py` | Comprueban caché, escenarios, geometría, salida del modelo y alineación CTC. |
| `data/raw/`, `checkpoints/`, `results/` | Contienen, respectivamente, el dataset local, los pesos locales y los resultados. |

## Dataset y ocho pasos del PDF

Coloca los recortes UC3M-LP en `data/raw/imgs/train/` y `data/raw/imgs/val/`.
Conserva sus nombres y su partición original. El texto tras el primer guion
es la etiqueta y se omiten los guiones bajos que representan caracteres difuminados.
Los archivos de anotaciones del dataset pueden servir para preparar los recortes
desde las escenas originales.

1. La entrada es una placa ya localizada y preferentemente rectificada. La detección y la rectificación de la escena ocurren antes del OCR.
2. Se convierte a gris y se normaliza a `[-1, 1]` en un lienzo de 32 × 128. Si el ancho dividido entre la altura es menor que 1.6, se concatenan la mitad superior y la inferior. Los checkpoints nuevos usan escalado proporcional con relleno lateral o vertical según el recorte.
3. La CNN reduce la altura a 1. El modelo utiliza BatchNorm en todos los bloques, una variante del esquema del PDF.
4. Cada columna del mapa se convierte en uno de los 32 vectores de 512 componentes.
5. Dos capas BiLSTM, con 256 unidades por dirección, procesan la secuencia.
6. Una capa lineal da 37 logits por paso. CTC recibe log-probabilidades de forma `(T, N, C)`; la decodificación usa softmax.
7. El decodificador voraz colapsa repeticiones y quita el blanco, que es la clase 0. Dos caracteres iguales seguidos necesitan un blanco intermedio.
8. El postprocesamiento limpia el texto y puede comprobarlo con una expresión regular. La confianza es el producto de los máximos no blancos, un indicador heurístico que depende de la longitud del camino.

## Entrenar y usar

Los archivos de `src/` son el núcleo del modelo. Los diagnósticos y
experimentos de `scripts/` son opcionales para entrenar y reconocer placas.

PyTorch ejecuta la red, OpenCV y NumPy procesan imágenes, Requests abre URLs,
Kax conecta SHM y Cloud, y Matplotlib genera las gráficas.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/train.py --device mps --epochs 100 --batch-size 64 --out checkpoints/crnn_candidato_100.pt
python src/evaluate.py --weights checkpoints/crnn_best.pt --out-dir results/eval_anterior
python src/evaluate.py --weights checkpoints/crnn_candidato_100.pt --out-dir results/eval_candidato_100
python src/infer.py --source disk --input data/raw/imgs/val/00014_AN-07_6_YR.jpg --weights checkpoints/crnn_candidato_100.pt
```

La CLI de entrenamiento usa 50 épocas por defecto. El comando de 100 épocas
prueba el extremo superior del rango del PDF con los mismos lotes y particiones.
Usa rutas de salida nuevas para cada evaluación. Los pesos antiguos activan
automáticamente su preprocesamiento original. Los nuevos guardan su modo junto
con el estado del modelo. En entrenamiento se aplica como máximo un aumento por
imagen y se excluye el borrado aleatorio para reducir la oclusión de caracteres etiquetados.

## FIFO, LFU y experimentos

`PlateRecognizer(cache_policy="fifo", cache_capacity=16)` activa FIFO.
`"lfu"` descarta la entrada menos visitada y desempata por antigüedad.
`"none"` es el valor predeterminado. Una instancia se reutiliza para varias
solicitudes y se crea otra al cambiar de pesos. Las claves SHA-256 incluyen los
píxeles, forma, tipo y opciones del reconocimiento. Los accesos están protegidos
por un bloqueo y la caché se vacía entre pruebas.

```bash
python scripts/benchmark_cache.py --capacities 16 32
python scripts/benchmark_cache.py --scenarios zipf --capacities 16 32
```

El primer comando compara peticiones únicas, uniformes, frecuentes (80/20) y
cíclicas. Las peticiones únicas se limitan a las imágenes distintas disponibles.
El segundo reproduce la distribución Zipf. Cada política recibe la misma
secuencia precargada y empieza a medir después del calentamiento. El benchmark
comprueba la equivalencia de las predicciones y guarda los nuevos resultados
bajo `results/cache/`. `ocupacion.csv` registra la capacidad usada desde la
solicitud cero. `mediciones.csv` y `resumen.csv` contienen los aciertos, fallos,
tasa de aciertos y tiempos medios de lectura, escritura, hit y miss. Se conservan
los experimentos y resultados anteriores.

## Diagnósticos y experimentos de memoria

```bash
python scripts/audit_dataset.py
python scripts/preview_augmentations.py
python scripts/check_overfitting.py
python scripts/check_inference_sources.py
python scripts/test_kax_cloud.py
python scripts/benchmark_memory.py --out results/memoria_nueva.json
python scripts/benchmark_streaming.py --skip-cloud --out results/streaming_nuevo.json
```

Los modos de nube usan `KAX_REGISTRY_URL`, `KAX_STORAGE_URL`, `KAX_BROKER`
y, si aplica, `KAX_PORT`. Guarda cada corrida en una ruta de salida nueva.
El [README principal](README.md) incluye los parámetros de los experimentos originales.

## Hallazgos de la revisión

- Se leyeron 2,056 imágenes de entrenamiento y 491 de validación. No se encontraron píxeles idénticos ni identificadores iniciales compartidos entre carpetas. Hubo 113 textos visibles comunes. Las máscaras hacen que un mismo texto visible pueda corresponder a placas físicas distintas.
- Todas las etiquetas contienen máscaras y, al omitirlas, quedan entre 5 y 6 caracteres. Hay 634 etiquetas de entrenamiento y 169 de validación con caracteres consecutivos iguales. En entrenamiento aparecen 1 `I`, 4 `U` y 8 `O`, frente a 627 `2`. Esto limita la evidencia para los caracteres raros.
- Una muestra visual mostró reflejos, inclinación residual y desenfoque. El umbral de aspecto detecta 92 recortes estrechos en entrenamiento y 31 en validación. Algunos estrechos tienen un solo renglón real. La proporción y los aumentos se corrigieron primero para probar su efecto con el mismo dataset y arquitectura.
- La evaluación de referencia en CPU quedó en 74.13 % (364/491) y 10.29 % de CER. La exactitud fue 22.58 % en los 31 recortes estrechos y 77.61 % en los restantes.
- El informe anterior de `results/eval_summary.json` registra 76.37 % de exactitud y 9.85 % de CER. Los recortes clasificados como dos renglones obtuvieron 29.03 %, frente a 79.57 % en los restantes. Esa evaluación del checkpoint y la exactitud final de 73.5 % reportada durante el entrenamiento corresponden a mediciones distintas.
- Una predicción con un solo error cuenta como placa incorrecta. Un CER menor puede coexistir con una exactitud por placa inferior. El blanco puede dominar al principio del entrenamiento y un carácter doble puede perderse si el camino voraz omite el blanco intermedio. La brecha entre las pérdidas de entrenamiento y validación sugiere riesgo de sobreajuste. Estas hipótesis se deben contrastar con el entrenamiento nuevo.


## Datos sintéticos

`scripts/generate_synthetic.py` toma las frecuencias y formatos de los recortes
reales de entrenamiento. Dibuja placas con OpenCV, da más oportunidades a
letras escasas dentro de formatos observados y mantiene las máscaras
`_` fuera de la etiqueta. Guarda los datos y `distribucion.csv` en
`data/synthetic/<cantidad>/`, una carpeta local ignorada por Git.

```bash
python scripts/generate_synthetic.py --count 500 --seed 42 --preview data/synthetic/vista_500.png
python src/train.py --device mps --epochs 100 --synthetic-dir data/synthetic/500   --synthetic-count 500 --out checkpoints/crnn_synthetic_500.pt
python src/evaluate.py --weights checkpoints/crnn_synthetic_500.pt --out-dir results/eval_synthetic_500
```

El entrenamiento agrega las placas sintéticas al conjunto real y utiliza el
mismo lector de imágenes y etiquetas. Se mantienen las 491 placas reales de
validación. El [README principal](README.md#comparación-en-mps) contiene los
comandos para comparar los cuatro tamaños de entrenamiento.

## Docker para el experimento LFU

| Archivo | Función |
|---|---|
| `Dockerfile` | Instala Python y las dependencias, y ejecuta el benchmark existente en CPU. |
| `docker-compose.yml` | Define un servicio ARM64 y monta validación, pesos y resultados. |
| `.dockerignore` | Limita el contexto de construcción al código necesario y a `requirements.txt`. |

`benchmark_cache.py --policies lfu` selecciona LFU. El
[README principal](README.md#lfu-en-macos-y-docker) muestra cómo usar los mismos
parámetros y checkpoint en ambos entornos. Los resultados se guardan por
separado en `results/virtualization/`.
