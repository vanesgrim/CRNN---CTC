# CRNN-CTC · Caché de reconocimiento de matrículas

El proyecto mide el efecto de una caché en RAM sobre el reconocimiento de
matrículas. Compara FIFO y LFU con la inferencia directa, bajo acceso uniforme
y Zipf. También permite comparar la misma corrida LFU en macOS y Docker ARM64.

## Flujo

```mermaid
flowchart TD
    A[Recorte local] --> B[Imagen BGR en RAM]
    B --> C{¿Caché habilitada?}
    C -->|Sí| D[Calcular SHA-256 y consultar]
    C -->|No| E[Preprocesar y ejecutar CRNN-CTC]
    D -->|Hit| G[Devolver resultado]
    D -->|Miss| E
    E --> F{¿Debemos guardar el resultado?}
    F -->|Sí| H[Insertar y reemplazar si está llena]
    H --> G
    F -->|No| G
    G --> I[Registrar métricas en el benchmark]
```

OpenCV carga el recorte en una matriz NumPy. El preprocesamiento usa gris,
proporción conservada, relleno y normalización a `[-1, 1]` en un lienzo de
32 × 128 píxeles. Detecta recortes estrechos por proporción y concatena sus
renglones. La CNN tipo VGG produce una secuencia de 32 pasos con 512
características. Dos BiLSTM de 256 unidades por dirección y una capa lineal
producen 37 logits por paso. La decodificación voraz CTC colapsa repeticiones,
elimina el blanco y comprueba el formato si se solicita.

## Caché y carga experimental

Cada reconocedor tiene un `dict` ordenado por inserción. La clave SHA-256
incluye los píxeles, forma, tipo de dato, patrón de formato y opciones de
preprocesamiento. Cada entrada contiene el resultado del reconocimiento y
un contador que empieza en 1. Un hit devuelve una copia del resultado. La
latencia se calcula para cada solicitud y queda fuera del resultado guardado.

- **FIFO** elimina la entrada más antigua. Un hit deja el orden intacto.
- **LFU** incrementa la frecuencia en cada hit. Al llenar la caché, recorre el
  diccionario y elimina la frecuencia mínima. El orden de inserción resuelve
  empates a favor de expulsar la entrada más antigua.
- Un bloqueo cubre consulta, cálculo e inserción, incluidos los contadores.
  Evita cómputos duplicados ante solicitudes concurrentes.
- El hash cuesta **O(B)** para una imagen de B bytes. Buscar, actualizar e
  insertar en el diccionario cuestan **O(1)** esperado o amortizado. FIFO
  toma la primera clave de un iterador nuevo. En CPython, ese iterador puede
  saltar posiciones borradas, así que la selección puede ser **O(C)** en el
  peor caso práctico. LFU recorre **O(C)** entradas al reemplazar, con capacidad C.
  La caché conserva **O(C)** entradas. El modo directo omite hash y consulta.

En **uniforme**, cada imagen tiene probabilidad `1/N`. En **Zipf**, la imagen
de rango `i` tiene peso `1/i^s`, dividido por la suma de los pesos. El
experimento fija `s = 1.0`. Ambos muestrean con reemplazo. La semilla
reproduce las imágenes seleccionadas y la secuencia. Cada configuración
precarga los mismos recortes y empieza con la caché vacía tras el calentamiento.

## Instalación y uso

Usa Python 3.12.16 para igualar la versión del contenedor. Para comparar
tiempos, iguala también las versiones principales de las dependencias.

```bash
python -m pip install -r requirements.txt torch==2.15.0 opencv-python==5.1.0.95 \
  numpy==2.5.5 matplotlib==3.11.2

python src/infer.py --input data/raw/imgs/val/00014_AN-07_6_YR.jpg
python src/evaluate.py --weights checkpoints/crnn_synthetic_2000.pt \
  --out-dir results/eval_synthetic_2000_repeticion
python scripts/benchmark_cache.py
```

El benchmark usa en CPU el checkpoint `crnn_synthetic_2000.pt`, 100 imágenes
reales, 1,000 solicitudes por repetición, cinco repeticiones, calentamiento de
10, semilla 42 y un hilo. Compara FIFO y LFU con capacidades de 16 y 32, y
mide la referencia directa una vez por repetición y distribución.

Cada corrida crea una carpeta fechada. `config.json` registra la selección y
secuencias. `mediciones.csv` contiene las repeticiones y `resumen.csv` sus
promedios. Los tiempos están en ms. Se registran hits, misses, tasa de
aciertos, lectura de la tabla, escritura con reemplazo si corresponde, tiempo
total de un hit y tiempo total de un miss. En la referencia directa, las
métricas de caché quedan vacías y `miss_ms` contiene únicamente el tiempo
medio de la solicitud directa. `ocupacion.csv` registra las entradas usadas
tras cada solicitud. Las tres gráficas muestran tasa de aciertos, tiempos y
ocupación.

## macOS frente a Docker

Esta comparación usa **LFU 32 y Zipf** con el mismo checkpoint y parámetros.
Compose define un servicio Linux ARM64, con imágenes y pesos montados en
solo lectura y la carpeta de resultados con escritura. La imagen contiene
el código y las dependencias. Docker instala la variante CPU de PyTorch
2.15.0 desde su índice oficial.

```bash
export CHECKPOINT=crnn_synthetic_2000.pt
python -B scripts/benchmark_cache.py --policies lfu --scenarios zipf \
  --capacities 32 --images 100 --requests 1000 --repeats 5 --warmup 10 \
  --seed 42 --threads 1 --weights "checkpoints/$CHECKPOINT" \
  --out-dir results/virtualization/local

docker compose build
shasum -a 256 "checkpoints/$CHECKPOINT"
docker compose run --rm --entrypoint sha256sum benchmark "checkpoints/$CHECKPOINT"
docker compose run --rm benchmark
```

Para seleccionar uniforme con la misma imagen Docker:

```bash
docker compose run --rm benchmark --scenarios uniforme \
  --weights "checkpoints/$CHECKPOINT" --out-dir results/virtualization/docker
```

Comprueba que coincidan los hashes, `paths` y `sequences` de `config.json`,
los hits, misses y hit rate de `mediciones.csv`, y `ocupacion.csv`. Después
compara tiempos en `resumen.csv`. Registra CPU, RAM, arquitectura y versiones.
Las diferencias observadas incluyen la VM y las bibliotecas nativas de cada
sistema. Los tiempos tan cortos de consulta pueden variar entre repeticiones.

Los resultados quedan en `results/cache/` y `results/virtualization/{local,docker}/`.
La evaluación conservada está en `results/eval_synthetic_2000/` (**83.10 %**
de exactitud y **7.65 %** de CER). El montaje persiste tras `docker compose down`.
La [guía de estructura](README_ESTRUCTURA.md) describe los módulos y la
reproducción del entrenamiento.
