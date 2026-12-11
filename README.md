# CRNN-CTC — Guía de Instalación y Ejecución

---

## Requisitos previos

* **Sistema operativo:** Ubuntu 24.04 / Linux
* **Python:** 3.12+
---

## Clonación e instalación

```bash
git clone [https://github.com/vanesgrim/CRNN---CTC.git](https://github.com/vanesgrim/CRNN---CTC.git)
cd CRNN---CTC

python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

---

## Repositorio de imágenes

Descarga el dataset de matrículas recortadas (**UC3M-LP**) y coloca las imágenes respetaando que:

> Si solo vas a correr las pruebas y benchmarks sin reentrenar, basta con tener `checkpoints/crnn_best.pt` y al menos la imagen de referencia `data/raw/imgs/val/00014_AN-07_6_YR.jpg`.

---

## Entrenamiento del modelo

Con el entorno virtual activo y el dataset ubicado en `data/raw/`, ejecuta el script

```bash
python src/train.py
```

Al finalizar, los mejores pesos se guardan en `checkpoints/crnn_best.pt`.


```bash
export KAX_REGISTRY_URL="http://<IP_REGISTRY>:<PUERTO>"
export KAX_STORAGE_URL="http://<IP_STORAGE>:<PUERTO>"
export KAX_BROKER="<IP_BROKER>"
export KAX_PORT="1883"
```

---

## Ejecución de pruebas individuales y benchmarks

### A. Prueba individual de inferencia local
```bash
python src/infer.py --source disk --input data/raw/imgs/val/00014_AN-07_6_YR.jpg --weights checkpoints/crnn_best.pt
```

### B. Diagnóstico de fuentes y prueba de Kax Cloud

```bash
python scripts/check_inference_sources.py
```

El diagnóstico utiliza disco, Kax SHM y un servidor HTTP local. La prueba de
Kax Cloud requiere los servicios configurados con las variables `KAX_*`.
```bash
python scripts/test_kax_cloud.py
```

### C. Benchmark de jerarquía de memoria (12 KB a 10 MB) y *buffering* ($B = 2, 8, 32$)
```bash
python scripts/benchmark_memory.py \
  --sizes-kb 12 1024 5120 10240 \
  --runs 20 \
  --cloud-runs 5 \
  --buffer-items 100 \
  --out results/benchmark_memoria_buffer_nuevo.json
```


### D. Prueba de *streaming* local de 3 GB con *buffer pool* reutilizable (2 MB y 4 MB)
```bash
python scripts/benchmark_streaming.py \
  --total-gb 3.0 \
  --block-sizes-mb 2 4 \
  --pool-slots 2 8 \
  --pause-every 25 --pause-ms 80 \
  --skip-cloud \
  --out results/benchmark_3gb_pool_intermitente_nuevo.json
```

### Prueba de reciclaje de cuota en `kax` Cloud 
```bash
python scripts/benchmark_streaming.py \
  --total-gb 0.01 --block-sizes-mb 2 --pool-slots 2 \
  --cloud-block-kb 980 --cloud-cycles 12 \
  --out results/benchmark_cloud_reciclaje_nuevo.json
```

---


Las nuevas corridas producen JSON en `results/`. Los resultados históricos están en:

* `results/benchmark_memoria_buffer.json`
* `results/benchmark_3gb_pool_intermitente.json`
* `results/benchmark_cloud_reciclaje.json`

## Caché de resultados de reconocimiento

`PlateRecognizer` guarda en RAM los resultados del reconocimiento durante la vida de la instancia.
La clave SHA-256 incluye los píxeles BGR, las dimensiones, el tipo de dato, la expresión regular
y la opción de placa de dos líneas. Cada reconocedor trabaja con su propio modelo y caché.

- `none` (predeterminada) ejecuta el modelo en cada solicitud y omite el cálculo de la clave.
- `fifo` elimina la entrada que se insertó primero cuando se agota la capacidad.
- `lfu` elimina la entrada con menos accesos desde su inserción. En un empate, elimina la primera en llegar.

```python
recognizer = PlateRecognizer(cache_policy="lfu", cache_capacity=32)
# Reutiliza la misma instancia para procesar varias imágenes.
result = recognizer.predict_from_bgr(image)
print(recognizer.cache.stats(include_frequencies=True))
recognizer.cache.reset()
```

La CLI de inferencia admite `--cache-policy` y `--cache-capacity`. Una invocación que procesa una
sola imagen siempre empieza con la caché vacía. Los accesos con caché se serializan durante la
consulta y, si hace falta, durante la inferencia. Así dos hilos que piden la misma entrada no
ejecutan el modelo dos veces mientras esa entrada siga en caché. LFU examina las entradas al
reemplazar, en orden de llegada.

### Benchmark de caché

La [guía de estructura](README_ESTRUCTURA.md) explica el entrenamiento y los cuatro escenarios del benchmark actual. El comando de esta sección reproduce la prueba Zipf.

Desde la raíz del repositorio, con las dependencias instaladas, ejecuta:

```bash
python -m unittest discover -s tests -v
python scripts/benchmark_cache.py --scenarios zipf --capacities 16 32
```

Se usan los pesos `checkpoints/crnn_best.pt` y las imágenes de validación de
`data/raw/imgs/val`. Puedes indicar otras rutas con `--weights` y `--val-dir`.
Por defecto se hacen cinco repeticiones con 100 imágenes y 1,000 solicitudes.
La secuencia se genera con una distribución Zipf truncada de exponente 1.
La probabilidad de solicitar una imagen es proporcional a `1/rango` y la
semilla fija permite reutilizar la misma secuencia en todas las pruebas.
Cada prueba precarga las imágenes en RAM, calienta el modelo y empieza
a medir con la caché vacía.

Los CSV `mediciones.csv` y `resumen.csv` y las gráficas se guardan en una carpeta
nueva bajo `results/cache/`. El resumen promedia las repeticiones. Se registran
únicamente estas métricas:

- **Hits** y **Miss** son los números de aciertos y fallos.
- **Hit Rate** es `Hits / (Hits + Miss)`, en escala de 0 a 1.
- **Tiempo de escritura** es el promedio en ms por inserción en RAM, con el reemplazo si corresponde.
- **Tiempo de lectura** es el promedio en ms de todas las búsquedas en la tabla de caché, incluidas las que fallan.
- **Tiempo en hit** y **tiempo en miss** son los promedios en ms de la solicitud completa. Incluyen el cálculo de la clave cuando se usa caché y la inferencia cuando hay un fallo.

En la referencia sin caché, cada solicitud se contabiliza como miss. Los tiempos de
lectura, escritura y hit se dejan vacíos cuando no hubo operaciones correspondientes.

## Entrenamiento con placas sintéticas

El generador aprende los formatos en los 2,056 recortes reales de entrenamiento
de UC3M-LP. Las placas modernas conservan sus posiciones de dígitos y letras.
En las provinciales se mantienen los bloques de letras observados y se varían
los dígitos. Los guiones bajos se dibujan como máscaras grises y se omiten de
la etiqueta, igual que en los datos reales.

El muestreo reserva aproximadamente el 6 % para letras con menos de 25
apariciones en entrenamiento y con un formato válido observado y una parte para repeticiones compatibles. Las placas
de dos renglones se basan en recortes estrechos con dos filas respaldadas por
las anotaciones. OpenCV dibuja los caracteres con Hershey Simplex, una
aproximación a la tipografía estrecha del dataset. Cada imagen recibe como
máximo una transformación geométrica y un efecto de imagen durante la generación.

```bash
python scripts/generate_synthetic.py --count 500 --seed 42 --preview data/synthetic/vista_500.png
python scripts/generate_synthetic.py --count 1000 --seed 42
python scripts/generate_synthetic.py --count 2000 --seed 42
```

Cada corrida escribe una carpeta nueva bajo `data/synthetic/` y un
`distribucion.csv` con las frecuencias reales, sintéticas y combinadas de los
36 caracteres. Con la misma semilla, los primeros recortes de los conjuntos
grandes coinciden con los de los conjuntos pequeños. `--out-dir` permite
elegir un destino nuevo. La cuadrícula PNG va fuera de la carpeta de recortes
para que el cargador no la cuente como placa.

### Comparación en MPS

Todos los entrenamientos comienzan desde cero con la misma semilla, 100 épocas,
lotes de 64 y LR inicial de 0.001. La validación conserva las 491 placas reales.
Sin `--synthetic-dir`, se usan únicamente imágenes reales. Con esa opción,
`--synthetic-count` selecciona los primeros recortes generados en orden de índice.
Se mantienen la arquitectura, el criterio de checkpoint y los aumentos del
entrenamiento para ambos orígenes.

```bash
mkdir -p results/synthetic_comparison
python -u src/train.py --device mps --epochs 100 --batch-size 64 --lr 0.001 --seed 42 \
  --out checkpoints/crnn_real_100.pt | tee results/synthetic_comparison/train_real_100.log

for n in 500 1000 2000; do
  python -u src/train.py --device mps --epochs 100 --batch-size 64 --lr 0.001 --seed 42 \
    --synthetic-dir "data/synthetic/$n" --synthetic-count "$n" \
    --out "checkpoints/crnn_synthetic_$n.pt" | tee "results/synthetic_comparison/train_$n.log"
done

for model in crnn_real_100 crnn_synthetic_500 crnn_synthetic_1000 crnn_synthetic_2000; do
  python src/evaluate.py --weights "checkpoints/$model.pt" \
    --out-dir "results/synthetic_comparison/$model"
done
```

Compara la exactitud por placa, el CER, las ediciones y la latencia en
`eval_summary.json`. `by_character` da el total y el porcentaje de apariciones
correctas según el alineamiento de ediciones. Un valor nulo indica que ese
carácter no aparece en la validación. `by_repeated_reference` separa las placas
con caracteres iguales consecutivos en su etiqueta. `by_plate_layout` usa la
heurística de renglones habitual. Los registros `train_*.log` contienen
TrainLoss y ValLoss. Para interpretar la comparación, las cuatro
configuraciones hacen 33, 40, 48 y 64 actualizaciones por época. Usa el mismo
equipo y dispositivo para comparar latencia y contrasta la evolución de
entrenamiento y validación para examinar la generalización.

## LFU en macOS y Docker

`Dockerfile` prepara Python 3.12.16 en Debian y fija las versiones principales
del benchmark. `docker-compose.yml` ejecuta un servicio Linux ARM64 con
validación y checkpoints de solo lectura y resultados en una carpeta del host.
`.dockerignore` solo permite los archivos de código necesarios y
`requirements.txt`. El entrenamiento se sigue ejecutando en macOS.

Usa Python 3.12.16 en el entorno local. Instala las mismas versiones de las
dependencias principales que usa la imagen. Linux y macOS pueden usar ruedas,
bibliotecas nativas y backends de PyTorch distintos aun con la misma versión.

```bash
python -m pip install -r requirements.txt torch==2.15.0 opencv-python==5.1.0.95 \
  numpy==2.5.5 requests==2.34.2 matplotlib==3.11.2

export CHECKPOINT=crnn_synthetic_2000.pt
python -B scripts/benchmark_cache.py --policies lfu --scenarios frecuente \
  --capacities 32 --images 100 --requests 1000 --repeats 5 --warmup 10 \
  --seed 42 --threads 1 --weights "checkpoints/$CHECKPOINT" \
  --out-dir results/virtualization/local

# Con Docker Desktop abierto
docker compose build
docker compose run --rm benchmark
```

Ambas corridas usan CPU, un hilo de PyTorch y uno de OpenCV, y generan las
mismas métricas y gráficas. El benchmark crea subcarpetas con fecha bajo
`results/virtualization/local/` y `results/virtualization/docker/`.
Cambia `CHECKPOINT` por el nombre de otro archivo en `checkpoints/` antes de
ejecutar ambas corridas.

Comprueba que los SHA-256 coincidan y anota el hardware, las versiones y los
recursos que Docker Desktop asigna a la VM. Usa esos datos para interpretar
las diferencias de tiempo entre macOS y Linux.

```bash
shasum -a 256 "checkpoints/$CHECKPOINT"
docker compose run --rm --entrypoint sha256sum benchmark "checkpoints/$CHECKPOINT"

sw_vers
system_profiler SPHardwareDataType
python --version
python -m pip show torch opencv-python numpy requests matplotlib
docker info --format '{{.OSType}}/{{.Architecture}} | CPU={{.NCPU}} | RAM={{.MemTotal}} bytes'
docker compose run --rm --entrypoint python benchmark --version
docker compose run --rm --entrypoint pip benchmark show torch opencv-python numpy requests matplotlib
```

Selecciona las dos carpetas fechadas de la comparación. Verifica en
`config.json` que `paths`, `sequences`, `warmup`, `threads` y `seed`
coincidan. Comprueba los conteos y la ocupación antes de comparar los cuatro
tiempos de `resumen.csv`.

```bash
local_run=results/virtualization/local/FECHA_LOCAL
docker_run=results/virtualization/docker/FECHA_DOCKER
python -c 'import json, sys; from pathlib import Path; a, b = [json.loads((Path(p) / "config.json").read_text()) for p in sys.argv[1:]]; a.pop("out_dir"); b.pop("out_dir"); assert a == b, "Cambió la configuración o la secuencia"' "$local_run" "$docker_run"
diff -u <(cut -d, -f1-7 "$local_run/mediciones.csv") \
        <(cut -d, -f1-7 "$docker_run/mediciones.csv")
diff -u "$local_run/ocupacion.csv" "$docker_run/ocupacion.csv"
```

Si los conteos difieren, revisa primero los archivos seleccionados, las
secuencias y la decodificación de imágenes. El contenedor se elimina al
terminar con `--rm`. Puedes interrumpirlo con Ctrl+C y retirar recursos de
Compose con `docker compose down`. Los resultados permanecen en el host.
