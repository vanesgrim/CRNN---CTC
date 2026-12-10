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
