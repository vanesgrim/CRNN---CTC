
# CRNN-CTC Sistema de reconocimiento de matrículas vehiculares.

## Instalación

Se utiliza Python 3.12.16.

```bash
python -m pip install -r requirements.txt
```

## Reconocimiento de matrículas

```bash
python src/infer.py --input data/raw/imgs/val/00014_AN-07_6_YR.jpg
```

## Evaluación del modelo

```bash
python src/evaluate.py \
  --weights checkpoints/crnn_synthetic_2000.pt \
  --out-dir results/eval_synthetic_2000
```

## Experimentos de caché

```bash
python scripts/benchmark_cache.py
```

Configuración experimental:

- 100 imágenes y 1,000 solicitudes por prueba.
- 5 repeticiones y semilla 42.
- Distribuciones uniforme y Zipf.
- Políticas FIFO, LFU y referencia sin caché.
- Capacidades de 16 y 32 entradas.
- CPU con un hilo y 10 operaciones de calentamiento.

## Virtualización

La comparación utiliza LFU con capacidad de 32 entradas y distribución Zipf.

### Entorno local

```bash
python scripts/benchmark_cache.py --policies lfu \
  --scenarios zipf --capacities 32 \
  --out-dir results/virtualization/local
```

### Entorno virtualizado

Con Docker Desktop iniciado, ejecutar:

```bash
docker compose build
docker compose run --rm benchmark
```

## Resultados

Los resultados experimentales se almacenan en:

- `results/cache/`: comparación de FIFO y LFU.
- `results/virtualization/local/`: ejecución local.
- `results/virtualization/docker/`: ejecución virtualizada.
- `results/eval_synthetic_2000/`: evaluación del modelo.

Cada benchmark genera archivos CSV con las mediciones y gráficas de la
tasa de aciertos, tiempos y ocupación de la caché.

## Estructura del proyecto

Consultar [README_ESTRUCTURA.md](README_ESTRUCTURA.md).
