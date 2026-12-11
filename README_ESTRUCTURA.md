# Estructura de CRNN-CTC

| Ruta | Función |
|---|---|
| `src/dataset.py` | Lee las etiquetas del nombre, omite caracteres enmascarados, preprocesa los recortes y prepara los lotes CTC. |
| `src/model.py` | Define la CNN, la conversión a secuencia, las BiLSTM y el clasificador. |
| `src/utils.py` | Decodifica CTC, comprueba el formato y calcula métricas de reconocimiento. |
| `src/infer.py` | Lee un recorte local o en RAM, carga el checkpoint y devuelve el reconocimiento. |
| `src/cache.py` | Implementa las claves SHA-256, FIFO y LFU. |
| `src/train.py` | Reproduce el entrenamiento con Adam, pérdida CTC y decaimiento coseno. |
| `src/evaluate.py` | Calcula métricas del modelo sobre validación real. |
| `scripts/generate_synthetic.py` | Genera recortes de entrenamiento y un resumen de caracteres. |
| `scripts/benchmark_cache.py` | Compara inferencia directa, FIFO y LFU con uniforme y Zipf en CPU. |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Construyen y ejecutan el mismo benchmark en ARM64. |
| `data/raw/imgs/val/`, `checkpoints/`, `results/` | Guardan la validación, los pesos y los experimentos. |

## Reproducción del modelo

El checkpoint definitivo ya está disponible. Para reproducir el entrenamiento,
coloca los recortes originales en `data/raw/imgs/train/` y las anotaciones
en `data/raw/labels/train/`. Conserva las 491 placas de validación originales.

```bash
python scripts/generate_synthetic.py --count 2000 --seed 42 \
  --out-dir data/synthetic/repro_2000
python src/train.py --device mps --epochs 100 --batch-size 64 --lr 0.001 --seed 42 \
  --synthetic-dir data/synthetic/repro_2000 --synthetic-count 2000 \
  --out checkpoints/crnn_reproduccion_2000.pt
```
