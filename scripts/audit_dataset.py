from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

from src.dataset import ALPHABET, IDX_TO_CHAR, NUM_CLASSES, VALID_EXTS, encode_label, parse_label_from_filename


def auditar_carpeta(carpeta: Path):
    archivos = sorted(p for p in carpeta.iterdir() if p.suffix.lower() in VALID_EXTS)
    prefijos = Counter()
    caracteres = Counter()
    proporciones = defaultdict(list)
    vacias = 0

    for ruta in archivos:
        origen, _, cruda = ruta.stem.partition("-")
        prefijo = origen.partition("_")[2] or "(sin prefijo)"
        prefijos[prefijo] += 1
        caracteres.update(cruda.upper())
        vacias += not parse_label_from_filename(ruta.name)
        if len(proporciones[prefijo]) < 15:
            img = cv2.imread(str(ruta))
            if img is not None:
                h, w = img.shape[:2]
                proporciones[prefijo].append(w / h)

    print(f"\n{carpeta} | Imágenes: {len(archivos)} | Etiquetas vacías: {vacias}")
    for prefijo, cantidad in prefijos.items():
        ratios = proporciones[prefijo]
        promedio = f"{sum(ratios) / len(ratios):.2f}" if ratios else "N/D"
        print(f"  {prefijo} | Cantidad: {cantidad} | Ancho/alto medio (hasta 15): {promedio}")
    print(f"  Frecuencia por carácter: {dict(sorted(caracteres.items()))}")
    print(f"  Caracteres fuera del alfabeto y la máscara: {sorted(set(caracteres) - set(ALPHABET) - {'_'})}")
    for ruta in archivos[:5]:
        etiqueta = parse_label_from_filename(ruta.name)
        indices = encode_label(etiqueta)
        print(f"  {ruta.name} -> {etiqueta} -> {indices} -> {''.join(IDX_TO_CHAR[i] for i in indices)}")


if __name__ == "__main__":
    print(f"Clases CTC: {NUM_CLASSES} (0 = blanco)")
    for split in ("train", "val"):
        auditar_carpeta(ROOT / "data" / "raw" / "imgs" / split)
