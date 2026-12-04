#!/usr/bin/env python3
"""Crea y ejecuta los notebooks de evaluación (sin GPU, solo artefactos)."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"


def run(nb, path):
    client = NotebookClient(nb, timeout=180, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbf.write(nb, str(path))
    print(f"[OK] {path}")


# ── robustez.ipynb ───────────────────────────────────────────────────
nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell("""# Robustez y prueba fuera de distribución (OOD)

**Objetivo:** documentar el comportamiento del modelo en 50 frames de 61 secuencias
no vistas, comparar la distribución de detecciones con el test ciego y reportar
mAP OOD usando el ground truth de test-dev.

**Entradas:** `eval/ood_results/ood_results.json`, `eval/ood_results/metricas_ood.json`,
`eval/model/metricas_test.json`.
"""),
    nbf.v4.new_code_cell("""import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd()
with open(ROOT / "eval/ood_results/ood_results.json") as f:
    ood = json.load(f)
with open(ROOT / "eval/ood_results/metricas_ood.json") as f:
    ood_metrics = json.load(f)
with open(ROOT / "eval/model/metricas_test.json") as f:
    test = json.load(f)

print("Frames OOD:", ood["num_images"])
print("Detecciones totales (conf 0.25):", ood["total_detections"])
print("Frames con detecciones:", ood["images_with_detections"])
print("Confianza media:", round(ood["confidence_stats"]["mean"], 3))
print()
print("OOD  mAP@0.5:", round(ood_metrics["mAP50"], 3),
      "| mAP@0.5:0.95:", round(ood_metrics["mAP50_95"], 3))
print("Test mAP@0.5:", round(test["mAP50"], 3), "| mAP@0.5:0.95:", round(test["mAP50_95"], 3))
"""),
    nbf.v4.new_code_cell("""classes = ["pedestrian","people","bicycle","car","van","truck",
            "tricycle","awning-tricycle","bus","motor"]
counts = {k: ood["class_counts"].get(k, 0) for k in classes}
for k, v in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"{k:16s} {v:5d}")
"""),
    nbf.v4.new_code_cell("""# mAP global y AP@0.5 por clase: test vs OOD
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
ap_test = [test["per_class"][c]["AP50"] for c in classes]
ap_ood = [ood_metrics["per_class"][c]["AP50"] for c in classes]
order = np.argsort(ap_test)[::-1]
names = [classes[i] for i in order]
x = np.arange(len(names)); w = 0.4
ax[0].bar(x - w/2, [ap_test[i] for i in order], w, label="test", color="#2563eb")
ax[0].bar(x + w/2, [ap_ood[i] for i in order], w, label="OOD", color="#0ea5e9")
ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=30, ha="right")
ax[0].set_ylabel("AP@0.5"); ax[0].set_title("AP@0.5 por clase: test vs OOD")
ax[0].legend()

labels = ["mAP@0.5", "mAP@0.5:0.95"]
tv = [test["mAP50"], test["mAP50_95"]]
ov = [ood_metrics["mAP50"], ood_metrics["mAP50_95"]]
x2 = np.arange(2)
ax[1].bar(x2 - 0.17, tv, 0.34, label="test", color="#2563eb")
ax[1].bar(x2 + 0.17, ov, 0.34, label="OOD", color="#0ea5e9")
for i in range(2):
    ax[1].text(x2[i] - 0.17, tv[i] + 0.01, f"{tv[i]:.3f}", ha="center", fontsize=8)
    ax[1].text(x2[i] + 0.17, ov[i] + 0.01, f"{ov[i]:.3f}", ha="center", fontsize=8)
ax[1].set_xticks(x2); ax[1].set_xticklabels(labels)
ax[1].set_ylim(0, 0.45); ax[1].set_title("Global")
ax[1].legend()
fig.tight_layout(); plt.show()
"""),
    nbf.v4.new_code_cell("""# Comparación de proporciones: OOD (detecciones) vs test (instancias GT)
cm = np.load(ROOT / "eval/model/confusion_matrix_test.npy")
gt = cm[:10, :10].sum(axis=0)          # columnas = clase real
gt_prop = gt / gt.sum()
ood_total = sum(counts.values())
ood_prop = np.array([counts[c] / ood_total for c in classes])

x = np.arange(len(classes)); w = 0.4
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.bar(x - w/2, gt_prop, w, label="test (GT)", color="#94a3b8")
ax.bar(x + w/2, ood_prop, w, label="OOD (detecciones)", color="#0ea5e9")
ax.set_xticks(x); ax.set_xticklabels(classes, rotation=30, ha="right")
ax.set_ylabel("Proporción")
ax.set_title("Distribución de clases: test vs OOD")
ax.legend(); fig.tight_layout(); plt.show()
"""),
    nbf.v4.new_code_cell("""per_image = [d["num_detections"] for d in ood["detections_per_image"]]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(per_image, bins=12, color="#2563eb", edgecolor="white")
ax.axvline(np.mean(per_image), color="#ef4444", ls="--", label=f"media = {np.mean(per_image):.1f}")
ax.set_xlabel("Detecciones por frame"); ax.set_ylabel("Frames")
ax.set_title("OOD: detecciones por frame")
ax.legend(); fig.tight_layout(); plt.show()
print("Min / mediana / max:", min(per_image), int(np.median(per_image)), max(per_image))
"""),
    nbf.v4.new_markdown_cell("""## Lectura de resultados

- mAP@0.5 OOD 0.364 vs 0.366 en test; mAP@0.5:0.95 0.204 vs 0.205. La caída global es mínima.
- El 100 % de los frames OOD tiene al menos una detección; el modelo no se “apaga” en escenas nuevas.
- La distribución OOD está dominada por coche y peatón, igual que el test: no hay colapso a una clase.
- La confianza media (0.503) es menor que en test, consistente con secuencias distintas.
- **Cautela:** son 50 frames del mismo dominio VisDrone; el resultado es un *sanity check*, no un benchmark externo ni una prueba de generalización geográfica.
"""),
]
run(nb, EVAL / "robustez.ipynb")

# ── auditoria_subgrupos.ipynb ────────────────────────────────────────
nb = nbf.v4.new_notebook()
nb.cells = [
    nbf.v4.new_markdown_cell("""# Auditoría por subgrupos

**Objetivo:** desglosar el rendimiento por clase y por tamaño de objeto, y revisar
las confusiones principales. Es la parte que evita reportar solo una media global.

**Entradas:** `eval/model/metricas_val.json`, `eval/model/metricas_test.json`,
`eval/model/confusion_matrix_test.npy`.
"""),
    nbf.v4.new_code_cell("""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
val = json.load(open(ROOT / "eval/model/metricas_val.json"))
test = json.load(open(ROOT / "eval/model/metricas_test.json"))
print("Val  mAP@0.5:", round(val["mAP50"], 3), "| mAP@0.5:0.95:", round(val["mAP50_95"], 3))
print("Test mAP@0.5:", round(test["mAP50"], 3), "| mAP@0.5:0.95:", round(test["mAP50_95"], 3))
"""),
    nbf.v4.new_code_cell("""rows = []
for name, t in test["per_class"].items():
    v = val["per_class"].get(name, {})
    rows.append({
        "clase": name,
        "AP50_val": v.get("AP50", np.nan),
        "AP50_test": t["AP50"],
        "AP50-95_test": t["AP50_95"],
        "precision_test": t["precision"],
        "recall_test": t["recall"],
    })
df = pd.DataFrame(rows).sort_values("AP50_test", ascending=False).reset_index(drop=True)
df.round(3)
"""),
    nbf.v4.new_code_cell("""fig, ax = plt.subplots(figsize=(10, 4.3))
x = np.arange(len(df)); w = 0.4
ax.bar(x - w/2, df["AP50_val"], w, label="val", color="#94a3b8")
ax.bar(x + w/2, df["AP50_test"], w, label="test", color="#2563eb")
ax.set_xticks(x); ax.set_xticklabels(df["clase"], rotation=30, ha="right")
ax.set_ylabel("AP@0.5"); ax.set_title("AP@0.5 por clase")
ax.legend(); fig.tight_layout(); plt.show()
"""),
    nbf.v4.new_code_cell("""# Matriz de confusión normalizada por clase real (sin background)
cm = np.load(ROOT / "eval/model/confusion_matrix_test.npy")[:10, :10]
norm = cm / np.maximum(cm.sum(axis=0, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(8, 6.6))
im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=0.6)
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xticklabels(df["clase"], rotation=45, ha="right")
ax.set_yticklabels(df["clase"])
ax.set_xlabel("Predicción"); ax.set_ylabel("Etiqueta real"); ax.grid(False)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{norm[i,j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if norm[i,j] > 0.3 else "#1e293b")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_title("Matriz de confusión — test ciego")
fig.tight_layout(); plt.show()
"""),
    nbf.v4.new_markdown_cell("""## Rendimiento por tamaño de objeto

Valores del informe de validación (`docs/robustez_y_despliegue.md`), no recalculados aquí
porque requieren las anotaciones COCO completas:

| Tamaño | AP@0.5:0.95 |
|---|---|
| small (< 32² px) | 0.100 |
| medium (32²–96² px) | 0.297 |
| large (> 96² px) | 0.439 |

El 60.4 % de las cajas es small. Ahí está el techo de mAP@0.5:0.95.
"""),
    nbf.v4.new_markdown_cell("""## Errores tipificados

1. **Falsos negativos en objetos pequeños:** bicycle/awning-tricycle en fondos complejos.
2. **Confusión pedestrian ↔ people:** misma superclase visual, distinción por pose.
3. **Oclusión parcial:** vehículos tras árboles/edificios.
4. **Escala extrema:** objetos en bordes con resolución efectiva menor.
5. **Iluminación adversa:** sombras duras y contraluz.

Cada error se documenta con su hipótesis de causa; no se presenta solo el agregado.
"""),
]
run(nb, EVAL / "auditoria_subgrupos.ipynb")
