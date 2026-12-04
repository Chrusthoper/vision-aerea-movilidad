#!/usr/bin/env python3
"""Genera las figuras de la defensa a partir de artefactos reales del proyecto.

Entradas:
  runs/visdrone_yolov8n_full_results.csv
  eval/model/metricas_{val,test}.json
  eval/model/confusion_matrix_{val,test}.npy
  eval/data/class_distribution.json
  eval/ood_results/ood_results.json

Salidas: docs/figuras/*.png
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

CLASSES = ["pedestrian", "people", "bicycle", "car", "van",
           "truck", "tricycle", "awning-tricycle", "bus", "motor"]
COLORS = ["#2563eb", "#38bdf8", "#22c55e", "#f59e0b", "#ef4444",
          "#a855f7", "#14b8a6", "#eab308", "#64748b", "#ec4899"]

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ── 1. Curvas de entrenamiento ────────────────────────────────────────
def fig_training_curves():
    df = pd.read_csv(ROOT / "runs/visdrone_yolov8n_full_results.csv")
    df.columns = [c.strip() for c in df.columns]
    ep = df["epoch"]

    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    a = ax[0, 0]
    a.plot(ep, df["metrics/mAP50(B)"], color="#2563eb", lw=2, label="mAP@0.5")
    a.plot(ep, df["metrics/mAP50-95(B)"], color="#f59e0b", lw=2, label="mAP@0.5:0.95")
    a.set_title("Calidad de detección (validación)")
    a.set_xlabel("Época"); a.set_ylabel("mAP"); a.legend()
    a.annotate(f"{df['metrics/mAP50(B)'].iloc[-1]:.3f}",
               (ep.iloc[-1], df["metrics/mAP50(B)"].iloc[-1]),
               textcoords="offset points", xytext=(-28, 6), color="#2563eb", fontweight="bold")

    a = ax[0, 1]
    a.plot(ep, df["metrics/precision(B)"], color="#22c55e", lw=2, label="Precision")
    a.plot(ep, df["metrics/recall(B)"], color="#ef4444", lw=2, label="Recall")
    a.set_title("Precision / Recall (validación)")
    a.set_xlabel("Época"); a.set_ylabel("Valor"); a.legend()
    a.set_ylim(0, 0.6)

    a = ax[1, 0]
    a.plot(ep, df["train/box_loss"], color="#2563eb", lw=2, label="train box")
    a.plot(ep, df["val/box_loss"], color="#2563eb", lw=1.4, ls="--", label="val box")
    a.plot(ep, df["train/cls_loss"], color="#ef4444", lw=2, label="train cls")
    a.plot(ep, df["val/cls_loss"], color="#ef4444", lw=1.4, ls="--", label="val cls")
    a.set_title("Pérdidas (box / clasificación)")
    a.set_xlabel("Época"); a.set_ylabel("Loss"); a.legend(fontsize=7, ncol=2)
    a.set_ylim(0.7, 2.2)

    a = ax[1, 1]
    a.plot(ep, df["lr/pg0"], color="#64748b", lw=2)
    a.set_title("Learning rate (cosine, lr0=0.01)")
    a.set_xlabel("Época"); a.set_ylabel("LR")

    fig.suptitle("Entrenamiento YOLOv8n — VisDrone2019-DET (100 épocas, split por secuencia)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG / "fig_curvas_entrenamiento.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 2. AP por clase ──────────────────────────────────────────────────
def fig_class_ap():
    test = load_json(ROOT / "eval/model/metricas_test.json")["per_class"]
    val = load_json(ROOT / "eval/model/metricas_val.json")["per_class"]
    names = list(test.keys())
    ap_test = [test[n]["AP50"] for n in names]
    ap_val = [val[n]["AP50"] for n in names if n in val]
    order = np.argsort(ap_test)[::-1]
    names = [names[i] for i in order]
    ap_test = [ap_test[i] for i in order]
    ap_val = [ap_val[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(names))
    w = 0.38
    b1 = ax.bar(x - w / 2, ap_val, w, label="validación", color="#94a3b8")
    b2 = ax.bar(x + w / 2, ap_test, w, label="test ciego", color=COLORS[0])
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("AP@0.5")
    ax.set_title("AP@0.5 por clase — el desbalance del dataset se refleja en las clases raras")
    ax.legend()
    fig.tight_layout()
    out = FIG / "fig_ap_por_clase.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 3. Matriz de confusión ───────────────────────────────────────────
def fig_confusion():
    m = np.load(ROOT / "eval/model/confusion_matrix_test.npy")
    # ultralytics: filas = predicho, columnas = real (última = background)
    cm = m[:10, :10].T
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 7.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=0.6)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicción"); ax.set_ylabel("Etiqueta real")
    ax.grid(False)
    for i in range(10):
        for j in range(10):
            v = norm[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.30 else "#1e293b")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Fracción de la clase real")
    ax.set_title("Matriz de confusión normalizada — test ciego, umbral de operación")
    fig.tight_layout()
    out = FIG / "fig_matriz_confusion.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 4. Distribución del dataset ──────────────────────────────────────
def fig_distribution():
    d = load_json(ROOT / "eval/data/class_distribution.json")
    order = ["pedestrian", "car", "motor", "people", "van", "truck",
             "bicycle", "bus", "tricycle", "awning-tricycle"]
    train = [d["train"].get(c, 0) for c in order]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    b = ax.barh(order[::-1], train[::-1], color=COLORS[:len(order)][::-1])
    for bb, v in zip(b, train[::-1]):
        ax.text(v + 2500, bb.get_y() + bb.get_height() / 2, f"{v:,}", va="center", fontsize=7)
    ax.set_xlim(0, 165000)
    ax.set_xlabel("Instancias en train")
    ax.set_title("Desbalance de clases en VisDrone2019-DET (train): ratio ≈ 45:1")
    fig.tight_layout()
    out = FIG / "fig_distribucion_clases.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 5. OOD ───────────────────────────────────────────────────────────
def fig_ood():
    d = load_json(ROOT / "eval/ood_results/ood_results.json")
    cc = d.get("class_counts", {})
    counts = {k: v for k, v in cc.items() if k in CLASSES}
    names = sorted(counts, key=counts.get, reverse=True)
    vals = [counts[n] for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    b = a.bar(names, vals, color="#0ea5e9")
    for bb, v in zip(b, vals):
        a.text(bb.get_x() + bb.get_width() / 2, v + 8, str(v), ha="center", fontsize=7)
    a.set_xticklabels(names, rotation=30, ha="right")
    a.set_ylabel("Detecciones")
    a.set_title("OOD: 50 frames inéditos — 1,329 detecciones")

    a = ax[1]
    dpi = [x["num_detections"] for x in d["detections_per_image"]]
    a.hist(dpi, bins=12, color="#2563eb", edgecolor="white")
    a.axvline(np.mean(dpi), color="#ef4444", ls="--", label=f"media = {np.mean(dpi):.1f}")
    a.set_xlabel("Detecciones por frame"); a.set_ylabel("Frames")
    a.set_title("Distribución de detecciones por frame (OOD)")
    a.legend()
    fig.tight_layout()
    out = FIG / "fig_ood.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 6. Arquitectura YOLOv8n ──────────────────────────────────────────
def fig_architecture():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                           fc=color, ec="#334155", lw=1.1)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center",
                fontsize=7, color="#334155")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.4, color="#475569"))

    box(0.15, 1.5, 1.55, 1.5, "Input", "640×640×3\nRGB", "#e2e8f0")
    box(2.1, 1.3, 2.5, 1.9, "Backbone", "CSPDarknet\nConv + C2f + SPPF\nP3/P4/P5", "#bfdbfe")
    box(5.0, 1.3, 2.3, 1.9, "Neck", "PAN-FPN\nfusión multi-escala", "#bbf7d0")
    box(7.7, 1.3, 2.2, 1.9, "Head", "decoupled\nanchor-free\n3 escalas", "#fde68a")
    box(10.3, 1.5, 1.55, 1.5, "Salida", "cajas + clase\n+ confianza\nNMS", "#fecaca")

    for x1, x2 in [(1.70, 2.10), (4.60, 5.00), (7.30, 7.70), (9.90, 10.30)]:
        arrow(x1, 2.25, x2, 2.25)

    ax.text(6.0, 0.55, "3.2 M parámetros · 8.7 GFLOPs · 640 px · 10 clases VisDrone",
            ha="center", fontsize=9, color="#334155")
    ax.text(6.0, 4.05, "YOLOv8n — detector one-stage, anchor-free", ha="center",
            fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = FIG / "fig_arquitectura.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 7. Arquitectura del sistema en tiempo real ───────────────────────
def fig_system():
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.6); ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    fc=color, ec="#334155", lw=1.1))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=8.5, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.26, sub, ha="center", va="center", fontsize=7)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.4, color="#475569"))

    box(0.2, 1.0, 2.1, 1.5, "Fuente", "webcam · vídeo · RTSP\n(o SITL UDP)", "#e2e8f0")
    box(2.8, 0.75, 2.9, 2.0, "FastAPI + Uvicorn", "lifespan: carga modelo\nhilo de captura + inferencia", "#bfdbfe")
    box(6.2, 0.75, 2.9, 2.0, "YOLOv8n (best.pt)", "preproc → forward → NMS\n2.9 ms GPU · 370 ms CPU", "#fde68a")
    box(9.6, 1.0, 2.1, 1.5, "Cliente", "MJPEG + slider conf\nFPS/latencia OSD", "#bbf7d0")
    arrow(2.30, 1.75, 2.80, 1.75)
    arrow(5.70, 1.75, 6.20, 1.75)
    arrow(9.10, 1.75, 9.60, 1.75)
    ax.text(5.0, 3.15, "Sistema en tiempo real — 1 comando: python app/main.py --source 0",
            ha="center", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = FIG / "fig_sistema_tiempo_real.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 8. Latencia / despliegue ─────────────────────────────────────────
def fig_latency():
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    labels = ["PyTorch\nGPU RTX 4060", "ONNX FP16\nGPU (P99)", "ONNX\nCPU x86"]
    vals = [2.9, 10.0, 370.0]
    colors = ["#22c55e", "#f59e0b", "#ef4444"]
    b = ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    for bb, v in zip(b, vals[::-1]):
        ax.text(v * 1.08, bb.get_y() + bb.get_height() / 2, f"{v:g} ms", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1, 1200)
    ax.axvline(100, color="#334155", ls="--")
    ax.text(105, 2.45, "objetivo ≤ 100 ms", fontsize=8, color="#334155")
    ax.set_xlabel("Latencia por frame (ms, escala log)")
    ax.set_title("Latencia medida y margen frente al objetivo de 10 FPS")
    fig.tight_layout()
    out = FIG / "fig_latencia.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


# ── 9. AP por tamaño de objeto ───────────────────────────────────────
def fig_size_ap():
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    labels = ["small\n< 32² px", "medium\n32²–96² px", "large\n> 96² px"]
    vals = [0.100, 0.297, 0.439]
    colors = ["#ef4444", "#f59e0b", "#22c55e"]
    b = ax.bar(labels, vals, color=colors)
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("AP@0.5:0.95")
    ax.set_title("El 60.4 % de las cajas mide < 32² px: principal limitación técnica")
    fig.tight_layout()
    out = FIG / "fig_ap_por_tamano.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


if __name__ == "__main__":
    fig_training_curves()
    fig_class_ap()
    fig_confusion()
    fig_distribution()
    fig_ood()
    fig_architecture()
    fig_system()
    fig_latency()
    fig_size_ap()


# ── 10. OOD vs test: métricas con ground truth ───────────────────────
def fig_ood_metrics():
    test = load_json(ROOT / "eval/model/metricas_test.json")
    ood = load_json(ROOT / "eval/ood_results/metricas_ood.json")
    names = list(test["per_class"])
    ap_t = [test["per_class"][n]["AP50"] for n in names]
    ap_o = [ood["per_class"][n]["AP50"] for n in names]
    order = np.argsort(ap_t)[::-1]
    names = [names[i] for i in order]
    ap_t = [ap_t[i] for i in order]
    ap_o = [ap_o[i] for i in order]

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3),
                           gridspec_kw={"width_ratios": [2.4, 1]})
    a = ax[0]
    x = np.arange(len(names)); w = 0.4
    a.bar(x - w/2, ap_t, w, label="test ciego (1,294 img)", color="#2563eb")
    a.bar(x + w/2, ap_o, w, label="OOD (50 img, 2,424 obj)", color="#0ea5e9")
    a.set_xticks(x); a.set_xticklabels(names, rotation=28, ha="right")
    a.set_ylabel("AP@0.5"); a.set_ylim(0, 0.85)
    a.set_title("AP@0.5 por clase: test vs OOD")
    a.legend(fontsize=8)

    a = ax[1]
    labels = ["mAP@0.5", "mAP@0.5:0.95"]
    t = [test["mAP50"], test["mAP50_95"]]
    o = [ood["mAP50"], ood["mAP50_95"]]
    x = np.arange(2); w = 0.34
    a.bar(x - w/2, t, w, color="#2563eb", label="test")
    a.bar(x + w/2, o, w, color="#0ea5e9", label="OOD")
    for i in range(2):
        a.text(x[i] - w/2, t[i] + 0.01, f"{t[i]:.3f}", ha="center", fontsize=8)
        a.text(x[i] + w/2, o[i] + 0.01, f"{o[i]:.3f}", ha="center", fontsize=8)
    a.set_xticks(x); a.set_xticklabels(labels)
    a.set_ylim(0, 0.45); a.set_title("Global: la caída es mínima")
    a.legend(fontsize=8)
    fig.tight_layout()
    out = FIG / "fig_ood_comparacion.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    print("ok", out)


if __name__ == "__main__":
    # Se define al final del archivo; se ejecuta en un segundo bloque.
    fig_ood_metrics()
