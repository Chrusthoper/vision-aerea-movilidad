#!/usr/bin/env python3
"""Auditoría independiente de las métricas versionadas del proyecto.

Este script NO entrena ni infiere: comprueba que los JSON/NPY publicados son
internamente consistentes y que coinciden con los valores congelados en
``eval/metrics_expected.json``. Sirve para detectar artefactos obsoletos o
editados a mano antes de una entrega o defensa.

Uso:
    python eval/verify_metrics.py
    python eval/verify_metrics.py --metrics-dir eval/model --tol 0.001
    python eval/verify_metrics.py --json

Salida: código 0 si todo pasa, 1 si hay cualquier fallo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
REQUIRED = ("mAP50", "mAP50_95", "precision", "recall", "per_class")


class Audit:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.checks = 0

    def check(self, condition: bool, message: str) -> None:
        self.checks += 1
        if condition:
            print(f"[OK]   {message}")
        else:
            print(f"[FAIL] {message}")
            self.failures.append(message)

    def close(self) -> int:
        print("-" * 68)
        if self.failures:
            print(f"RESULTADO: FAIL ({len(self.failures)} de {self.checks} comprobaciones)")
            for item in self.failures:
                print(f"  - {item}")
            return 1
        print(f"RESULTADO: PASS ({self.checks} comprobaciones)")
        return 0


def load_json(path: Path, audit: Audit, label: str) -> dict | None:
    if not path.exists():
        audit.check(False, f"{label}: existe {path}")
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        audit.check(False, f"{label}: JSON válido ({exc})")
        return None


def check_split(name: str, data: dict | None, expected: dict | None,
                tol: float, audit: Audit) -> None:
    if data is None:
        return

    missing = [key for key in REQUIRED if key not in data]
    audit.check(not missing, f"{name}: claves requeridas {missing or 'completas'}")

    for key in ("mAP50", "mAP50_95", "precision", "recall"):
        if key not in data:
            continue
        value = data[key]
        audit.check(isinstance(value, (int, float)) and 0.0 <= value <= 1.0,
                    f"{name}.{key}={value:.4f} en [0, 1]")

    per_class = data.get("per_class", {})
    audit.check(set(per_class) == set(CLASSES),
                f"{name}: 10 clases exactas ({len(per_class)} encontradas)")

    if per_class:
        for cls, values in per_class.items():
            for key in ("AP50", "AP50_95"):
                value = values.get(key)
                audit.check(isinstance(value, (int, float)) and 0.0 <= value <= 1.0,
                            f"{name}.{cls}.{key} en [0, 1]")

        mean_ap50 = float(np.mean([v["AP50"] for v in per_class.values()]))
        mean_ap = float(np.mean([v["AP50_95"] for v in per_class.values()]))
        audit.check(abs(mean_ap50 - data["mAP50"]) <= 1e-6,
                    f"{name}: mean(AP50)={mean_ap50:.6f} == mAP50={data['mAP50']:.6f}")
        audit.check(abs(mean_ap - data["mAP50_95"]) <= 1e-6,
                    f"{name}: mean(AP50_95)={mean_ap:.6f} == mAP50_95={data['mAP50_95']:.6f}")

    if expected:
        for key in ("mAP50", "mAP50_95", "precision", "recall"):
            if key in data and key in expected:
                delta = abs(data[key] - expected[key])
                audit.check(delta <= tol,
                            f"{name}.{key}={data[key]:.6f} vs esperado "
                            f"{expected[key]:.6f} (Δ={delta:.6f} ≤ {tol})")


def check_confusion(path: Path, label: str, audit: Audit) -> None:
    if not path.exists():
        audit.check(False, f"{label}: existe {path}")
        return
    try:
        matrix = np.load(path)
    except (OSError, ValueError) as exc:
        audit.check(False, f"{label}: matriz legible ({exc})")
        return
    audit.check(matrix.shape == (11, 11),
                f"{label}: forma (11, 11) — {matrix.shape}")
    audit.check(bool(np.isfinite(matrix).all()),
                f"{label}: sin NaN/Inf")
    audit.check(float(matrix.min()) >= 0.0,
                f"{label}: valores no negativos")
    audit.check(float(matrix.sum()) > 0.0,
                f"{label}: matriz no vacía (suma={matrix.sum():.0f})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audita las métricas versionadas")
    parser.add_argument("--metrics-dir", type=Path, default=ROOT / "eval" / "model")
    parser.add_argument("--ood", type=Path,
                        default=ROOT / "eval" / "ood_results" / "metricas_ood.json")
    parser.add_argument("--expected", type=Path,
                        default=ROOT / "eval" / "metrics_expected.json")
    parser.add_argument("--tol", type=float, default=None,
                        help="Tolerancia absoluta (por defecto, la del manifiesto)")
    parser.add_argument("--json", action="store_true", help="Salida JSON resumida")
    args = parser.parse_args()

    audit = Audit()
    expected_doc = load_json(args.expected, audit, "manifiesto") or {}
    tol = args.tol if args.tol is not None else float(expected_doc.get("tolerance", 0.002))
    expected_splits = expected_doc.get("splits", {})

    paths = {
        "val": args.metrics_dir / "metricas_val.json",
        "test": args.metrics_dir / "metricas_test.json",
        "ood": args.ood,
    }
    data = {}
    for name, path in paths.items():
        data[name] = load_json(path, audit, name)
        check_split(name, data[name], expected_splits.get(name), tol, audit)

    check_confusion(args.metrics_dir / "confusion_matrix_val.npy", "confusion val", audit)
    check_confusion(args.metrics_dir / "confusion_matrix_test.npy", "confusion test", audit)
    check_confusion(args.ood.parent / "confusion_matrix_ood.npy", "confusion OOD", audit)

    if data.get("test") and data.get("ood"):
        delta = abs(data["test"]["mAP50"] - data["ood"]["mAP50"])
        audit.check(delta <= 0.05,
                    f"OOD vs test: |ΔmAP50|={delta:.4f} ≤ 0.05 (sin colapso)")

    code = audit.close()
    if args.json:
        summary = {
            "pass": code == 0,
            "checks": audit.checks,
            "failures": audit.failures,
            "metrics": {
                name: {k: data[name][k] for k in ("mAP50", "mAP50_95", "precision", "recall")}
                for name in data if data[name]
            },
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
