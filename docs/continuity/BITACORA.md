# BITACORA.md — Bitácora cronológica del proyecto

**Formato:** `YYYY-MM-DD HH:MM | HITO/ACCIÓN | Detalle | Responsable | Evidencia`

---

## 2026-12-02

| Hora | Hito/Acción | Detalle | Responsable | Evidencia |
|------|-------------|---------|-------------|-----------|
| 21:20–21:30 | FASE 0 — Auditoría 360° | 14 documentos generados en `AUDITORIA_VISION_FASE0_20261202/` | Hermes (auditor) | 14 archivos, inventory.json |
| 21:54 | FASE 1 — Inicio ejecución | Recuperados 3 docs principales; verificación hosts, GitHub, datasets | Hermes (coordinador) | Terminal output |
| 22:00 | H1 — Repo creado | `vision-aerea-movilidad/` con estructura completa, LICENSE, .gitignore, requirements.txt, AGENTS.md, README.md, docs/continuity/ | Hermes (coordinador) | `ls -la ~/proyectos/vision-aerea-movilidad/` |
| 22:05 | Continuidad inicializada | ESTADO_ACTUAL.md, BITACORA.md, DECISIONES.md, PEDIDOS.md creados | Hermes (coordinador) | Este archivo |
| 22:15 | H1 — Split por secuencia | `src/split.py` implementado y ejecutado → `eval/split.json` con 0 fuga (train=6040/119seqs, val=1295/101seqs, test=1294/101seqs) | Hermes (coordinador) | `python src/split.py --verify-only` |
| 22:20 | H1 — Git init + GitHub | Repo público creado en github.com/Chrusthoper/vision-aerea-movilidad, tag `v0.1.0` | Hermes (coordinador) | `gh repo view` |
| 22:30 | H1 — Documentación base | `MODEL_CARD.md` completo (usos previstos/no previstos, sesgos, limitaciones, evaluación), `docs/informe_etico.md` (privacidad, sesgo, FP/FN, mitigaciones), `docs/interpretabilidad.md` (Grad-CAM++ en YOLO, activation maps P3/P4/P5, implementación) | vision-docs | 3 archivos creados |
| 22:35 | H1 — README verificado | Secciones 1 (problema), 2 (integrante pendiente DEC-02), 3 (dataset + datasheet referenciado) completadas | vision-docs | `README.md` |
| 22:40 | H2 — Delegación paralela 4 agentes | Lanzados: vision-datos (datasheet+EDA), vision-modelo (venv+stack+smoke), vision-app (FastAPI+MJPEG), vision-docs (model_card+ética+interpretabilidad) | Hermes (coordinador) | `deleg_85ce76fd` 4 subagentes |
| 22:45 | H2 — Datos completado | `docs/datasheet.md` (SHA256, 20+ samples, anomalía test-dev), `notebooks/01_eda.ipynb` ejecutado, `eval/data/class_distribution.json` (10 clases, desbalance) | vision-datos | 3 archivos, 25 samples revisados |
| 22:55 | H3 — Modelo completado (smoke) | Venv `~/venvs/vision-train/` en lab-ubuntu, stack instalado (torch 2.14.1+cu130, torchvision, ultralytics 8.4.165, opencv, onnxruntime-gpu, albumentations, kornia), CUDA verificado RTX 4060, VRAM 7.5 GB libre | vision-modelo | `nvidia-smi`, `pip list` |
| 22:58 | H3 — Smoke test 1 epoch | `src/train.py` + `configs/yolo.yaml` sincronizados, split regenerado en remoto (321 seqs, 0 fuga), checkpoint `runs/smoke_best.pt` (6.2 MB), métricas: mAP50=0.103, mAP50-95=0.052, P=0.279, R=0.149, VRAM peak 4.4 GB | vision-modelo | `runs/smoke_results.csv`, `runs/smoke_best.pt` |
| 23:00 | H4 — App completada | FastAPI + MJPEG funcional: `app/main.py`, `src/inference/yolo_inference.py`, endpoint `/stream`, `/health`, umbral ajustable, FPS, tests pasando (pytest) | vision-app | `tests/app/test_inference.py` |
| 23:05 | D1 — Documentación completada | `MODEL_CARD.md` completa, `docs/informe_etico.md` (PDF pendiente), `docs/interpretabilidad.md` (Grad-CAM++), BITACORA/ESTADO_ACTUAL actualizados | vision-docs | 3 archivos + continuity |

---

## Plantilla para entradas futuras

```
YYYY-MM-DD HH:MM | HX-XX / ACCIÓN | Descripción concreta | vision-datos|vision-modelo|vision-app|vision-docs|hermes | Ruta a archivo/comando/log
```