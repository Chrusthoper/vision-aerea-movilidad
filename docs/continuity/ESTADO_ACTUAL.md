# ESTADO_ACTUAL.md — Estado del proyecto al cierre de fase

**Última actualización:** 2026-12-02 22:05 CST  
**Fase actual:** FASE 1 — Inicio (Hito 1: Repositorio y estructura)  
**Próximo hito:** Hito 2 — Dataset reproducible  
**Tiempo restante:** ~26 horas

---

## Hitos completados

- [x] H1-01: Repositorio creado con estructura académica
- [x] H1-02: LICENSE, .gitignore, requirements.txt, AGENTS.md
- [x] H1-03: README.md stub con secciones orden §4 del PDF
- [x] H1-04: docs/continuity/ inicializado (4 archivos)
- [x] H1-05: Repo público en GitHub + tag preliminar `v0.1.0`
- [x] H1-06: `src/split.py` + `eval/split.json` — split por secuencia, **0 fuga verificada**
  - Train: 6040 imágenes (119 secuencias)
  - Val: 1295 imágenes (101 secuencias)
  - Test: 1294 imágenes (101 secuencias)
  - Semilla fija: 42
  - Fuga oficial documentada: 24 secuencias

---

## Hitos en curso

- **Hito 2 — Dataset:** `docs/datasheet.md` con SHA256, 20+ muestras revisadas, anomalía test-dev
- **Hito 3 — Entrenamiento:** Preparar venv remoto + instalar stack + smoke test

---

## Bloqueos activos

| ID | Bloqueo | Severidad | Afecta a | Acción |
|----|---------|-----------|----------|--------|
| B-01 | DEC-01 (sector) y DEC-02 (integrantes) pendientes | P0 | Hito 2, Hito 3, README | Humano debe decidir antes de seguir |
| B-02 | lab-ubuntu venv sin torchvision/ultralytics/cv2/onnxruntime | P1 | Hito 3 (entrenamiento) | Instalar en venv remoto dedicado |
| B-03 | Disco local 94% (15 GB) | P1 | Cualquier artefacto local | Limpiar Docker + ZIPs antes de Hito 3 |

---

## Próximos pasos (orden de prioridad)

1. **Humano:** Confirmar DEC-01 y DEC-02 → actualizar README sección 2 y 1
2. **Coordinador:** Publicar repo en GitHub + tag `v0.1.0`
3. **Datos (vision-datos):** `src/split.py` + `eval/split.json` + verificación fuga
4. **Modelo (vision-modelo):** Crear venv remoto + instalar stack + smoke test 1 época
5. **App (vision-app):** `app/main.py` con `yolo26n.pt` COCO (mientras entrena)
6. **Docs (vision-docs):** Maquetar `docs/datasheet.md`, `MODEL_CARD.md`, ética

---

## Artefactos existentes

| Archivo | Ruta | Estado |
|---------|------|--------|
| Repositorio | `~/proyectos/vision-aerea-movilidad/` | Creado, sin Git init |
| Dataset local | `~/datasets/visdrone/` | Verificado 3.7 GB |
| Dataset remoto | `lab-ubuntu:~/datasets/visdrone/` | Verificado 3.7 GB |
| Pesos base | `~/yolo26n.pt` | 5.5 MB, YOLOv8n-COCO |
| Auditoría Fase 0 | `~/proyectos/AUDITORIA_VISION_FASE0_20261202/` | 14 archivos completos |

---

## Métricas (placeholders — actualizar al medir)

| Métrica | Valor | Evidencia |
|---------|-------|-----------|
| mAP@0.5 | — | — |
| mAP@0.5:0.95 | — | — |
| FPS CPU local | — | — |
| Latencia GPU | — | — |
| Fuga train∩val | 24 secuencias (oficial) → 0 (nuestro split) | `eval/split.json` |

---

## Comandos de reproducción rápidos

```bash
# Verificar repo
cd ~/proyectos/vision-aerea-movilidad && git status

# Verificar dataset
ls -la ~/datasets/visdrone/VisDrone2019-DET-train/images | wc -l  # → 6471

# Verificar GPU remota
ssh lab-ubuntu 'nvidia-smi --query-gpu=memory.free --format=csv,noheader'

# Verificar venv local
~/yolo_venv/bin/python -c "import ultralytics; print(ultralytics.__version__)"
```