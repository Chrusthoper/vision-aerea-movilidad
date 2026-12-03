# AGENTS.md — Protocolo de coordinación multiagente

## Identidad del proyecto
**Nombre:** vision-aerea-movilidad  
**Objetivo:** Sistema de detección aérea para análisis de movilidad urbana (VisDrone2019-DET)  
**Entrega:** 2026-12-03 23:59 CST (Guadalajara)  
**Repositorio:** https://github.com/Chrusthoper/vision-aerea-movilidad  
**Integrante único:** Estudiante (nombre y código pendientes — NO inventar)

---

## Roles y rutas de escritura exclusiva

| Rol | Identificador | Rutas de escritura | No escribe en |
|-----|---------------|-------------------|---------------|
| **Coordinador** | `hermes` (este perfil) | `requirements.txt`, `LICENSE`, `.gitignore`, `AGENTS.md`, estructura general, `docs/continuity/`, commits, tags, ramas | `src/`, `app/`, `data/`, `eval/`, `notebooks/`, `docs/*.md` (salvo continuity) |
| **Datos** | `vision-datos` | `data/`, `src/split.py`, `eval/split.json`, `eval/data/`, `notebooks/01_eda.ipynb`, `docs/datasheet.md` | `src/train.py`, `src/evaluate.py`, `src/export_onnx.py`, `app/`, `docs/` (salvo datasheet) |
| **Modelo** | `vision-modelo` | `src/train.py`, `src/evaluate.py`, `src/export_onnx.py`, `src/model/`, `eval/model/`, `eval/benchmark/`, `configs/`, `notebooks/02_entrenamiento.ipynb`, `docs/robustez_y_despliegue.md` | `app/`, `data/`, `README.md`, `docs/` (salvo robustez_y_despliegue) |
| **Aplicación** | `vision-app` | `app/`, `src/inference/`, `tests/app/` | `src/train.py`, `src/evaluate.py`, `src/export_onnx.py`, `data/`, `eval/`, `docs/` |
| **Documentación/QA** | `vision-docs` | `README.md`, `MODEL_CARD.md`, `docs/caso_sector.pdf`, `docs/costos.md`, `docs/informe_etico.pdf`, `docs/interpretabilidad.md`, `docs/defensa.pdf`, `docs/figuras/`, `docs/continuity/` | `src/`, `app/`, `data/`, `eval/model/`, `configs/` |

**Regla de oro:** Si un agente necesita un cambio fuera de su columna, deja una nota en `docs/continuity/PEDIDOS.md` con: `solicitante`, `archivo`, `cambio`, `justificación`. El coordinador resuelve y aplica.

---

## Contrato de delegación (formato de retorno obligatorio)

Cada agente debe devolver **exactamente** este bloque al terminar su tarea:

```
ID DE TAREA:
RESPONSABLE:
ESTADO:
OBJETIVO:

ARCHIVOS CREADOS:
ARCHIVOS MODIFICADOS:

DECISIONES TÉCNICAS:
DEPENDENCIAS:
PRUEBAS EJECUTADAS:
RESULTADOS:
EVIDENCIAS:

PROBLEMAS:
RIESGOS:
PENDIENTES:
PETICIONES AL COORDINADOR:

CRITERIO DE ACEPTACIÓN:
RESULTADO: CUMPLE / NO CUMPLE / PARCIAL
```

No se declara completada una tarea sin evidencia real (archivos, salidas de comandos, métricas medidas).

---

## Flujo de trabajo Git

1. **El coordinador es el único que hace `git commit` y `git tag`**.
2. Los agentes trabajan en ramas `feature/<rol>-<descripcion-corta>` creadas por el coordinador.
3. Cada agente hace `git add` solo en sus rutas; el coordinador revisa y commitea.
4. `main` protegida: solo fast-forward o merge por el coordinador tras revisión.
5. Tag académico `v1.0-final` **solo al final**, cuando todo está verificado y el repo es público.

---

## Protocolo de GPU (lab-ubuntu)

- Un solo entrenamiento a la vez.
- Antes de lanzar: `nvidia-smi` y verificar VRAM libre > 2 GB.
- Bloqueo: archivo `/tmp/vision-gpu.lock` con `flock -n` (si falla, esperar y reintentar).
- Checkpoints y pesos **solo en lab-ubuntu** (602 GB libres). No copiar a local salvo `best.pt` final.
- Sincronización de código: `git push/pull`. Sincronización de datos/pesos: `rsync -av --checksum`.

---

## Protocolo de disco (Deep-hypervisor)

- Raíz al 94 % (15 GB libres). **Nada pesado en local**.
- Datasets, checkpoints, vídeos, exports ONNX → **lab-ubuntu**.
- Recuperables sin riesgo: `docker system prune -f` (~3.4 GB) + `~/datasets/visdrone/archives/*.zip` (~2.1 GB).

---

## Validación independiente de métricas

El agente que **entrena** (`vision-modelo`) **no** valida sus propias métricas finales.
`vision-docs` (o un subagente dedicado) ejecuta `eval/verify_metrics.py` sobre el checkpoint y produce `eval/metricas.json` que debe coincidir con el reporte de entrenamiento.

---

## Continuidad (memoria saturada → repo es la verdad)

Al cerrar cada hito, el coordinador actualiza:
- `docs/continuity/ESTADO_ACTUAL.md` — qué está hecho, qué falta, próximos pasos
- `docs/continuity/BITACORA.md` — log cronológico con timestamps
- `docs/continuity/DECISIONES.md` — nuevas decisiones (formato ADR abreviado)
- `docs/continuity/PEDIDOS.md` — peticiones pendientes entre agentes

Antes de cada sesión: leer estos 4 archivos. No reconstruir estado preguntando.

---

## Decisiones registradas (resumen)

| ID | Decisión | Estado |
|----|----------|--------|
| DEC-01 | Sector: detección aérea peatones/vehículos (VisDrone) | **PENDIENTE — humano decide** |
| DEC-02 | Proyecto individual (un integrante) | **PENDIENTE — humano decide** |
| DEC-03 | Dataset: VisDrone2019-DET | PROPUESTA |
| DEC-04 | Split por secuencia (sin fuga) | TOMADA POR EVIDENCIA |
| DEC-05 | YOLO como arquitectura principal | PROPUESTA (requiere experimento) |
| DEC-06 | Entrenamiento en lab-ubuntu (RTX 4060), app/docs en Deep-hypervisor | TOMADA POR EVIDENCIA |
| DEC-07 | FastAPI + MJPEG para demo | PROPUESTA |
| DEC-08 | Nemotron vía OpenRouter (no NIM) | TOMADA POR EVIDENCIA |
| DEC-09 | 4 roles con escritura exclusiva + coordinador | PROPUESTA |
| DEC-10 | Estado persistente en repo (`docs/continuity/`) | TOMADA POR EVIDENCIA |
| DEC-11 | Vídeo de respaldo 1–2 min obligatorio | PROPUESTA |
| DEC-12 | Repo primero (15 pts A1/A4/A5/A6) | TOMADA POR EVIDENCIA |

---

## Criterios de aceptación por hito (del PDF)

| Hito | Criterio clave | Puntos |
|------|----------------|--------|
| H1 Repo | Repo público + LICENSE + `.gitignore` + `requirements.txt` + tag + árbol §4 | 15 |
| H2 Dataset | SHA256 + split por secuencia + `train∩val=∅` + datasheet | 30 |
| H3 Entrenamiento | `best.pt` + config recuperable + curvas + reproducible | — |
| H4 App | Cámara/vídeo + cajas+confianza + FPS/latencia + umbral + casos límite | 30 |
| H5 Validación | mAP@0.5, mAP@0.5:0.95, comparación arquitectura, errores, OOD | 15 |
| H6 Docs | README orden §4 + MODEL_CARD + ética + interpretabilidad + defensa + vídeo | 10 |
| H7 Congelación | Tests + README + deps fijadas + sin secretos + público + `v1.0-final` | — |

---

## Contacto y escalación

- Bloqueos P0 (impiden entregar): escalar al humano inmediatamente.
- Bloqueos P1 (comprometen puntuación): registrar en `BITACORA.md` y proponer alternativa en 30 min.
- Decisiones técnicas sin precedentes: `docs/continuity/PEDIDOS.md` → coordinador resuelve.