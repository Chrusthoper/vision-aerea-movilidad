# DECISIONES.md — Registro de decisiones arquitectónicas (ADR abreviado)

**Formato:** ID | Tema | Clase | Estado | Resumen | Evidencia | Fecha

---

## Decisiones heredadas de FASE 0 (auditoría)

| ID | Tema | Clase | Estado | Resumen |
|----|------|-------|--------|---------|
| DEC-01 | Sector/problema | Pendiente | **BLOQUEANTE** | Detección aérea peatones/vehículos (VisDrone) vs acero vs residuos vs tráfico vs EPP |
| DEC-02 | Integrantes/commits | Pendiente | **BLOQUEANTE** | Proyecto individual vs equipo con reparto explícito de carpetas |
| DEC-03 | Dataset | Propuesta | Esperando DEC-01 | VisDrone2019-DET (3.7 GB, 10 clases, ya en 2 hosts) |
| DEC-04 | Split por secuencia | **Tomada por evidencia** | Aplicable ya | 24 secuencias fugadas en split oficial → split propio obligatorio |
| DEC-05 | Arquitectura YOLO | Propuesta | Requiere experimento | YOLO fine-tuneado vs Faster R-CNN (experimento controlado) |
| DEC-06 | Reparto hosts | **Tomada por evidencia** | Aplicable ya | Entrenamiento en lab-ubuntu (RTX 4060), app/docs en Deep-hypervisor |
| DEC-07 | App FastAPI+MJPEG | Propuesta | Aplicable ya | Patrón AulaTrack reutilizable, sin JS, OSD con FPS |
| DEC-08 | Nemotron vía OpenRouter | **Tomada por evidencia** | Aplicable ya | NIM sin clave; OpenRouter con 669 llamadas reales |
| DEC-09 | 4 roles + coordinador | Propuesta | Aplicable ya | Escritura exclusiva por rol; coordinador = único que commitea |
| DEC-10 | Estado en repo | **Tomada por evidencia** | Aplicable ya | `docs/continuity/` (memoria saturada al 96%) |
| DEC-11 | Vídeo respaldo 1–2 min | Propuesta | Antes de defensa | Grabado en host de demo, app real |
| DEC-12 | Repo primero | **Tomada por evidencia** | **Primera acción** | 15 pts (A1/A4/A5/A6) hoy valen 0; esqueleto ~30 min |

---

## Decisiones nuevas (FASE 1 en adelante)

*Se irán añadiendo aquí conforme se tomen. Formato: agregar fila a la tabla.*

| ID | Tema | Clase | Estado | Resumen | Evidencia | Fecha |
|----|------|-------|--------|---------|-----------|-------|
| DEC-13 | | | | | | |
| DEC-14 | | | | | | |
| DEC-15 | | | | | | |

---

## Cómo registrar una nueva decisión

1. El coordinador asigna ID secuencial (DEC-XX).
2. Completa la fila en la tabla "Decisiones nuevas".
3. Si es **Tomada por evidencia**: citar comando/archivo que la obliga.
4. Si es **Propuesta**: el humano decide; el coordinador ejecuta.
5. Si es **Pendiente**: bloquea trabajo; escalar al humano.
4. Actualizar `ESTADO_ACTUAL.md` y `BITACORA.md` en el mismo commit.