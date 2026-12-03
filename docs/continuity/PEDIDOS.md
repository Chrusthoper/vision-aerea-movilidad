# PEDIDOS.md — Peticiones entre agentes (escritura fuera de columna)

**Formato:** `YYYY-MM-DD HH:MM | Solicitante → Archivo/Recurso | Cambio solicitado | Justificación | Estado | Resuelto por`

---

## Peticiones activas

| Fecha | Solicitante → Recurso | Cambio | Justificación | Estado | Resuelto por |
|-------|----------------------|--------|---------------|--------|--------------|
| 2026-12-02 22:05 | vision-datos → `README.md` (sección 3) | Actualizar datasheet con SHA256 reales y % revisadas | Datasheet completo requiere datos reales | ABIERTA | — |
| 2026-12-02 22:05 | vision-modelo → `README.md` (sección 5) | Rellenar métricas medidas (mAP, FPS, latencia) | README exige valores reales, no placeholders | ABIERTA | — |
| 2026-12-02 22:05 | vision-app → `README.md` (sección 7) | Confirmar comando demo funcional | Demo debe ejecutarse en 1 comando | ABIERTA | — |
| 2026-12-02 22:05 | vision-docs → `README.md` (sección 2) | Completar identidad del integrante | Criterio A3: integrante con commits técnicos | ABIERTA | — |

---

## Peticiones resueltas

| Fecha | Solicitante → Recurso | Cambio | Justificación | Estado | Resuelto por |
|-------|----------------------|--------|---------------|--------|--------------|
| — | — | — | — | — | — |

---

## Protocolo de uso

1. **Solo escritura en propia columna:** Si necesitas cambiar un archivo fuera de tus rutas asignadas (ver `AGENTS.md`), abre una petición aquí.
2. **Formato obligatorio:** Una fila por petición con todos los campos.
3. **El coordinador resuelve:** Revisa, aplica el cambio (o rechaza con motivo), actualiza estado a `RESUELTA`/`RECHAZADA` y firma.
4. **No edites directamente:** Cualquier edición fuera de columna sin petición en este archivo revierte el commit.
5. **Limpieza:** Al cerrar hito, el coordinador archiva peticiones resueltas en `BITACORA.md` y deja solo las activas.