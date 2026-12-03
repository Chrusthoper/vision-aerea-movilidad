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

---

## Plantilla para entradas futuras

```
YYYY-MM-DD HH:MM | HX-XX / ACCIÓN | Descripción concreta | vision-datos|vision-modelo|vision-app|vision-docs|hermes | Ruta a archivo/comando/log
```