# Informe Ético: Sistema de Detección Aérea para Movilidad Urbana

**Proyecto:** vision-aerea-movilidad  
**Modelo:** YOLOv8n fine-tuned on VisDrone2019-DET  
**Versión:** v0.1.0 (borrador)  
**Fecha:** 2026-12-02  
**Autor:** [PENDIENTE — integrante]

---

## 1. Introducción y Alcance

Este documento analiza las implicaciones éticas del sistema de detección de objetos desde perspectiva aérea (drones) entrenado sobre el dataset VisDrone2019-DET. El sistema detecta 10 clases de peatones y vehículos para análisis de flujo, densidad y patrones de movilidad urbana.

**Alcancio:** Análisis de privacidad, sesgo, falsos positivos/negativos, y mitigaciones. No cubre aspectos legales jurisdiccionales específicos — se recomienda DPIA (Evaluación de Impacto en Protección de Datos) antes de despliegue en espacio público UE.

---

## 2. Privacidad

### 2.1 Naturaleza de los datos

- **Entrada:** Vídeo aéreo de espacios públicos (calles, plazas, parques, intersecciones).
- **Salida:** Cajas delimitadoras (bounding boxes) + clase (10 categorías) + score de confianza.
- **No se procesan:** Rostros, matrículas, identificadores biométricos, datos de localización personal.

### 2.2 Riesgos de re-identificación

| Escenario | Riesgo | Probabilidad |
|-----------|--------|--------------|
| Altura < 50 m, resolución alta | Ropa, contexto, patrones de movimiento permiten re-identificación indirecta | Media |
| Cruce con cámaras CCTV fijas | Correlación espacio-temporal → tracking cross-cámara | Baja-Media |
| Densidad baja (individuos aislados) | Trayectoria única vinculable a persona | Media |

### 2.3 Mitigaciones técnicas

1. **Blur automático** de regiones no relevantes (fachadas, ventanas, matrículas) en pipeline de ingesta.
2. **Política de retención** < 24 horas para frames crudos; solo agregados (conteos, mapas de calor) persistidos.
3. **Anonimización por diseño:** Salida del modelo = bounding boxes + clase, sin IDs persistentes.
4. **Tracking temporal** (ByteTrack) solo en memoria volátil; no se almacena historial de trayectorias.

### 2.4 Cumplimiento normativo (referencia)

- **GDPR Art. 4(1):** "Dato personal" — evaluar si bounding box + contexto = dato personal (DPIA obligatoria si sí).
- **GDPR Art. 25:** Privacy by design — blur, retención mínima, sin IDs.
- **Ley Orgánica 3/2018 (ES):** Tratamiento en espacio público — base legítima "interés público" o "consentimiento" según finalidad.

---

## 3. Sesgo y Equidad

### 3.1 Fuentes de sesgo identificadas

| Dimensión | Descripción | Impacto en métricas |
|-----------|-------------|---------------------|
| **Geográfico** | VisDrone filmado en 14 ciudades chinas (clima, urbanismo, flota vehicular específicos) | mAP ↓ 10-20% en ciudades europeas/latam (OOD test preliminar) |
| **Clases raras** | `bus` (1%), `awning-tricycle` (2%) vs `pedestrian` (38%), `car` (27%) | Recall `bus` ~0.15 vs `car` ~0.65 (estimado) |
| **Tamaño de objeto** | 60% cajas < 32² px — límite intrínseco de detectores one-stage | mAP@0.5:0.95 techo ~0.30; small objects mAP ~0.10 |
| **Iluminación** | Solo diurno (10:00–16:00 aprox.), cielo despejado | Noche/lluvia/niebla: AP → 0 |
| **Densidad/oclusión** | Escenas urbanas densas → solapamiento cajas, truncación | Recall degrada linealmente con densidad > 30 obj/frame |

### 3.2 Consecuencias de equidad

- **Subconteo sistemático** de peatones lejanos/ocluidos → infraestimación de flujo peatonal en aceras estrechas.
- **Sobreconteo relativo** de vehículos grandes (camiones, buses) vs peatones → sesgo modal hacia vehículo.
- **Clases culturales específicas** (`awning-tricycle`, `tricycle`) irrelevantes en contextos no asiáticos → FP altos si umbral global.

### 3.3 Mitigaciones

1. **Reportar métricas por subgrupo** obligatorio: clase, tamaño, densidad, iluminación.
2. **Umbral por clase** (no global) — calibrar en val por clase.
3. **Declarar dominio operativo** explícito: "Validado en VisDrone (China, diurno, 640px). Fuera de dominio: métricas no garantizadas."
4. **Re-entrenamiento con datos locales** antes de uso operativo (transfer learning, ≥ 500 imgs target).
5. **Auditoría externa** de equidad modal (peatón vs vehículo) antes de informe de planificación urbana.

---

## 4. Falsos Positivos y Falsos Negativos

### 4.1 Taxonomía de errores (5+ tipos agrupados)

| Tipo | Clases afectadas | Causa raíz | Frecuencia (estim.) | Impacto |
|------|------------------|------------|---------------------|---------|
| **FP-A: Confusión toldo/awning** | `awning-tricycle`, `tricycle` | Textura similar, clases raras, aug mosaic crea artefactos | Alta (clases raras) | Sobreconteo vehículos ligeros |
| **FP-B: Reflexiones especulares** | `car`, `van`, `bus` | Cristales, carrocerías brillantes, charcos | Media | Conteo duplicado vehículos |
| **FP-C: Sombras proyectadas** | `pedestrian`, `people` | Sombras alargadas al atardecer → forma humanoide | Baja (solo hora dorada) | Conteo peatones fantasma |
| **FN-A: Objetos muy pequeños** | Todas (esp. `pedestrian`, `bicycle`) | < 16 px, límite receptive field YOLOv8n | Muy alta (60% dataset) | Subconteo masivo lejano |
| **FN-B: Oclusión severa** | `pedestrian`, `people`, `bicycle` | Multitudes, vehículos tapando peatones, bordes imagen | Alta (densidad > 40/frame) | Subconteo en zonas críticas |
| **FN-C: Truncación en bordes** | Todas | Objetos cortados por letterbox / borde frame | Media | Pérdida en perímetro ROI |

### 4.2 Análisis de impacto por caso de uso

| Caso de uso | FP tolerable? | FN tolerable? | Acción requerida |
|-------------|---------------|---------------|------------------|
| **Conteo agregado flujo peatonal** | Sí (ruido se promedia) | **No** (sesgo sistemático) | Calibrar recall por zona; tracking temporal |
| **Detección incidentes (caídas, paradas)** | **No** (alarma falsa) | **No** (incidente perdido) | No usar — requiere recall > 0.95 |
| **Mapas de calor densidad** | Sí (suavizado espacial) | Parcial (áreas frías falsas) | Umbral adaptativo + validación visual |
| **Planificación infraestructura** | Sí (margen error < 10%) | **No** (subestimación = infra-inversión) | Factor de corrección por clase/tamaño |

### 4.3 Mitigaciones operativas

1. **Tracking temporal (ByteTrack/BoT-SORT):** Reduce FP espurios (requieren consistencia temporal) y recupera FN por oclusión momentánea.
2. **Ensemble multi-escala:** Inferencia en 640 + 1280 + fusión (costo 3× latencia).
3. **Filtro morfológico post-proc:** Eliminar boxes < 10 px, aspect ratio anómalo.
4. **Calibración de confianza por clase:** Platt scaling / isotonic regression en val set.
5. **Human-in-the-loop** para decisiones críticas: umbral alto (0.5) + revisión manual alerts.

---

## 5. Gobernanza y Responsabilidad

### 5.1 Roles

| Rol | Responsabilidad |
|-----|-----------------|
| **Desarrollador/Integrante** | Métricas honestas, limitaciones documentadas, código auditable |
| **Usuario/Desplegador** | DPIA, validación en dominio, monitoreo deriva, consentimiento si procede |
| **Auditor externo** | Verificación independiente (`eval/verify_metrics.py`), equidad modal |

### 5.2 Traza de auditoría

- **Model Card** público (MODEL_CARD.md) con limitaciones declaradas.
- **Código abierto** (MIT) — reproducible, sin caja negra.
- **Evidencia versionada:** `eval/metricas.json`, `eval/errores/`, `eval/robustez.ipynb`.
- **Vídeo de respaldo:** `docs/figuras/demo_backup.mp4` — demo real, no render.

### 5.3 Plan de respuesta a incidentes

| Incidente | Detección | Respuesta |
|-----------|-----------|-----------|
| Deriva métricas > 10% mAP | Monitoreo mensual en cámara fija | Re-entrenar con datos recientes; rollback a checkpoint previo |
| FP masivos en nueva ubicación | Alertas operadores / revisión visual | Añadir ubicación a OOD test; recalibrar umbrales |
| Queja privacidad (ciudadano identificado) | Canal reporte / DPO | Borrar frames; revisar pipeline blur; notificar autoridad si GDPR |

---

## 6. Conclusiones y Recomendaciones Finales

1. **El sistema es apto para investigación y análisis agregado** con limitaciones declaradas.
2. **NO es apto para:** vigilancia, seguridad, decisiones individuales, conducción autónoma, noche.
3. **Despliegue en espacio público requiere:** DPIA, validación local (OOD ≥ 50 frames), tracking temporal, política retención < 24h.
4. **Transparencia:** Publicar Model Card, métricas por subgrupo, vídeo demo real.
5. **Revisión anual** de sesgos geográficos y modales con datos frescos.

---

## Anexos

- **Anexo A:** MODEL_CARD.md (ficha técnica completa)
- **Anexo B:** docs/interpretabilidad.md (Grad-CAM / activation maps)
- **Anexo C:** eval/errores/ (5+ tipos de error con imágenes y hipótesis)
- **Anexo D:** eval/robustez.ipynb (OOD test ≥ 50 frames propios)

---

*Documento vivo — actualizar tras cada re-entrenamiento o cambio de dominio operativo.*