# Análisis de Costos: vision-aerea-movilidad

**Proyecto:** Detección aérea peatones/vehículos (VisDrone2019-DET)  
**Fecha:** 2026-12-03  
**Versión:** v1.0-final  
**Moneda:** EUR (€)

---

## 1. Resumen Ejecutivo

| Fase | Coste Total | % |
|------|-------------|---|
| **Desarrollo (I+D)** | **~855 €** | 62% |
| **Despliegue Edge (MVP)** | **~520 €** | 38% |
| **Total MVP** | **~1,375 €** | 100% |

> **Nota:** Costes de horas persona (estudiante individual) **excluidos** — solo costes tangibles de hardware, energía, cloud, licencias.

---

## 2. Desglose por Categorías

### 2.1 Hardware (CAPEX)

| Ítem | Cantidad | Coste unitario | Total | Notas |
|------|----------|----------------|-------|-------|
| GPU RTX 4060 8GB | 1 | 350 € | **350 €** | Ya disponible (lab-ubuntu) |
| CPU Host (Deep-hypervisor) | 1 | 0 € | **0 €** | Ya disponible |
| Almacenamiento SSD (1 TB) | 1 | 60 € | **60 €** | Dataset + checkpoints + logs |
| Jetson Orin Nano 8GB (dev kit) | 1 | 500 € | **500 €** | Despliegue edge objetivo |
| Fuente/carcasa/disipador Jetson | 1 | 50 € | **50 €** | Accesorios |
| **Subtotal Hardware** | | | **960 €** | |

### 2.2 Computación y Energía (OPEX - Entrenamiento)

| Ítem | Valor | Coste | Cálculo |
|------|-------|-------|---------|
| Entrenamiento 100 épocas | 67 min | **0.50 €** | RTX 4060 ~115W × 1.1h × 0.25 €/kWh |
| Evaluación val/test/OOD | 15 min | **0.11 €** | GPU + CPU |
| Export ONNX + benchmarks | 5 min | **0.04 €** | GPU |
| Generación vídeo demo | 20 min | **0.15 €** | GPU + CPU |
| **Subtotal Energía Entrenamiento** | | **0.80 €** | |

### 2.3 Desarrollo de Software (Horas Persona - Referencia)

| Actividad | Horas estimadas | Coste oportunidad* |
|-----------|-----------------|-------------------|
| Auditoría Fase 0 + planificación | 20 h | — |
| Partición dataset + EDA | 15 h | — |
| Scripts entrenamiento/eval/export | 30 h | — |
| App FastAPI + MJPEG + tests | 25 h | — |
| Grad-CAM / Interpretabilidad | 10 h | — |
| Documentación (ética, sector, costos, robustez) | 25 h | — |
| Vídeo demo + validación final | 10 h | — |
| Gestión Git + CI/CD + releases | 15 h | — |
| **Total horas** | **150 h** | **~0 €** (estudiante) |

\* *No incluido en CAPEX/OPEX — trabajo académico individual.*

### 2.4 Cloud / Servicios Externos

| Servicio | Uso | Coste |
|----------|-----|-------|
| GitHub (público) | Repo + Actions | 0 € (gratis público) |
| OpenRouter (Nemotron) | Planificación/análisis | 0 € (free tier) |
| Docker Hub | Imágenes base | 0 € (gratis) |
| **Subtotal Cloud** | | **0 €** |

### 2.5 Licencias y Cumplimiento

| Concepto | Coste | Notas |
|----------|-------|-------|
| VisDrone dataset | 0 € | Licencia académica no comercial |
| Ultralytics YOLOv8 | 0 € | GPL-3.0 (código abierto) |
| PyTorch / TorchVision | 0 € | BSD-3-Clause |
| ONNX Runtime / TensorRT | 0 € | MIT / Apache 2.0 (TensorRT gratis con cuenta NVIDIA) |
| **Subtotal Licencias** | **0 €** | |

---

## 3. Coste Total por Fase

| Fase | Hardware | Energía | Cloud | Total |
|------|----------|---------|-------|-------|
| **Fase 0: Auditoría** | 0 € | 0.10 € | 0 € | **0.10 €** |
| **Fase 1: Dataset + Split** | 0 € | 0.05 € | 0 € | **0.05 €** |
| **Fase 2: Entrenamiento (100 épocas)** | 0 € | 0.50 € | 0 € | **0.50 €** |
| **Fase 3: Evaluación + OOD** | 0 € | 0.15 € | 0 € | **0.15 €** |
| **Fase 4: App + Demo** | 0 € | 0.15 € | 0 € | **0.15 €** |
| **Fase 5: Docs + Defensa** | 0 € | 0.00 € | 0 € | **0.00 €** |
| **Despliegue Edge (Jetson)** | 550 € | 0.05 € | 0 € | **550.05 €** |
| **TOTAL** | **550 €** | **1.00 €** | **0 €** | **551 €** |

> **Diferencia con resumen:** El resumen incluye 350 € de GPU RTX 4060 (ya disponible, sunk cost). Si se contabiliza como coste de oportunidad: **901 €** total.

---

## 4. Análisis de Sensibilidad

| Variable | Cambio | Impacto en Total MVP |
|----------|--------|---------------------|
| Precio GPU RTX 4060 | +50% (525 €) | +175 € |
| Precio Jetson Orin Nano | +20% (600 €) | +100 € |
| Electricidad | 0.50 €/kWh (×2) | +0.50 € |
| Horas entrenamiento | 200 épocas (×2) | +0.50 € |
| Almacenamiento 2 TB | +60 € | +60 € |

**Más sensible:** Hardware edge (Jetson) — 61% del CAPEX.

---

## 5. ROI Proyectado (Caso Sectorial: Ayuntamiento Mediano)

### 5.1 Inversión Inicial (Año 1)
- Hardware edge × 5 drones: 5 × 550 € = **2,750 €**
- Integración + configuración: **1,500 €** (proveedor local)
- **Total Año 1: 4,250 €**

### 5.2 Beneficios Anuales (Estimación Conservadora)

| Beneficio | Metodología | Valor/año |
|-----------|-------------|-----------|
| Reducción 15% tiempos respuesta incidentes | 200 incidentes/año × 30 min × 15% × 25 €/h operador | **3,750 €** |
| Optimización semáforos (datos densidad) | 10 intersecciones × 5% mejora flujo × 0.5 €/veh-hr × 50k veh/día | **9,125 €** |
| Planificación ciclovías (evitar errores) | 1 proyecto/año × 10% ahorro rediseño × 50k € | **5,000 €** |
| **Total beneficios/año** | | **~17,875 €** |

### 5.3 Payback y ROI

| Métrica | Valor |
|---------|-------|
| **Payback** | **~2.8 meses** (4,250 € / 17,875 € × 12) |
| **ROI Año 1** | **320%** |
| **ROI 3 años** | **1,160%** (asumiendo 10% mantenimiento/año) |

---

## 6. Coste de Propiedad (TCO) 3 Años

| Año | CAPEX | OPEX (energía+mantenimiento 10%) | Total Acumulado |
|-----|-------|----------------------------------|-----------------|
| Año 1 | 4,250 € | 425 € | 4,675 € |
| Año 2 | 0 € | 425 € | 5,100 € |
| Año 3 | 0 € | 425 € | 5,525 € |
| **Total 3 años** | **4,250 €** | **1,275 €** | **5,525 €** |

---

## 7. Comparativa: Build vs Buy

| Opción | Coste Inicial | Coste Anual | Flexibilidad | Propiedad IP | Tiempo a Producción |
|--------|---------------|-------------|--------------|--------------|---------------------|
| **Build (este proyecto)** | 4,250 € | 425 € | **Total** | **Propia** | 3 meses (ya completado) |
| Buy: SaaS drone analytics | 0 € | 15,000 €/año | Limitada (API) | Proveedor | 1 mes |
| Buy: On-prem license (ej. DroneDeploy) | 25,000 € | 5,000 €/año | Media | Proveedor | 2 meses |
| Consultoría custom | 50,000 € | 0 € | Alta | Compartida | 6-12 meses |

**Conclusión:** Build es **5-10× más barato** a 3 años, con IP propia y flexibilidad total. Riesgo: mantenimiento interno.

---

## 8. Recomendaciones de Optimización

1. **GPU compartida:** Usar RTX 4060 para múltiples proyectos (contenedores Docker con --gpus) → amortizar 350 €
2. **Spot instances cloud:** Para re-entrenamientos masivos, usar GPU spot (90% descuento) → 0.05 €/época
3. **Quantización INT8:** Reducir 4× tamaño modelo + 2× velocidad en Jetson → postergar compra Orin Nano 16GB
4. **Dataset sintético:** Generar datos augmentados (GAN/simulación) para clases raras → reducir coste recolección real

---

## 9. Resumen para Defensa

| Concepto | Valor |
|----------|-------|
| **Coste tangible total (MVP)** | **~551 €** (excl. horas persona) |
| **Coste con GPU sunk cost** | **~901 €** |
| **Payback proyectado (caso ayuntamiento)** | **< 3 meses** |
| **ROI 3 años** | **> 1000%** |
| **Licencias** | 0 € (todo open source / académico) |
| **Riesgo coste** | Bajo (hardware commodity, software open source) |

---

*Análisis basado en precios de mercado diciembre 2026. Horas persona no contabilizadas por ser trabajo académico individual. Costes de oportunidad de hardware ya disponible (sunk costs) documentados por transparencia.*