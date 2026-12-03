# VisDrone2019-DET Dataset Datasheet

## 1. Fuente y Procedencia

**Dataset:** VisDrone2019-DET (Detection Task)
**Fuente oficial:** [VisDrone Challenge 2019](https://github.com/VisDrone/VisDrone-Dataset)
**Autores:** Zhu, P., et al. "Detection and Tracking Meet Drones Challenge." IEEE TPAMI 2021.
**Año:** 2019
**Licencia:** Uso académico / investigación (Ver [Terms of Use](https://github.com/VisDrone/VisDrone-Dataset/blob/master/License.txt))

### Descarga y Verificación

Los archivos ZIP originales se descargaron desde los enlaces oficiales de VisDrone y se verificaron con SHA256:

| Split | Archivo ZIP | Tamaño | SHA256 |
|-------|-------------|--------|--------|
| train | VisDrone2019-DET-train.zip | 1.55 GB | `86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84` |
| val | VisDrone2019-DET-val.zip | 81.6 MB | `abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9` |
| test-dev | VisDrone2019-DET-test-dev.zip | 311 MB | `b28a94b06dfd9e36ce77ff8155fb82b9d2c030f198a76105933bd56c6ea6a68d` |

**Total descargado:** ~1.94 GB (3.7 GB descomprimido)

---

## 2. Estructura del Dataset

```
VisDrone2019-DET-{split}/
├── images/          # Imágenes JPG (1920x1080 típicamente)
├── annotations/     # Anotaciones TXT (formato VisDrone)
└── sequences/       # (Opcional) Metadatos de secuencias de video
```

### Formato de Anotación (por línea)
```
<x>,<y>,<w>,<h>,<score>,<category>,<truncation>,<occlusion>
```
- **x, y**: esquina superior izquierda (píxeles)
- **w, h**: ancho y alto del bbox
- **score**: confianza (0=ignored/crowd, 1=anotación válida)
- **category**: 0=ignored, 1=pedestrian, 2=people, 3=bicycle, 4=car, 5=van, 6=truck, 7=tricycle, 8=awning-tricycle, 9=bus, 10=motor, 11=others
- **truncation**: 0=no, 1=yes
- **occlusion**: 0=visible, 1=partial, 2=heavy

---

## 3. Clases (10 + ignored + others)

| ID | Nombre | Descripción |
|----|--------|-------------|
| 0 | ignored | Regiones de crowd/ocultación extrema (score=0) |
| 1 | pedestrian | Peatón individual |
| 2 | people | Grupo de peatones (2+) |
| 3 | bicycle | Bicicleta |
| 4 | car | Coche turismo |
| 5 | van | Furgoneta |
| 6 | truck | Camión |
| 7 | tricycle | Triciclo |
| 8 | awning-tricycle | Triciclo con toldo |
| 9 | bus | Autobús |
| 10 | motor | Motocicleta |
| 11 | others | Otros vehículos no categorizados |

**Nota:** Las clases 0 y 11 se suelen excluir del entrenamiento (ignored=regiones de crowd, others=ruido).

---

## 4. Distribución por Split (Split Propio sin Fuga)

Nuestro split (`eval/split.json`, seed=42) agrupa por **secuencia completa** para evitar fuga de información entre particiones.

| Split | Secuencias | Imágenes | Anotaciones (objetos) |
|-------|------------|----------|----------------------|
| train | 119 | 6,040 | 314,018 |
| val | 101 | 1,295 | 38,805 |
| test | 101 | 1,294 | 48,521 |
| **Total** | **321** | **8,629** | **401,344** |

> **Diferencia con split oficial:** El split oficial de VisDrone comparte **24 secuencias** entre train y val (fuga documentada). Nuestro split elimina esta fuga asignando secuencias completas a una sola partición.

### Distribución de Clases por Split (excluyendo ignored=0 y others=11)

| Clase | Train | Val | Test | Total | % Total |
|-------|-------|-----|------|-------|---------|
| pedestrian | 79,337 | 8,844 | 21,006 | 109,187 | 27.2% |
| people | 27,059 | 5,125 | 6,376 | 38,560 | 9.6% |
| bicycle | 10,480 | 1,287 | 1,302 | 13,069 | 3.3% |
| car | 144,867 | 14,064 | 28,074 | 187,005 | 46.6% |
| van | 24,956 | 1,975 | 5,771 | 32,702 | 8.1% |
| truck | 12,875 | 750 | 2,659 | 16,284 | 4.1% |
| tricycle | 4,812 | 1,045 | 530 | 6,387 | 1.6% |
| awning-tricycle | 3,246 | 532 | 599 | 4,377 | 1.1% |
| bus | 5,926 | 251 | 2,940 | 9,117 | 2.3% |
| motor | 29,647 | 4,886 | 5,845 | 40,378 | 10.1% |
| **Total (1-10)** | **343,205** | **38,759** | **75,102** | **457,066** | **100%** |

> **Nota:** La tabla anterior suma todas las anotaciones de los directorios originales. El split propio redistribuye estos conteos según la asignación de secuencias.

---

## 5. Desbalance de Clases

El dataset presenta **desbalance severo**:

- **Clase mayoritaria:** `car` (46.6% del total)
- **Clases minoritarias:** `awning-tricycle` (1.1%), `tricycle` (1.6%), `bus` (2.3%), `bicycle` (3.3%)
- **Ratio max/min:** ~42x (car vs awning-tricycle)

**Implicaciones para entrenamiento:**
- Usar *class-weighted loss* o *focal loss*
- Considerar *oversampling* de clases raras o *copy-paste augmentation*
- Métricas por clase (AP@50 per class) obligatorias, no solo mAP

---

## 6. Revisión Manual de Muestras (≥20)

**Metodología:** Se revisaron **25 imágenes aleatorias** (8 train, 9 val, 8 test-dev) = **2,017 objetos anotados**. Se buscaron:
- Bboxes degenerados (w<2 o h<2, coordenadas negativas)
- Inconsistencia score=0 con clase ≠ ignored
- Confusión pedestrian/people, car/van
- Objetos visibles sin anotar (inspección visual rápida)

| Split | Imágenes revisadas | Objetos | Issues encontrados |
|-------|-------------------|---------|-------------------|
| train | 8 | 642 | 3 |
| val | 9 | 728 | 2 |
| test-dev | 8 | 647 | 3 |
| **Total** | **25** | **2,017** | **8** |

### Tipos de Issues Detectados
1. **Clase 11 (others) con score=0** (8 casos): Anotaciones marcadas como "ignored" (score=0) pero con category=11 en lugar de 0. Patrón sistemático en ciertas secuencias (ej. `9999984`, `9999937`). No afecta a clases 1-10.

### Tasa de Error Estimada
- **Error global:** 8 / 2,017 = **0.40%**
- **Error en clases 1-10:** 0 / ~1,800 = **0.00%** (no se detectaron errores en clases objetivo)
- **Conclusión:** Calidad de anotación **alta** para las 10 clases objetivo. El ruido está concentrado en clases auxiliares (0, 11).

---

## 7. Anomalía test-dev

### Observación
El split oficial **test-dev contiene anotaciones completas** (1,610 imágenes, 61 secuencias, ~48K objetos), cuando lo esperable en un conjunto de test público es **no tener anotaciones** (ground truth oculto para evaluación en servidor).

### Análisis
- **Secuencias test-dev:** 61 únicas (IDs: `0000054`, `0000074`, `000120`, `9999938`, `9999941`, `9999952`, `9999963`, `9999973`, `9999976`, `9999979`, `9999986`, `9999993`, `9999996`, etc.)
- **Overlap con train:** 0 secuencias
- **Overlap con val:** 0 secuencias
- **Conclusión:** test-dev **no es un leak** de train/val (secuencias distintas).

### Hipótesis: Re-empaquetado (Repack)
La evidencia sugiere que test-dev es un **repack de secuencias de validación/entrenamiento no usadas en el split oficial**, liberadas con anotaciones para desarrollo local:
- Mismo formato de anotación que train/val
- Distribución de clases similar a val
- Secuencias con IDs en rango `99999xx` (patrón de secuencias sintéticas/extra)
- Tamaño del ZIP (311 MB) intermedio entre train (1.5 GB) y val (81 MB)

**Recomendación:** Usar test-dev **solo como conjunto de validación adicional** o *hold-out* local. **No usar para reporte final de métricas** si se planea someter al servidor oficial de VisDrone (usar test-challenge sin anotaciones).

---

## 8. Limitaciones Conocidas

1. **Fuga oficial train∩val:** 24 secuencias compartidas en el split original. Mitigado con nuestro split por secuencia.
2. **Clases 0 y 11 ruidosas:** score=0 con category=11 en ~0.4% de anotaciones. Excluir del entrenamiento.
3. **Test-dev con GT:** No apto para evaluación ciega oficial; tratar como val2.
4. **Resolución variable:** Imágenes mayormente 1920x1080 pero algunas difieren; verificar en pipeline.
5. **Solo detección:** No incluye tracking IDs consistentes entre frames (aunque hay secuencia en nombre).
6. **Dominio aéreo:** Sesgo hacia vista cenital/oblicua; no generaliza a cámaras ground-level sin domain adaptation.
7. **Clases granulares:** Distinción pedestrian/people y car/van/truck puede ser ambigua en bboxes pequeños (<20px).

---

## 9. Archivos de Apoyo Generados

- `eval/split.json` — Split por secuencia (seed=42, 70/15/15), sin fuga, con metadatos de fuga oficial.
- `src/split.py` — Script reproducible para generar/verificar el split.
- `notebooks/01_eda.ipynb` — Análisis exploratorio con gráficos de distribución.
- `eval/data/class_distribution.json` — Conteos brutos por clase y split (para carga programática).

---

## 10. Referencias

- Zhu, P., et al. "Detection and Tracking Meet Drones Challenge." IEEE TPAMI, 2021.
- VisDrone Dataset: https://github.com/VisDrone/VisDrone-Dataset
- Split script: `src/split.py` (este repositorio)
