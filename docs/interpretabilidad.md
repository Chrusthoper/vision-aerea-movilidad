# Interpretabilidad: Grad-CAM y Activation Maps en YOLOv8

**Modelo:** YOLOv8n fine-tuned on VisDrone2019-DET  
**Técnica principal:** Grad-CAM++ (generalización de Grad-CAM para arquitecturas multi-cabeza)  
**Técnica complementaria:** Feature Pyramid Activation Maps (P3/P4/P5)  
**Estado:** Borrador — implementación en `src/interpretability.py` (pendiente)

---

## 1. Justificación de la técnica

### 1.1 Por qué Grad-CAM++ en YOLO

| Requisito | Grad-CAM | Grad-CAM++ | Score-CAM | Ablation-CAM |
|-----------|----------|------------|-----------|--------------|
| **Sin re-entrenamiento** | ✅ | ✅ | ✅ | ✅ |
| **Compatible YOLO (multi-head: cls+reg+obj)** | Parcial | ✅ (pesos por canal por cabeza) | ✅ | ✅ |
| **Localización precisa cajas pequeñas** | Media | **Alta** (pondera canales discriminativos) | Alta | Media |
| **Coste computacional** | 1 forward + 1 backward | 1 forward + 1 backward | K forwards (lento) | 1 forward + 1 backward |
| **Implementación Ultralytics** | `model.model[-1].cv2/3/4` | Requiere hook en neck/head | Disponible | Disponible |

**Decisión:** Grad-CAM++ sobre la **capa de cuello (neck) P4** (stride 16, 40×40 @ 640 input) — mejor trade-off resolución/semántica para objetos pequeños (60% < 32² px).

### 1.2 Arquitectura YOLOv8n y puntos de hook

```
Input 640×640
    │
    ▼
Backbone (CSPDarknet)
    ├── P3 (stride 8)  80×80  ──► Head detection (small objects)
    ├── P4 (stride 16) 40×40  ──► Head detection (medium objects)  ← GRAD-CAM++ AQUÍ
    └── P5 (stride 32) 20×20  ──► Head detection (large objects)
    │
    ▼
Neck (PAN-FPN) — fusión P3↔P4↔P5
    │
    ▼
Head (Decoupled: cls + reg + obj)
    ├── cls: 10 clases × (80×80 + 40×40 + 20×20) anchors
    ├── reg: 4 coords (ltrb / xywh) × anchors
    └── obj: 1 objectness × anchors
```

**Capas objetivo para hooks:**
- `model.model[15]` — salida neck P4 (Conv, 256 ch, 40×40)
- `model.model[18].cv2` — head cls P4 (Conv, 10 ch, 40×40) — *alternativa más semántica*

---

## 2. Metodología Grad-CAM++ en YOLO

### 2.1 Formulación matemática

Para una predicción específica (clase `c`, caja `b` en stride 16/P4):

```
L_c,b = score_cls[c] × score_obj  (score combinado clase + objectness)

α_k^c = ∂²L_c,b / ∂A_k² / (2 × ∂²L_c,b / ∂A_k² + Σ_ij A_k_ij × ∂³L_c,b / ∂A_k³)

w_k^c = Σ_ij ReLU(∂L_c,b / ∂A_k_ij) × α_k^c

GradCAM++_c,b = ReLU(Σ_k w_k^c × A_k)
```

Donde `A_k` = mapa de activación canal `k` en P4 (40×40).

### 2.2 Adaptación a cabeza desacoplada (decoupled head)

YOLOv8 usa **decoupled head**: clasificación y regresión separadas. Grad-CAM++ se aplica solo a **rama de clasificación** (`cls`), no a regresión (`reg`) ni objectness (`obj`) aislados.

**Score objetivo por predicción:**
```python
# Para cada predicción filtrada por NMS (clase c, bbox b, conf > thr)
cls_score = pred_cls[..., c]           # (H, W) logits clase c en P4
obj_score = pred_obj.sigmoid()         # (H, W) objectness
target_score = (cls_score * obj_score).max()  # máximo espacial → escalar
```

### 2.3 Implementación práctica (pseudocódigo)

```python
import torch
import torch.nn.functional as F
from ultralytics import YOLO

model = YOLO("best.pt")
model.model.eval()

# 1. Registrar hook en P4 neck (capa 15 en YOLOv8n)
activations = {}
gradients = {}

def forward_hook(module, input, output):
    activations['P4'] = output.detach()  # (1, 256, 40, 40)

def backward_hook(module, grad_input, grad_output):
    gradients['P4'] = grad_output[0].detach()  # (1, 256, 40, 40)

hook_fwd = model.model[15].register_forward_hook(forward_hook)
hook_bwd = model.model[15].register_full_backward_hook(backward_hook)

# 2. Forward pass
img = preprocess(frame)  # (1, 3, 640, 640)
preds = model.model(img)  # lista [P3, P4, P5] heads

# 3. Para cada predicción NMS (clase c, bbox b):
for pred in non_max_suppression(preds, conf_thres=0.25)[0]:
    c = int(pred[5])  # clase
    # Score combinado en P4 (stride 16)
    cls_logits_p4 = preds[1][0, c]      # (40, 40) logits clase c en P4
    obj_logits_p4 = preds[1][0, -1]     # (40, 40) objectness en P4 (último canal head)
    target = (cls_logits_p4 * obj_logits_p4.sigmoid()).max()
    
    # 4. Backward
    model.zero_grad()
    target.backward(retain_graph=True)
    
    # 5. Grad-CAM++ weights
    grads = gradients['P4'][0]          # (256, 40, 40)
    acts  = activations['P4'][0]        # (256, 40, 40)
    
    # Grad-CAM++ alpha
    grads2 = grads ** 2
    grads3 = grads ** 3
    sum_acts = acts.sum(dim=(1,2), keepdim=True)  # (256, 1, 1)
    alpha = grads2 / (2 * grads2 + sum_acts * grads3 + 1e-8)
    alpha = alpha.clamp(min=0)
    
    weights = (alpha * grads.relu()).sum(dim=(1,2))  # (256,)
    
    # 6. Mapa de calor
    cam = (weights[:, None, None] * acts).sum(dim=0)  # (40, 40)
    cam = F.relu(cam)
    cam = cam / (cam.max() + 1e-8)
    
    # 7. Resize a imagen original + overlay
    cam_resized = resize(cam.numpy(), (640, 640))
    overlay = apply_colormap(cam_resized, frame)
    
    yield pred, overlay

hook_fwd.remove()
hook_bwd.remove()
```

---

## 3. Qué se visualiza

### 3.1 Grad-CAM++ por predicción (clase + caja)

| Visualización | Qué muestra | Uso |
|---------------|-------------|-----|
| **Heatmap superpuesto** | Regiones de imagen que activan la predicción de *esa clase* en *esa caja* | Validar que modelo "mira" al objeto, no al fondo/contexto |
| **Heatmap solo P4** | Atención a nivel stride 16 (40×40) | Diagnóstico objetos medianos (coches, furgonetas) |
| **Comparativa P3 vs P4 vs P5** | Qué nivel de pirámide detecta cada tamaño | Verificar small objects → P3, large → P5 |

### 3.2 Activation Maps por pirámide (Feature Pyramid Visualization)

Sin backward pass — solo forward — para análisis global:

```python
# Extraer P3, P4, P5 del neck
with torch.no_grad():
    feats = model.model[:16](img)  # hasta neck output
    P3, P4, P5 = feats[0], feats[1], feats[2]  # (1, 256, 80, 80), (40, 40), (20, 20)

# Canal promedio por nivel (activación media)
for name, feat in [("P3", P3), ("P4", P4), ("P5", P5)]:
    act_mean = feat[0].mean(dim=0).cpu().numpy()  # (H, W)
    act_max  = feat[0].max(dim=0).values.cpu().numpy()
    # Resize + overlay → qué regiones "activan" la red en cada escala
```

**Interpretación:**
- **P3 (80×80):** Bordes, texturas finas, peatones/bicicletas lejanos
- **P4 (40×40):** Formas vehiculares, coches, furgonetas, camiones
- **P5 (20×20):** Contexto global, vehículos grandes (bus, truck), layout escena

### 3.3 Casos de uso diagnósticos

| Problema | Qué buscar en Grad-CAM++ | Acción |
|----------|--------------------------|--------|
| **FP: toldo → `awning-tricycle`** | Heatmap en tejado/toldo, no en vehículo | Añadir hard negatives toldos; aug cutout |
| **FN: peatón lejano** | P3 activación dispersa, P4/P5 nada | Multi-scale inference; head P3 más ancho |
| **FP: reflexión coche** | Heatmap en cristal, no en carrocería | Polarización datos; filtro polarizado físico |
| **Confusión `pedestrian` vs `people`** | Heatmaps idénticos → clases indistinguibles | Fusionar clases; loss label smoothing |

---

## 4. Integración en pipeline de evaluación

### 4.1 Script: `src/interpretability.py`

```bash
# Generar heatmaps para val set (muestra 100 imgs)
python src/interpretability.py \
    --weights best.onnx \
    --source data/visdrone/val/images \
    --output eval/gradcam/ \
    --max-images 100 \
    --stride 16 \
    --method gradcampp
```

**Salida:**
```
eval/gradcam/
├── P4_gradcampp/
│   ├── img_001_pred_0_car_0.87.jpg
│   ├── img_001_pred_1_pedestrian_0.42.jpg
│   └── ...
├── P3_activation_mean/
├── P4_activation_mean/
├── P5_activation_mean/
└── index.html  # galería navegable
```

### 4.2 Cuantitativo: IoU Grad-CAM vs GT

Para validar que la explicación apunta al objeto real:

```
IoU_explicación = IoU(heatmap_thresh > 0.5, GT_bbox)
```

- **Target:** IoU_explicación > 0.5 para TP; < 0.2 para FP claros
- **Métrica:** `mean_IoU_explicación_TP`, `mean_IoU_explicación_FP`

---

## 5. Limitaciones de la interpretabilidad en YOLO

| Limitación | Impacto | Mitigación |
|------------|---------|------------|
| **Anclas múltiples por celda** | Una celda P4 puede tener varias predicciones (clases/tamaños) | Filtrar por NMS primero; Grad-CAM por predicción NMS |
| **Head desacoplado** | Grad-CAM en `cls` ignora `reg` — caja predicha puede no alinearse con heatmap | Visualizar también offset regression (pred_box - anchor) |
| **Stride 16 = 40×40** | Resolución gruesa para objetos < 32 px (1-2 px en heatmap) | Complementar con P3 (stride 8) para small objects |
| **No causalidad** | Grad-CAM = correlación, no causalidad | Combinar con ablation studies (occlusion sensitivity) |
| **Coste backward por predicción** | Lento para muchas cajas/frame | Cachear gradientes; batch backward; solo top-K pred |

---

## 6. Referencias y Recursos

- **Grad-CAM++:** Chattopadhyay et al., "Grad-CAM++: Improved Visual Explanations for Deep CNNs", WACV 2018
- **YOLOv8 Architecture:** Ultralytics docs, `ultralytics/nn/tasks.py` (DetectionModel)
- **Decoupled Head:** Zhang et al., "YOLOv6: A Single-Stage Object Detection Framework for Industrial Applications", 2022
- **Implementation reference:** `torchcam` library, `pytorch-grad-cam` (Jacob Gildenblat)
- **VisDrone specific:** `eval/interpretability.ipynb` (notebook planeado con análisis por clase/tamaño)

---

## 7. Próximos pasos (Implementation Checklist)

- [ ] `src/interpretability.py` — Grad-CAM++ P4 + activation maps P3/P4/P5
- [ ] `eval/gradcam/` — generar para 100 imgs val + 50 OOD
- [ ] `eval/interpretability.ipynb` — análisis cuantitativo (IoU explicación vs GT)
- [ ] Integrar en `docs/figuras/` heatmaps representativos (TP, FP, FN por tipo)
- [ ] Añadir galería HTML interactiva (`index.html` con filtro por clase/tipo error)

---

*Documento técnico — actualizar cuando `src/interpretability.py` exista y produzca resultados reales.*