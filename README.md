# YOLOv1 Object Detection — From Scratch

A complete PyTorch implementation of **You Only Look Once v1** ([Redmon et al., 2016](https://arxiv.org/abs/1506.02640)), built entirely from scratch. The project covers every stage of the detection pipeline — custom data loading, ground-truth encoding, multi-part loss computation, training loop, and mAP evaluation — with a pretrained ResNet50 backbone for faster convergence.

---

## Results

| Metric | Score |
|---|---|
| mAP@50 | **0.455** |
| mAP@50:95 | 0.183 |
| mAR@100 | 0.277 |
| Best conf threshold | 0.10 |

---

## Architecture

The model follows the original YOLO v1 paper with the following modifications:

- **Backbone**: Pretrained ResNet50 (replaces the original Architecture for faster convergence)
- **Head**: Two fully connected layers (backbone output → 4096 → 7×7×30)
- **Output**: 7×7 grid, 2 bounding boxes per cell, 20 classes → shape `(B, 7, 7, 30)`
- **Regularization**: BatchNorm after every conv block, Dropout (p=0.5) after FC1

```
Input (448×448×3)
    └─ ResNet50 backbone (pretrained)
    └─ FC1: 25088 → 4096 + LeakyReLU(0.1) + Dropout(0.5)
    └─ FC2: 4096 → 1470
    └─ Reshape: (B, 7, 7, 30)
```

Each cell predicts:
```
[x, y, w, h, conf]  ×2 boxes  +  [class_0, ..., class_19]
```

---

## Loss Function

Multi-part MSE loss following the original paper:

```
L = λ_coord × (L_xy + L_wh)  +  L_obj  +  λ_noobj × L_noobj  +  L_class

λ_coord = 5.0
λ_noobj = 0.5
```

| Term | Description |
|---|---|
| `L_xy` | MSE on cell-relative (x, y) for responsible box |
| `L_wh` | MSE on √w, √h for responsible box |
| `L_obj` | MSE on confidence vs IoU target (responsible box, obj cells) |
| `L_noobj` | MSE on confidence vs 0 (both boxes, no-obj cells) |
| `L_class` | MSE on one-hot class vector (obj cells only) |


---

## Dataset

**Pascal VOC 2007 + 2012** combined (~16,500 training images, 20 classes)

Ground truth format per cell: `[Δx, Δy, w, h, conf, one_hot_class×20]`


---

## References

- [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640) — Redmon et al., CVPR 2016
- [Pascal VOC Dataset](http://host.robots.ox.ac.uk/pascal/VOC/)
---
