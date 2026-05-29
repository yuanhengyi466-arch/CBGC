# CBGC Model Code

This repository contains the model-side implementation of Counterfactual
Boundary Geometry Consensus (CBGC): the two expert networks and the
inference-time consensus module.

## Contents

- `cbgc/model.py`: AFBT mask expert, SDF geometry expert and default model factory.
- `cbgc/consensus.py`: inference-time CBGC arbitration module.

## Install

```bash
pip install torch segmentation-models-pytorch
```

`segmentation-models-pytorch` is only required when using the default Unet++
backbone factory. You can also pass any custom backbone that returns segmentation
logits of shape `[B, C, H, W]`.

## Minimal Usage

```python
import torch
from cbgc import CBGCConfig, CounterfactualBoundaryGeometryConsensus, create_cbgc_models

afbt, sdf = create_cbgc_models(num_classes=1, encoder_weights=None)
model = CounterfactualBoundaryGeometryConsensus(
    afbt,
    sdf,
    num_classes=1,
    config=CBGCConfig(base_weight=0.5, bias=0.0, repair_scale=0.0),
)

x = torch.randn(1, 3, 128, 128)
logits = model(x)
print(logits.shape)
```

## Notes

The model accepts normalized three-channel 2D inputs. For binary segmentation,
`num_classes=1` and the returned logits can be passed through `torch.sigmoid`.
For multi-class segmentation, set `num_classes` to the number of classes and use
`torch.softmax` over channel dimension.
