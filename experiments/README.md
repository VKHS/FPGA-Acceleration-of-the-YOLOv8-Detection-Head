# experiments · the studies

Every script writes one JSON file per dataset into [`results/`](../results/README.md). Datasets are downloaded on first use.

| script | question | chapter |
|---|---|---|
| `calibrate.py`, `calibrate_full.py` | ranges of all tensors on 128 images of VOC2007 trainval | [4](../docs/04-fixed-point.md) |
| `float_reference.py` | accuracy of the floating-point reference | [1](../docs/01-yolov8.md), [10](../docs/10-results.md) |
| `check_official.py`, `check_ap.py` | is the reference the published network, is the AP that of `pycocotools`? | [1](../docs/01-yolov8.md) |
| `precision_study.py` | weights, activations, logits, table and distance, one at a time and together (143 settings in one pass) | [8](../docs/08-precision.md) |
| `full_network.py` | integer head, and integer arithmetic from pixels to boxes, at any input size | [10](../docs/10-results.md) |
| `candidate_study.py` | confidence threshold, candidate limit, clocks of the gated head for every image | [7](../docs/07-decoding-and-gating.md) |
| `accumulator_bounds.py` | a proof that the accumulators cannot overflow | [4](../docs/04-fixed-point.md) |
| `ps_profile.py` | where the Cortex-A9 spends its time; `--only between`: what is left for it when all convolutions run in the logic | [3](../docs/03-processor-only.md), [11](../docs/11-system.md) |
| `post_profile.py` | what NMS on the accelerator's records costs the Cortex-A9 | [7](../docs/07-decoding-and-gating.md) |
| `strategies.py` | what each hardware technique is worth | [5](../docs/05-strategies.md) |
| `system.py` | frame time of every split between processor and logic | [11](../docs/11-system.md) |

```bash
python experiments/full_network.py coco8:640             # simple: 8 images, seconds
python experiments/full_network.py coco128:640           # small: 128 images, a minute
python experiments/full_network.py coco2017val:640       # medium: 5,000 images, ten minutes on two cores
```

The precision study works in blocks of 100 images and keeps every finished block in `build/studies` (about 3 GB for COCO val2017). An interrupted study goes on where it stopped.
