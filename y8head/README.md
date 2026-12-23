# y8head · the reference

The Python package that defines what every implementation has to compute. Numpy, ONNX Runtime and OpenCV are enough; the hot loops
are in [`csrc/y8core.cpp`](../csrc/y8core.cpp), compiled with `g++` on first use.

| file | content |
|---|---|
| `weights.py` | downloads `yolov8n.pt`, checks its SHA-256, reads it with a restricted unpickler, folds the batch normalisation |
| `graph.py` | YOLOv8n as one flat list of operations; tables of shapes, weights and multiply-accumulates |
| `onnx_model.py` | floating-point reference: *pixels → P3, P4, P5* and *P3, P4, P5 → logits* |
| `quant.py` | calibration, integer layers, the two branches at any precision, the box decoder |
| `fullnet.py` | the whole network in 8 bits, with shared buffers |
| `program.py` | the packet format of the accelerator, weight layout, candidate records, the expected result of every layer |
| `network_program.py` | backbone and neck for the accelerator: 51 packets, channel ranges, shared buffers, additions as layers |
| `perf.py` | clock counts, equal to the RTL simulation |
| `evaluate.py` | detection with NMS, average precision |
| `data.py` | COCO8, COCO128, VOC2007, COCO val2017: download, annotations, letterbox |
| `core.py` | ctypes bindings of the C++ core |
| `export_ps.py` | model file of the ARM engine |

```python
from y8head import data
from y8head.onnx_model import FloatReference
from y8head.quant import Bits, Calibration, build_branch

ds  = data.load("coco8")
ref = FloatReference()
f   = ref.features(data.to_input(data.read_image(ds.images[0])[0]))         # P3, P4, P5
cls = build_branch("cls", Bits(w=4), Calibration.load())                    # class branch with 4-bit weights
z   = cls.run(f)                                                            # 8,400 x 80 integer logits
```
