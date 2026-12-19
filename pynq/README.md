# pynq · the program of the processor

Python on the processing system (PS) of the PYNQ-Z2. It loads the overlay, computes backbone and neck, hands the feature maps to the logic (PL), and turns the candidates that come back into detections.

| file | content |
|---|---|
| `setup_board.py` | run once: compiles the C++ engine, downloads weights and COCO8, writes `files/` |
| `y8pynq.py` | `Board` (bitstream, clock, registers, memory), `Channel` (one DMA direction), `HeadAccelerator` (18 layers), `Detector` (a frame) |
| `run.py` | command line: photographs, or a dataset with times and accuracy |
| `measure.py` | the loop over a dataset, as a function |
| `export_program.py` | layer headers of the accelerator and model file of the engine, from the weights |
| `notebooks/1_first_layer.ipynb` | eight 3 × 3 filters on a drawn picture: registers, memory, packet |
| `notebooks/2_simple_coco8.ipynb` | eight photographs, step by step, with and without the logic |
| `notebooks/3_medium_datasets.ipynb` | COCO128, VOC2007, COCO val2017; threshold against time |

```bash
python3 pynq/setup_board.py
python3 pynq/run.py --dataset coco8 --processor
```

Only `Board` needs the `pynq` package. With `Y8_SIMULATE=1` in the environment (or `run.py --simulate`) everything else runs unchanged on a PC, against the Verilog of the overlay in
[`sim/board.py`](../sim/board.py); the outputs in the notebooks come from there. [Chapter 11](../docs/11-system.md) explains the transfers, [chapter 12](../docs/12-board.md) the steps on the board.
