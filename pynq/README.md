# pynq · the program of the processor

Python on the processing system (PS) of the PYNQ-Z2. It loads the overlay, gives the logic (PL) one layer after the other, either the 18 of the detection head or all of the network, and turns the candidates that come back into detections.

| file | content |
|---|---|
| `smoke.py` | **does the board work?** thirteen steps from one register to photographs, and a report; `--hardware` needs no weights |
| `setup_board.py` | run once: compiles the C++ engine, downloads weights and COCO8, writes `files/` |
| `y8pynq.py` | `Board` (bitstream, clock, registers, memory), `Channel` (one DMA direction), `Accelerator` (one layer, reset, state), `HeadAccelerator` (18 layers), `Detector` (a frame) |
| `y8network.py` | `NetworkAccelerator`: the layers in front of the head as well, and what lies between them |
| `run.py` | command line: photographs, or a dataset with times and accuracy; `--logic head` or `all`, `--size 640` or `320` |
| `measure.py` | the loop over a dataset, as a function |
| `export_program.py` | layer headers of the accelerator and model file of the engine, from the weights |
| `draw.py` | boxes and names on a photograph |
| `golden.json` | what has to be found in the photographs of [`demos/photos/`](../demos/photos/README.md), from the integer reference |
| `notebooks/1_first_layer.ipynb` | eight 3 × 3 filters on a drawn picture: registers, memory, packet |
| `notebooks/2_simple_coco8.ipynb` | eight photographs, step by step, with and without the logic |
| `notebooks/3_medium_datasets.ipynb` | COCO128, VOC2007, COCO val2017; threshold against time |

```bash
python3 pynq/smoke.py --hardware                               # ten seconds, straight after git clone
python3 pynq/setup_board.py
python3 pynq/smoke.py
python3 pynq/run.py --dataset coco8 --processor --logic all
```

Things to watch are in [`demos/`](../demos/README.md). Only `Board` needs the `pynq` package. With `Y8_SIMULATE=1` in the environment (or `--simulate`) everything else runs unchanged on a PC, against the Verilog of the overlay in
[`sim/board.py`](../sim/board.py); the outputs in the notebooks come from there. [Chapter 11](../docs/11-system.md) explains the transfers, [chapter 12](../docs/12-board.md) the steps on the board.
