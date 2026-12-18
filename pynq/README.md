# pynq · the board side

| file | runs on | content |
|---|---|---|
| `export_program.py` | PC | writes `build/board/`: the 18 layer headers and the model file of the processor engine |
| `y8pynq.py` | board | `HeadAccelerator` (DMA registers, buffers, 18 layers) and `Detector` (pixels to boxes) |

The driver does not import `pynq` itself; it gets the DMA's registers and the allocator from the caller. [`sim/test_system.py`](../sim/test_system.py) passes simulated ones, so the file that
runs on the board is the file that is tested. [Chapter 11](../docs/11-system.md) explains the transfers, [chapter 12](../docs/12-board.md) the steps on the board.
