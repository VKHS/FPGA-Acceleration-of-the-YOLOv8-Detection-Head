# figures

| folder | content | script |
|---|---|---|
| `diagrams/` | block diagrams and the figures of the running example | `overview.py`, `diagrams_system.py`, `diagrams_ps.py`, `diagrams_pl.py`, `diagrams_flow.py`, `diagrams_overlay.py` |
| `results/` | plots of the files in [`results/`](../results/README.md); pictures of the first layer | `results.py`, `first_layer.py` |

`scripts/example_data.py` runs the example photograph (COCO 301421) through the reference and the Verilog and stores its maps; run it first. `scripts/style.py` holds sizes, colours and the drawing kit; it
reports every text that does not fit its box. Colours mean the same everywhere: blue the box branch, orange the class branch, green the logic, violet the processor.

```bash
python figures/scripts/example_data.py
python figures/scripts/diagrams_pl.py datapath             # one figure, or all without an argument
python figures/scripts/results.py precision_bits
```

Photographs: COCO val2017, CC BY 2.0, [credits](../docs/references.md#photographs).
