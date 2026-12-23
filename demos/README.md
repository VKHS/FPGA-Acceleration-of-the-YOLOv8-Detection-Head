# demos · Programs to watch, that check themselves

Every demo shows one property of the accelerator, says what must hold for it, and checks that. It ends with exit code 0 only if all of it holds, so a demo is a test as well.

| program | what it shows | what it checks |
|---|---|---|
| [`race.py`](race.py) | one photograph, three ways: processor alone, head in the logic, all convolutions in the logic | the same boxes, scores and classes in all three, bit for bit; the known objects; each step faster than the one before |
| [`what_and_where.py`](what_and_where.py) | weights of 3 bits in one branch at a time | class branch: scores change and objects are lost, the corners of all other cells stay the same to the bit; box branch: the reverse |
| [`gate.py`](gate.py) | clocks and candidates while the threshold moves; the head without its gate; an empty picture | higher thresholds return subsets and never cost more; no candidate, no box branch |
| [`live.py`](live.py) | camera, film, folder or a wandering view in the browser, with switches for all of the above | with `--verify N`, every Nth frame against the processor alone |
| [`tour.py`](tour.py) | everything, and one page with the results | all of the above, after the hardware steps of the [smoke test](../pynq/smoke.py) |

On the board, after `python3 pynq/setup_board.py`:

```bash
python3 demos/tour.py                                  # a few minutes; build/demos/tour.html holds everything
python3 demos/race.py --photo street                   # or a picture of your own: --photo holiday.jpg
python3 demos/what_and_where.py --bits 4
python3 demos/live.py --verify 25                      # USB camera; open http://<address of the board>:8000
```

Without a board, add `--simulate`. The logic is then the Verilog of the overlay in Verilator, with frames of 320 × 320 to save time (`--size 640` for the full size). Clocks are exact; the time of the processor comes from the model of
[Chapter 3](../docs/03-processor-only.md#34-how-long-does-it-take) and is marked as such.

```bash
python demos/tour.py --simulate                        # five minutes on a PC
python demos/live.py --photo street --simulate         # the page without board and camera, some seconds per frame
```

**The page of `live.py`** comes from the program itself ([`live.html`](live.html)); it loads nothing from the internet and needs nothing but a browser in the same network. Whoever reaches the port sees the camera and can move the switches. `--host 127.0.0.1` keeps
it on the computer on which it runs.

**The tests of the demos** are in [`tests/test_demos.py`](../tests/test_demos.py): a detector that returns one wrong bit must make them fail.

The photographs are in [`photos/`](photos/README.md), with their authors and licences. [`sim/golden.py`](../sim/golden.py) computes what has to be found in them, with the integer reference, and stores it in [`pynq/golden.json`](../pynq/golden.json).
[Chapter 13](../docs/13-smoke-tests-and-demos.md) shows the demos with their pictures.
