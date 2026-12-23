# ps · YOLOv8n on the Cortex-A9

| file | content |
|---|---|
| `engine.h`, `engine.cpp` | model file, operations, threads, post-processing |
| `glue.h`, `glue.cpp` | what is left when all convolutions run in the logic: pixels, maxima, upsamplings, with NEON |
| `kernels.h` | inner loops: hand-scheduled NEON for 8-bit integers, intrinsics for floating point, portable versions |
| `main.cpp` | command line program |
| `capi.cpp` | C interface for Python, used by [`pynq/y8pynq.py`](../pynq/README.md) |
| `profile/` | processor model: `tbcount.c` (QEMU plugin: block counts, cache simulation), `a9model.py` (pipeline of the Cortex-A9) |

```bash
python -m y8head.export_ps                                             # model files, see also pynq/export_program.py
python sim/test_ps.py --images 2                                       # cross-compiled, in QEMU, against the reference
g++ -O3 -mcpu=cortex-a9 -mfpu=neon -std=c++17 -pthread ps/engine.cpp ps/glue.cpp ps/main.cpp -o y8ps      # on the board
./y8ps yolov8n_int8.bin frame.rgb --threads 2 --repeat 5
```

**Profile.** QEMU's user-mode emulator has to be built with plugins, which distributions leave out:

```bash
tar xf qemu-8.2.2.tar.xz && mkdir qemu-build && cd qemu-build
../qemu-8.2.2/configure --target-list=arm-linux-user --enable-plugins --disable-install-blobs && make -j4
gcc -O2 -shared -fPIC -I../qemu-8.2.2/include/qemu $(pkg-config --cflags glib-2.0) ../ps/profile/tbcount.c -o ../build/ps/libtbcount.so
QEMU_ARM=$PWD/qemu-arm python experiments/ps_profile.py
```

[Chapter 3](../docs/03-processor-only.md) explains the engine and the model.
