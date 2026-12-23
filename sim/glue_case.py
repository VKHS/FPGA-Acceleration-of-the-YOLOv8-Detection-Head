"""The processor's work between the layers, taken out of one frame: inputs and results of all six operations in one file.

ps/main.cpp --glue runs the file. sim/test_ps.py uses it to check the NEON code of ps/glue.cpp in QEMU, experiments/ps_profile.py
to find out how long a Cortex-A9 needs for it. Everything has the shapes and the gaps between channels of the real maps.
"""
from vectors import np

from y8head.network_program import CONV, IMAGE_PITCH, network_program

PIXELS = 3                                                                # the other kinds are those of y8head/network_program.py


def glue_case(net, frame, path):
    """`net`: IntNetwork, `frame`: size x size x 3 bytes. Returns the number of operations.

    File, 32-bit integers: count; then per operation kind, channels, pitch of the input, pitch of the output, n, bytes of the
    input, bytes of the output. Then the data, 64-bit aligned: input, output before, output after, operation by operation.
    """
    maps, plan, size = {}, network_program(net), len(frame)
    net.run(frame, maps)
    rng = np.random.default_rng(0)
    pitch, stride = plan["buffers"][:, 0].tolist(), plan["buffers"][:, 1].tolist()
    memory = [rng.integers(0, 256, ((size // s) ** 2, p), np.uint8) for p, s in zip(pitch, stride)]      # all buffers, noise at first
    head, data = [], []

    def view(v):
        """The buffer turned so that the view starts in its first column."""
        b, first, _ = plan["views"][v].tolist()
        return np.roll(memory[b], -first, 1)

    def operation(kind, channels, n, a, y, result):
        after = y.copy()
        after[:, :channels] = 0
        after[:, :result.shape[2]] = result.reshape(-1, result.shape[2])
        before = after.copy()
        before[:, :channels] = 0xA5                                       # the other columns must stay as they are
        head.append((kind, channels, a.shape[1], y.shape[1], n, a.size, y.size))
        data.extend((a, before, after))

    operation(PIXELS, IMAGE_PITCH, size, np.ascontiguousarray(frame).reshape(-1, 3), view(0), frame)
    for (kind, _, a, y), name in zip(plan["steps"].tolist(), plan["names"].tolist()):
        number, first, channels = plan["views"][y].tolist()
        result = maps[name]
        if kind != CONV:
            operation(kind, channels, size // stride[plan["views"][a][0]], view(a), view(y), result)
        memory[number][:, first:first + channels] = 0
        memory[number][:, first:first + result.shape[2]] = result.reshape(-1, result.shape[2])
    with open(path, "wb") as f:
        f.write(np.array([len(head), *(v for h in head for v in h)], np.int32).tobytes())
        f.write(bytes(-f.tell() % 8))
        for x in data:
            f.write(x.tobytes())
            f.write(bytes(-f.tell() % 8))
    return len(head)
