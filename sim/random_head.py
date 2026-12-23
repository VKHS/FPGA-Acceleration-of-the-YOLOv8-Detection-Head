"""A complete detection head with random weights on a 128 x 128 image: every mode of the accelerator, and no download.

The four classes that win most often get twins with the same weights. So the best score of most candidates belongs to two classes,
and the one with the lower number has to win. The twins are placed such that every comparison of the class filter meets a tie:
inside its two pairs of lanes, between the pairs, and between one group of four classes and the next.
"""
from vectors import DECODE, ROOT, Calibration, Bits, build_branch, golden_head, np, pixels, record_words

from y8head.graph import BOX_CHANNELS, CLS_CHANNELS, HEAD_CHANNELS

SIZE = 128
TWINS = ((16, 17), (22, 23), (29, 30), (40, 44))


def random_weights(seed):
    """Layers with the shapes of the real head; the scale keeps the activations alive and the class scores low."""
    rng, w = np.random.default_rng(seed), {}
    for key, c, out in (("cv2", BOX_CHANNELS, 64), ("cv3", CLS_CHANNELS, 80)):
        for s, c1 in enumerate(HEAD_CHANNELS):
            for l, (a, b, k) in enumerate(((c1, c, 3), (c, c, 3), (c, out, 1))):
                bias, gain = (-4.0, 1.0) if key == "cv3" and l == 2 else (0.1, 3.0)
                w[f"model.22.{key}.{s}.{l}"] = (rng.normal(0, gain / np.sqrt(a * k * k), (b, a, k, k)).astype(np.float32),
                                               rng.normal(bias, 0.3, b).astype(np.float32))
    return w


def with_twins(w, ranking):
    """The same head with its classes in another order: the strongest four take the places of TWINS, twice each, the weakest go."""
    order, rest = np.zeros(CLS_CHANNELS, int), iter(ranking[len(TWINS):])
    places = {c: ranking[i] for i, pair in enumerate(TWINS) for c in pair}
    for c in range(CLS_CHANNELS):
        order[c] = places[c] if c in places else next(rest)
    return {k: tuple(a[order] for a in v) if ".cv3." in k and k.endswith(".2") else v for k, v in w.items()}


def random_features(rng, size=SIZE):
    return [np.maximum(rng.normal(0.2, 0.8, (size // s, size // s, c)), -0.27).astype(np.float32) for s, c in zip((8, 16, 32), HEAD_CHANNELS)]


class RandomHead:
    """Weights, inputs, and what has to come back at three thresholds."""

    def __init__(self, program, weights=5, inputs=8):
        """`program`: path of the program file that this writes, as pynq/export_program.py does for the real network."""
        from export_program import export

        w, cal = random_weights(weights), Calibration.load(ROOT / "results" / "calibration.json")
        self.features = random_features(np.random.default_rng(inputs))
        for twins in (False, True):
            self.box, self.cls = build_branch("box", Bits(out=10), cal, w), build_branch("cls", Bits(), cal, w)
            self.maps = [self.box.quantise_input(f, s) for s, f in enumerate(self.features)]
            logits, _ = golden_head(self.maps, self.box, self.cls, DECODE, 0.5, SIZE)
            z = np.concatenate([m.reshape(-1, CLS_CHANNELS) for k, m in logits.items() if k.endswith("cls3")])
            if not twins:
                wins = np.bincount(z[np.argsort(-z.max(1))[:60]].argmax(1), minlength=CLS_CHANNELS)
                w = with_twins(w, np.argsort(-wins, kind="stable"))
        self.weights, best = w, np.sort(z.max(1))
        self.thresholds = [float(1 / (1 + np.exp(-(best[-n] - 0.5) / 16))) for n in (25, 60)]      # about 25 and 60 of the 336 cells
        export(program, self.thresholds[0], size=SIZE, weights=w, names=[str(i) for i in range(CLS_CHANNELS)])
        self.program = program

    def expected(self, conf, maps=None, size=SIZE):
        return record_words(golden_head(maps or self.maps, self.box, self.cls, DECODE, conf, size)[1])

    def check(self, board):
        """Runs the head at the two thresholds and once more at the first. Returns (accelerator, all equal)."""
        from y8pynq import HeadAccelerator

        head = HeadAccelerator(board, self.program)
        for b, m in zip(head.features, self.maps):
            b[:] = pixels(m).reshape(-1)
        equal = True
        for conf in (*self.thresholds, self.thresholds[0]):
            head.set_confidence(conf)
            want = self.expected(conf)
            equal = equal and len(want) > 10 and np.array_equal(head.run().reshape(-1), want) and not head.overflow
        return head, equal

    def check_full_list(self, board, size=320):
        """Every cell is a candidate: 1,600 on the finest scale. The list keeps the first 1,024 and reports that there were more."""
        from y8pynq import HeadAccelerator

        head, conf = HeadAccelerator(board, self.program, size), 1e-6
        maps = [self.box.quantise_input(f, s) for s, f in enumerate(random_features(np.random.default_rng(2), size))]
        for b, m in zip(head.features, maps):
            b[:] = pixels(m).reshape(-1)
        head.set_confidence(conf)
        want = self.expected(conf, maps, size)
        return len(want) == 2 * (1024 + 400 + 100) and np.array_equal(head.run().reshape(-1), want) and head.overflow == [8]
