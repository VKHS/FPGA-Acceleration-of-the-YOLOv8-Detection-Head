"""The demos check themselves when they run (demos/tour.py --simulate). Here: that these checks fail when something is wrong.

No weights and no Verilog: a detector with invented results takes the place of the real one.
"""
import json
import re
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demos"))
import common
import live
import race
import tour
from PIL import Image


class Stage:
    """In place of a board."""
    simulated, mhz = True, 100


class Actor:
    """In place of a detector: always the same two boxes. `wrong` changes the result of one of the three ways."""
    wrong, classes = None, ["person", "bicycle", "car"]

    def __init__(self, board=None, logic="head", size=640):
        self.logic, self.size, self.head, self.candidates = logic, size, self, 7
        self.ms = 40.0 if logic == "all" else 11.0

    def set_confidence(self, conf):
        self.conf = conf

    def reset(self):
        pass

    def _found(self, way):
        boxes, scores, classes = np.array([[10, 20, 90, 80], [50, 60, 300, 200]], np.float32), np.array([0.9, 0.5], np.float32), np.array([0, 2])
        if self.wrong == way:
            scores[1] = np.nextafter(scores[1], np.float32(1))                    # the smallest change that a float can have
        return boxes, scores, classes

    def __call__(self, frame):
        return self._found(self.logic)

    def processor_only(self, frame, conf=0.25):
        return self._found("none")


@pytest.fixture
def actors(monkeypatch):
    for module in (race, live):
        monkeypatch.setattr(module, "Detector", Actor)
    monkeypatch.setattr(race, "known", lambda *_: None)
    yield Actor
    Actor.wrong = None


def test_race_compares_every_bit(actors, tmp_path):
    good = race.run(Stage(), "desk", 320, tmp_path)
    assert good.passed and good.pictures[0].stat().st_size > 10_000
    for way, text in (("head", "head in the logic"), ("all", "all convolutions")):
        actors.wrong = way
        r = race.run(Stage(), "desk", 320)
        assert not r.passed and [ok for t, ok in r.checks if text in t] == [False]


def test_live_counts_frames_that_differ(actors):
    camera = live.Live(Stage(), live.Wander("street", period=8), size=320, verify=1)
    camera.step()
    actors.wrong = "all"
    camera.step()
    assert (camera.checked, camera.equal, camera.done) == (2, 1, 2)


def test_live_page(actors, tmp_path):
    r = live.run(Stage(), "street", 320, tmp_path)
    assert r.passed, r.checks
    assert Image.open(r.pictures[0]).size[0] == 640


def test_a_failure_is_shown_and_does_not_end_the_program(actors, monkeypatch):
    camera = live.Live(Stage(), live.Wander("street"), size=320)
    monkeypatch.setattr(Actor, "__call__", lambda *_: (_ for _ in ()).throw(TimeoutError("the transfer did not end")))
    camera.step()
    assert "TimeoutError" in camera.state["error"] and camera.done == 0
    monkeypatch.undo()


def test_settings(actors):
    camera = live.Live(Stage(), live.Wander("street"), size=320)
    camera.set(dict(way="head", size="480", conf="0.5"))
    assert camera.wanted == dict(way="head", size=480, conf=0.5)
    camera.set(dict(way="rm", size="7", conf="nan?"))                             # all three make no sense
    assert camera.wanted == dict(way="head", size=480, conf=0.5)
    camera.set(dict(conf="7"))
    assert camera.wanted["conf"] == 0.9


def test_server_refuses_other_paths(actors):
    server = live.serve(live.Live(Stage(), live.Wander("street"), size=320), "127.0.0.1", 0)
    try:
        for path in ("/live.py", "/../pynq/smoke.py", "/etc/passwd"):
            with pytest.raises(OSError, match="404"):
                urlopen(Request(f"http://127.0.0.1:{server.server_port}{path}"), timeout=10)
        assert "wanders" in json.loads(urlopen(f"http://127.0.0.1:{server.server_port}/state.json", timeout=10).read())["source"]
    finally:
        server.shutdown()
        server.server_close()


def test_wandering_view_is_always_the_same():
    a, b = (live.Wander("cats", period=12) for _ in range(2))
    frames = [a.read() for _ in range(3)]
    assert all(np.array_equal(f, b.read()) for f in frames) and frames[0].shape == (480, 640, 3)
    assert not np.array_equal(frames[0], frames[1])


def test_film(actors, tmp_path):
    camera = live.Live(Stage(), live.Wander("street", period=8), size=320)
    film = Image.open(live.record(camera, 3, tmp_path / "film.gif"))
    assert film.n_frames == 3 and film.size[0] == 480
    bar = np.asarray(film.convert("RGB"))[-17]                                    # the bar of the times keeps its two colours
    assert {tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (live.PS, live.PL)} <= set(map(tuple, bar.tolist()))


def test_tour_reports_a_demo_that_breaks(actors, monkeypatch, tmp_path):
    monkeypatch.setitem(tour.DEMOS, "gate", (lambda *_: 1 / 0, "desk"))
    good, bad = (tour.attempt(name, Stage(), 320, tmp_path) for name in ("race", "gate"))
    assert good.passed and not bad.passed and "ZeroDivisionError" in bad.checks[0][0]
    facts = dict(simulated=True, size=320, date="2026-01-01T00:00:00")
    page = tour.page([("files", True, "all <there>", 0.1)], [good, bad], facts)
    assert f"{1 + len(good.checks)} of {2 + len(good.checks)} checks passed" in page
    text, pictures = re.subn(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", page)
    assert "all &lt;there&gt;" in text and pictures == 1 and "http" not in text                      # nothing from the internet; a picture may hold these letters


def test_nothing_checked_is_not_passed():
    assert not common.Result("empty").passed


def test_records():
    """The demos read a candidate as the reference model does."""
    from vectors import DECODE
    from y8head.program import parse_records, record_words

    rec = np.array([[-12, 3, 640, 700, 25, 7, 2, 11, 5], [100, 200, 300, 400, -9, 79, 0, 79, 63]])      # corners, logit, class, scale, column, row
    words = record_words(rec)
    boxes, logits, classes = parse_records(words, DECODE.frac, 4)
    ours = common.records_of(words)
    assert list(ours) == [(2, 11, 5), (0, 79, 63)]
    for (score, c, corners), box, logit, cls in zip(ours.values(), boxes, logits, classes):
        assert c == cls and np.array_equal(corners, box) and score == pytest.approx(1 / (1 + np.exp(-logit)))
