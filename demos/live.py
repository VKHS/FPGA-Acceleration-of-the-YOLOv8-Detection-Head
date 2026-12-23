"""A camera, the detector and a page in the browser that shows what it finds, how long every part takes, and lets you choose
what computes: the processor alone, the logic for the detection head, or the logic for all convolutions.

    python3 demos/live.py                                # board with a USB camera: open http://<address of the board>:8000
    python3 demos/live.py --source holiday.mp4           # a film, or a folder with pictures
    python3 demos/live.py --photo street                 # no camera: a view that wanders over a photograph
    python3 demos/live.py --photo street --simulate      # no board either; one frame then takes many seconds
    python3 demos/live.py --photo street --frames 24 --record street.gif             # no page, a film of 24 frames

With --verify 25 every 25th frame is computed a second time by the processor alone; the two have to agree to the last bit.
The page comes from this program, nothing is loaded from the internet. Whoever reaches the port can see the camera and move the
settings, so use it in a network you trust, or with --host 127.0.0.1.
"""
import io
import json
import math
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from common import HERE, PL, PS, WAYS, Detector, Result, arguments, finish, letterbox, np, open_board, photograph, processor_model, same, unletterbox
from draw import COLORS, draw, font
from measure import read_rgb

SIZES = (640, 480, 320)


# ---------------------------------------------------------------- where pictures come from
class Camera:
    """The newest picture of a USB camera. A thread of its own reads them all, or a slow detector would see old ones."""

    def __init__(self, index):
        import cv2

        self.cv2, self.film, self.name = cv2, cv2.VideoCapture(index), f"camera {index}"
        if not self.film.isOpened():
            raise SystemExit(f"There is no camera {index}. A photograph does as well: python3 demos/live.py --photo street")
        for what, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480)):
            self.film.set(what, value)
        self.picture, self.new = None, threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            ok, bgr = self.film.read()
            with self.new:
                self.picture = bgr if ok else None
                self.new.notify()
            if not ok:
                time.sleep(0.1)

    def read(self):
        with self.new:
            if not self.new.wait_for(lambda: self.picture is not None, timeout=5):
                raise RuntimeError("the camera sends no pictures")
            bgr, self.picture = self.picture, None
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)


class Film:
    """A film, from the start again when it ends."""

    def __init__(self, path):
        import cv2

        self.cv2, self.path, self.name, self.film = cv2, str(path), path.name, cv2.VideoCapture(str(path))
        if not self.film.isOpened():
            raise SystemExit(f"{path} is not a film that OpenCV can read")

    def read(self):
        ok, bgr = self.film.read()
        if not ok:
            self.film = self.cv2.VideoCapture(self.path)
            bgr = self.film.read()[1]
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)


class Folder:
    """The pictures of a folder one after the other, each for a few frames."""

    def __init__(self, path, hold=10):
        self.files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not self.files:
            raise SystemExit(f"{path} has no pictures")
        self.name, self.hold, self.k = path.name, hold, -1

    def read(self):
        self.k += 1
        return read_rgb(self.files[self.k // self.hold % len(self.files)])


class Wander:
    """A camera that somebody moves over a photograph: the view goes round and comes closer, always the same way."""

    def __init__(self, name, width=640, height=480, period=48):
        from PIL import Image

        self.photo, self.name, self.shape, self.period, self.k = Image.fromarray(photograph(name)), f"a view that wanders over {name}", (width, height), period, -1

    def read(self):
        self.k += 1
        turn, (w, h) = 2 * math.pi * self.k / self.period, self.photo.size
        part = 0.86 - 0.14 * math.cos(turn)                                       # of the photograph's width and height
        x, y = (0.5 + 0.5 * math.sin(turn)) * (1 - part) * w, (0.5 + 0.5 * math.sin(2 * turn)) * (1 - part) * h
        return np.asarray(self.photo.resize(self.shape, 2, box=(x, y, x + part * w, y + part * h)))


def source_of(text, photo, period=48):
    if text is None:
        return Wander(photo, period=period) if photo else Camera(0)
    if text.isdigit():
        return Camera(int(text))
    path = Path(text)
    if not path.exists():
        raise SystemExit(f"{path} does not exist")
    return Folder(path) if path.is_dir() else Film(path)


# ---------------------------------------------------------------- the detector, frame after frame
class Live:
    """Takes a picture, runs the detector as the settings say, keeps the last result and the numbers for the page."""

    def __init__(self, board, source, way="all", size=640, conf=0.25, verify=0):
        self.board, self.source, self.verify = board, source, verify
        self.wanted = dict(way=way, size=size, conf=conf)
        self.detectors, self.done, self.stamps = {}, 0, deque(maxlen=12)
        self.checked = self.equal = 0
        self.new, self.last, self.jpeg, self.state = threading.Condition(), None, (0, b""), self._state(error="")

    def detector(self, way, size):
        if (way, size) not in self.detectors:
            self.detectors[way, size] = Detector(self.board, logic=way, size=size) if way != "none" else Detector(size=size)
        return self.detectors[way, size]

    def detect(self, frame, way, size, conf):
        det = self.detector(way, size)
        if way == "none":
            return det.processor_only(frame, conf), det
        det.head.set_confidence(conf)
        return det(frame), det

    def step(self):
        """One frame. A failure is shown on the page and does not end the program."""
        rgb, want = self.source.read(), dict(self.wanted)
        try:
            frame, *fit = letterbox(rgb, want["size"])
            (boxes, scores, classes), det = self.detect(frame, **want)
            steps = self._steps(det, want)
            if self.verify and self.done % self.verify == 0:
                self.checked += 1
                self.equal += same((boxes, scores, classes), self.detect(frame, "none", want["size"], want["conf"])[0])
        except (RuntimeError, OSError) as e:                                      # OSError: missing file, or a transfer that timed out
            if isinstance(e, FileNotFoundError):
                self.wanted["way"] = "all"                                        # the only way that needs no model file per size
            for det in self.detectors.values():
                if det.head:
                    det.head.reset()
            self.state = {**self.state, "error": f"{type(e).__name__}: {e}"}
            return
        self.done += 1
        self.stamps.append(time.perf_counter())
        total = sum(ms for _, _, ms in steps)
        span = self.stamps[-1] - self.stamps[0]
        fps = 1000 / total if self.board.simulated or not span else (len(self.stamps) - 1) / span
        state = self._state(**want, steps=steps, total=total, fps=fps, objects=len(boxes), candidates=getattr(det, "candidates", 0))
        with self.new:
            self.last, self.state = (self.done, rgb, unletterbox(boxes, *fit, *rgb.shape[:2]), scores, classes, det.classes), state
            self.new.notify_all()

    def _steps(self, det, want):
        if self.board.simulated:                                                  # a simulated clock and the model of the processor
            return [("processor, from the model", "PS", processor_model(want["size"])[want["way"]])] + (
                [("logic, counted clocks", "PL", det.head.ms)] if want["way"] != "none" else [])
        return [(*name.rsplit(", ", 1), ms) for name, ms in det.ms.items()]

    def _state(self, **more):
        note = "Simulation: the logic is the overlay's Verilog, its clocks count 10 ns each; the time of the processor comes from a model." if self.board.simulated else ""
        return {**dict(self.wanted, steps=[], total=0.0, fps=0.0, objects=0, candidates=0, error=""), **more, "frames": self.done, "checked": self.checked,
                "equal": self.equal, "verify": self.verify, "sizes": SIZES, "source": self.source.name, "note": note}

    def set(self, values):
        """New settings from the page. Everything else than a value that exists is ignored."""
        if values.get("way") in WAYS:
            self.wanted["way"] = values["way"]
        if values.get("size", "").isdigit() and int(values["size"]) in SIZES:
            self.wanted["size"] = int(values["size"])
        try:
            self.wanted["conf"] = round(min(0.9, max(0.05, float(values["conf"]))), 3)
        except (KeyError, ValueError):
            pass

    def picture(self, after=0):
        """(number, JPEG) of the newest frame after number `after`. It is made once, in the thread of whoever wants it first."""
        with self.new:
            if not self.new.wait_for(lambda: self.last and self.last[0] > after, timeout=60):
                return after, b""
            number, rgb, *found = self.last
            if self.jpeg[0] != number:
                self.jpeg = number, jpeg(draw(rgb, *found))
            return self.jpeg


def jpeg(image, quality=80):
    f = io.BytesIO()
    image.save(f, "JPEG", quality=quality)
    return f.getvalue()


# ---------------------------------------------------------------- the page
def serve(live, host, port):
    """A web server in threads of its own. Returns it; server_port is the port."""

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                self.answer("text/html; charset=utf-8", (HERE / "live.html").read_bytes())
            elif path == "/state.json":
                self.answer("application/json", json.dumps(live.state).encode())
            elif path == "/frame.jpg":
                self.answer("image/jpeg", live.picture()[1])
            elif path == "/stream.mjpg":
                self.stream()
            else:
                self.send_error(404)

        def do_POST(self):
            live.set({k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()})
            self.send_response(204)
            self.end_headers()

        def answer(self, kind, body):
            self.send_response(200)
            for name, value in (("Content-Type", kind), ("Content-Length", len(body)), ("Cache-Control", "no-store")):
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(body)

        def stream(self):
            """One JPEG after the other in an answer that never ends: every browser shows it as a moving picture. Chrome shows a
            picture when the head of the next one has come, so that head goes out at once and not with the next picture."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            number = 0
            head = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            try:
                self.wfile.write(head)
                while True:
                    number, body = live.picture(number)
                    if body:
                        self.wfile.write(body + b"\r\n" + head)
            except (BrokenPipeError, ConnectionResetError):
                pass                                                              # the browser has gone

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer((host, port), Page)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def addresses():
    try:
        found = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=3).stdout.split()
    except (OSError, subprocess.SubprocessError):
        found = []
    return [a for a in found if ":" not in a] or ["<address of the board>"]


# ---------------------------------------------------------------- a film, and the short form for the tour
def strip(image, state, width=480):
    """The picture with a line below it: how long the frame took, and where."""
    from PIL import Image, ImageDraw

    image = image.resize((width, round(image.height * width / image.width)), 2)
    out = Image.new("RGB", (width, image.height + 34), "white")
    out.paste(image)
    d, y, full = ImageDraw.Draw(out), image.height, width - 190
    x, longest = 8.0, 0.0
    for _, where, ms in state["steps"]:
        longest += ms
    for _, where, ms in state["steps"]:
        w = max(2.0, full * ms / max(longest, 1e-9))
        d.rectangle([x, y + 11, x + w - 2, y + 23], fill=PS if where == "PS" else PL)
        x += w
    d.text((width - 174, y + 9), f"{state['total']:.0f} ms, {state['objects']} objects", fill="#191919", font=font(13))
    return out


def reduced(image, colours=112):
    """The picture with a palette of its own for a GIF. The colours of boxes and bars belong to it and are not averaged."""
    from PIL import Image

    fixed = [int(c[i:i + 2], 16) for c in (PS, PL, "#ffffff", "#191919", *COLORS) for i in (1, 3, 5)]
    palette = Image.new("P", (1, 1))
    palette.putpalette((image.quantize(colours).getpalette()[:3 * colours] + fixed + [0] * 768)[:768])
    return image.quantize(palette=palette, dither=0)


def record(live, frames, path):
    films = []
    for _ in range(frames):
        live.step()
        if live.state["error"]:
            raise RuntimeError(live.state["error"])
        films.append(reduced(strip(draw(*live.last[1:]), live.state)))
        print(f"\rframe {len(films)} of {frames}", end="", flush=True)
    films[0].save(path, save_all=True, append_images=films[1:], duration=120, loop=0)
    print(f"\n{path}, {path.stat().st_size / 1e6:.1f} MB")
    return path


def run(board, name="street", size=640, out=None, frames=4):
    """A few frames with every one checked, and the page fetched as a browser would do it."""
    from urllib.request import Request, urlopen

    live = Live(board, Wander(name, period=max(8, frames)), size=size, verify=1)
    server = serve(live, "127.0.0.1", 0)
    get = lambda path, **k: urlopen(Request(f"http://127.0.0.1:{server.server_port}{path}", **k), timeout=60)
    result = Result("Live picture and its page", f"{frames} frames of a view that wanders over {name}, {size} x {size}")
    try:
        page = get("/").read()
        live.step()
        stream = get("/stream.mjpg")
        head = b"".join(stream.readline() for _ in range(3))
        moving = b"image/jpeg" in head and stream.read(2) == b"\xff\xd8"
        stream.close()
        get("/set?conf=0.4&way=head&size=123", method="POST").close()
        for _ in range(frames - 1):
            live.step()
        state = json.loads(get("/state.json").read())
    finally:
        server.shutdown()
        server.server_close()
    result.check("the server sends the page and a moving picture", b"stream.mjpg" in page and moving)
    result.check("a setting from the page arrives, a wrong one is ignored", (state["way"], state["conf"], state["size"]) == ("head", 0.4, size))
    result.check(f"{state['equal']} of {state['checked']} frames: the same boxes, scores and classes as from the processor alone", state["equal"] == state["checked"] == frames)
    result.check("no error on the way", not state["error"])
    if out:
        result.pictures.append(out / f"live_{name}_{size}.jpg")
        result.pictures[0].write_bytes(jpeg(strip(draw(*live.last[1:]), live.state, 640), 88))
    return result


def main():
    a = arguments(__doc__, photo=None, source=dict(help="number of a camera, a film, or a folder with pictures (default: camera 0)"),
                  way=dict(choices=list(WAYS), default="all", help="what computes at the start"), conf=dict(type=float, default=0.25),
                  verify=dict(type=int, default=0, metavar="N", help="check every Nth frame against the processor"),
                  frames=dict(type=int, default=0, help="stop after so many frames"), record=dict(type=Path, help="write a GIF instead of serving the page"),
                  host=dict(help="address to listen on (default: all of the board, only this computer in the simulation)"), port=dict(type=int, default=8000),
                  check=dict(action="store_true", help="four frames, the page and every result checked, then stop"))
    board = open_board()
    if a.check:
        return finish(run(board, a.photo or "street", a.size, a.out))
    frames = a.frames or 24
    live = Live(board, source_of(a.source, a.photo, frames if a.record else 48), a.way, a.size, a.conf, a.verify)        # a film ends where it began
    if a.record:
        record(live, frames, a.record)
    else:
        host = a.host or ("127.0.0.1" if board.simulated else "0.0.0.0")
        server = serve(live, host, a.port)
        print("open", " or ".join(f"http://{h}:{server.server_port}" for h in (addresses() if host == "0.0.0.0" else [host])), "  end with Ctrl-C")
        try:
            while not a.frames or live.done < a.frames:
                live.step()
                if live.state["error"]:
                    print(live.state["error"])
                    time.sleep(1)
        except KeyboardInterrupt:
            pass
        server.shutdown()
    if live.checked:
        print(f"{live.equal} of {live.checked} checked frames identical")
    return 0 if live.equal == live.checked else 1


if __name__ == "__main__":
    sys.exit(main())
