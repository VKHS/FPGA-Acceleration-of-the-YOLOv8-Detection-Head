"""Non-maximum suppression and average precision on cases small enough to work out by hand."""
import numpy as np

from y8head import core, evaluate as ev


def gt(boxes, cls, img):
    b = np.array(boxes, np.float32)
    n = len(b)
    return dict(img=np.array(img, np.int32), cls=np.array(cls, np.int32), box=b, area=((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).astype(float),
                crowd=np.zeros(n, np.uint8), ignore=np.zeros(n, np.uint8))


def test_nms_keeps_the_best_of_a_class():
    b = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    keep, _ = core.nms(b, np.array([0.5, 0.9, 0.4, 0.3], np.float32), np.array([0, 0, 1, 0], np.int32), 0.7, 300)
    assert keep.tolist() == [1, 2, 3]                        # the second box suppresses the first, class 1 is separate


def test_average_precision_by_hand():
    truth = gt([[0, 0, 100, 100], [0, 0, 100, 100]], [0, 0], [0, 1])
    d = ev.Detections()
    d.add(0, np.array([[0, 0, 100, 100]], np.float32), np.array([0.9], np.float32), np.array([0]))
    d.add(1, np.array([[0, 0, 100, 72]], np.float32), np.array([0.8], np.float32), np.array([0]))
    r = ev.average_precision(d, truth, [0], 2)
    half = 51 / 101                                          # recall 0.5 reached with precision 1, then nothing
    assert np.allclose(r["per_iou"], [1] * 5 + [half] * 5, atol=1e-6) and abs(r["AP"] - (1 + half) / 2) < 1e-6


def test_threshold_in_the_logit_domain():
    for p in (0.001, 0.25, 0.5, 0.9):
        assert abs(1 / (1 + np.exp(-ev.logit(p))) - p) < 1e-12
