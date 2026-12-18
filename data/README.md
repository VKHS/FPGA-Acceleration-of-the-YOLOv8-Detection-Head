# data

Weights and datasets are downloaded here by the scripts and stay out of the repository.

| name | content | download | images used |
|---|---|---|---|
| `yolov8n.pt` | pretrained YOLOv8n (Ultralytics, AGPL-3.0) | 6.5 MB | |
| `coco8` | first 8 images of COCO train2017 | 0.4 MB | 8 |
| `coco128` | first 128 images of COCO train2017 | 7 MB | 128 |
| `voc07test` | PASCAL VOC2007 test, 20 classes | 438 MB | 4,952 |
| `voc07trainval` | PASCAL VOC2007 trainval | 446 MB | 128, for calibration only |
| `coco2017val` | COCO val2017 with annotations | 867 MB | 5,000 |

COCO8 and COCO128 contain images on which YOLOv8n was trained, so their accuracies are higher than those of unseen images. VOC2007 test is evaluated on the 20 classes that COCO shares with it.
