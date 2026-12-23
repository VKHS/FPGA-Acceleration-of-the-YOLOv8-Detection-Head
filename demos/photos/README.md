# Five photographs for the demos and the smoke test

They belong to COCO val2017 and are published on Flickr under the licence [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). They are 640 pixels wide, so a
frame of 640 × 640 needs no scaling and every image library gives the same pixels.

| file | COCO image | source | changes |
|---|---|---|---|
| `desk.jpg` | 301421 | [Flickr 2511994966](https://farm4.staticflickr.com/3222/2511994966_2a82bf9b43_z.jpg) | none |
| `room.jpg` | 29596 | [Flickr 4724268948](https://farm2.staticflickr.com/1174/4724268948_f93c2cb404_z.jpg) | none |
| `cats.jpg` | 333772 | [Flickr 4212612461](https://farm5.staticflickr.com/4038/4212612461_ca16f4e7fb_z.jpg) | enlarged from 500 × 375 |
| `airport.jpg` | 495054 | [Flickr 3697328838](https://farm3.staticflickr.com/2662/3697328838_11da7136fc_z.jpg) | none |
| `street.jpg` | 514376 | [Flickr 8750726399](https://farm3.staticflickr.com/2842/8750726399_6f14b42d73_z.jpg) | none |

[`pynq/golden.json`](../../pynq/golden.json) holds what the integer network finds in them; `python sim/golden.py` writes it.
