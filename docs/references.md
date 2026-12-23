# References

## Detector and evaluation

1. X. Li, W. Wang, L. Wu, S. Chen, X. Hu, J. Li, J. Tang, J. Yang, "Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object
   Detection", NeurIPS 2020. [arXiv:2006.04388](https://arxiv.org/abs/2006.04388). *The distribution over sixteen distances in the box branch.*

The network and its weights: Ultralytics YOLOv8, [documentation](https://docs.ultralytics.com/models/yolov8/), checkpoint `yolov8n.pt` of the
[assets releases](https://github.com/ultralytics/assets/releases), licence AGPL-3.0.

* S. Liu, L. Qi, H. Qin, J. Shi, J. Jia, "Path Aggregation Network for Instance Segmentation", CVPR 2018.
  [doi:10.1109/CVPR.2018.00913](https://doi.org/10.1109/cvpr.2018.00913). *The pattern of the neck.*
* S. Elfwing, E. Uchibe, K. Doya, "Sigmoid-weighted linear units for neural network function approximation in reinforcement learning", *Neural Networks* 107, 2018.
  [doi:10.1016/j.neunet.2017.12.012](https://doi.org/10.1016/j.neunet.2017.12.012). *SiLU.*
* T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. [doi:10.1007/978-3-319-10602-1_48](https://doi.org/10.1007/978-3-319-10602-1_48).
* M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman, "The Pascal Visual Object Classes (VOC) Challenge", *IJCV* 88, 2010.
  [doi:10.1007/s11263-009-0275-4](https://doi.org/10.1007/s11263-009-0275-4).

<a name="hardware"></a>
## Board, processor and logic

2. AMD University Program, [PYNQ-Z2](https://www.amd.com/en/corporate/university-program/aup-boards/pynq-z2.html): specification of the board made by TUL.
3. AMD, *Zynq-7000 SoC Technical Reference Manual*, [UG585](https://docs.amd.com/r/en-US/ug585-zynq-7000-SoC-TRM), and *Zynq-7000 SoC Data Sheet: Overview*, DS190.
4. AMD, *7 Series DSP48E1 Slice User Guide*, UG479, and *7 Series FPGAs Memory Resources User Guide*, UG473; the primitive in
   [UG953](https://docs.amd.com/r/en-US/ug953-vivado-7series-libraries/DSP48E1).
5. ARM, *Cortex-A9 NEON Media Processing Engine Technical Reference Manual*, [DDI 0409I](https://documentation-service.arm.com/static/5e8e176afd977155116a3c45), Chapter 3.
   *Issue slots and latencies of every NEON instruction.*
6. ARM, *Cortex-A9 Technical Reference Manual*, DDI 0388.
7. J. Haris, P. Gibson, J. Cano, N. Bohm Agostini, D. Kaeli, "SECDA: Efficient Hardware/Software Co-Design of FPGA-based DNN Accelerators for Edge Inference", SBAC-PAD 2021.
   [doi:10.1109/SBAC-PAD53543.2021.00015](https://doi.org/10.1109/sbac-pad53543.2021.00015), [arXiv:2110.00478](https://arxiv.org/abs/2110.00478).
   *TensorFlow Lite on the two cores of a PYNQ-Z1, one and two threads.*
8. AMD, *System Performance Analysis*, UG1145, [Table 8](https://xilinx.github.io/Embedded-Design-Tutorials/docs/2020.2/build/html/docs/SPA-UG/docs/8-evaluating-memory-hierarchy-ACP.html).
   *Latency of linear reads: 1.87 ns, 11.82 ns and 33.88 ns for 4 KB, 64 KB and 1 MB.*
9. AMD, [LMBench on the Zynq-7000](https://xilinx-wiki.atlassian.net/wiki/spaces/A/pages/18842516/Zynq-7000+AP+SoC+Benchmark+-+LMBench+Tech+Tip). *Latency with a stride of 128 bytes on the ZC702.*
* AMD, *AXI DMA LogiCORE IP Product Guide*, PG021. *The registers that the driver uses.*

## Methods

10. M. Nagel, M. van Baalen, T. Blankevoort, M. Welling, "Data-Free Quantization Through Weight Equalization and Bias Correction", ICCV 2019.
    [doi:10.1109/ICCV.2019.00141](https://doi.org/10.1109/iccv.2019.00141).
11. Y. Umuroglu et al., "FINN: A Framework for Fast, Scalable Binarized Neural Network Inference", FPGA 2017.
    [doi:10.1145/3020078.3021744](https://doi.org/10.1145/3020078.3021744). *One engine per layer.*
12. A. Lavin, S. Gray, "Fast Algorithms for Convolutional Neural Networks", CVPR 2016. [doi:10.1109/CVPR.2016.435](https://doi.org/10.1109/cvpr.2016.435). *Winograd convolution.*
* B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018.
  [doi:10.1109/CVPR.2018.00286](https://doi.org/10.1109/cvpr.2018.00286). *Zero points and integer requantisation.*
* J. Sommer, M. A. Özkan, O. Keszöcze, J. Teich, "DSP-Packing: Squeezing Low-precision Arithmetic into FPGA DSP Blocks", FPL 2022.
  [doi:10.1109/FPL57034.2022.00035](https://doi.org/10.1109/fpl57034.2022.00035). *A survey of packings, exact and approximate.*

## Tools

[Verilator](https://www.veripool.org/verilator/) 5.020 · [Yosys](https://yosyshq.net/yosys/) 0.33 and [nextpnr](https://github.com/YosysHQ/nextpnr) (D. Shah et al., "Yosys+nextpnr: an Open Source
Framework from Verilog to Bitstream for Commercial FPGAs", FCCM 2019, [doi:10.1109/FCCM.2019.00010](https://doi.org/10.1109/fccm.2019.00010)) with the device data of
[Project X-Ray](https://github.com/openXC7/prjxray-db) · [QEMU](https://www.qemu.org) 8.2 · [ONNX Runtime](https://onnxruntime.ai) ·
[pycocotools](https://github.com/cocodataset/cocoapi) · GCC 13 for the host and the Cortex-A9.

<a name="photographs"></a>
## Photographs

All photographs in the figures belong to COCO val2017 and are published on Flickr under the licence
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). They are shown scaled, with boxes and labels added. The files themselves are in [`demos/photos/`](../demos/photos/README.md).

| COCO image | used in | source |
|---|---|---|
| 301421 | all figures of the running example, detections, demos | [Flickr 2511994966](https://farm4.staticflickr.com/3222/2511994966_2a82bf9b43_z.jpg) |
| 29596 | detections, smoke test | [Flickr 4724268948](https://farm2.staticflickr.com/1174/4724268948_f93c2cb404_z.jpg) |
| 333772 | detections, smoke test | [Flickr 4212612461](https://farm5.staticflickr.com/4038/4212612461_ca16f4e7fb_z.jpg) |
| 495054 | detections, demos | [Flickr 3697328838](https://farm3.staticflickr.com/2662/3697328838_11da7136fc_z.jpg) |
| 514376 | detections, demos | [Flickr 8750726399](https://farm3.staticflickr.com/2842/8750726399_6f14b42d73_z.jpg) |

---
[Contents](README.md) · previous: [13 · Smoke tests and demos](13-smoke-tests-and-demos.md)
