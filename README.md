# DCS-YOLO: Detail-Preserving Feature Learning and Scale-Conditioned Localization for Underwater Object Detection

## Abstract

Underwater object detection is essential for marine resource exploration, ecological monitoring, and autonomous underwater operations. However, underwater scenes are often characterized by low contrast, blurred boundaries, cluttered backgrounds, and pronounced target-scale variation, which weaken discriminative structural cues and make accurate target identification and localization challenging. To address these challenges, this paper proposes DCS-YOLO, an underwater object detector based on YOLOv11n. Firstly, we construct complementary downsampled representations through a detail-preserving downsampling (DPDS) module to mitigate the attenuation of weak contours, local textures, and localization-relevant structural cues during early-stage backbone downsampling. Secondly, we design a consistency-guided detail fusion (CGDF) module that models cross-level feature relations and adaptively regulates low-level detail contributions, thereby enabling selective detail aggregation while limiting the indiscriminate propagation of low-level responses. Thirdly, we propose a median-referenced scale-conditioned (MRSC) loss, which uses the training-set-derived median normalized target scale as a reference to adaptively balance CIoU-based geometric supervision and NWD-based box similarity, providing scale-conditioned localization supervision for targets with different spatial extents. Experiments on the DUO and RUOD datasets demonstrate that the proposed model achieves AP scores of 66.3% and 62.0%, together with AP50 scores of 85.5% and 85.8%, respectively. With 2.76 M parameters and 8.60 GFLOPs, the proposed model offers a favorable balance between detection accuracy and computational efficiency for complex underwater scenes.

## Highlights

- Proposed DPDS to preserve weak contours during early feature downsampling.
- Developed CGDF to regulate low-level details for cross-level feature fusion.
- Designed MRSC loss to adapt localization supervision across target scales.

## Performance

### Quantitative Results on DUO

| Method | AP | AP50 | AP75 | APS | APM | APL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv11n | 63.2 | 83.2 | 71.0 | 50.8 | 64.6 | 62.2 |
| DCS-YOLO | 66.3 +/- 0.1 | 85.5 +/- 0.2 | 73.2 +/- 0.1 | 54.1 +/- 0.3 | 68.1 +/- 0.2 | 64.5 +/- 0.1 |

### Quantitative Results on RUOD

| Method | AP | AP50 | AP75 | APS | APM | APL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv11n | 59.7 | 83.8 | 65.4 | 15.8 | 43.6 | 64.5 |
| DCS-YOLO | 62.0 +/- 0.2 | 85.8 +/- 0.1 | 67.8 +/- 0.3 | 17.9 +/- 0.2 | 46.6 +/- 0.3 | 67.5 +/- 0.1 |

## Environment

Tested environment:

- Python 3.11.10
- PyTorch 2.7.1
- CUDA 12.8
- Ultralytics 8.4.48
