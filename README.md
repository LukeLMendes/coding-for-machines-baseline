# Rate–accuracy baseline: learned image codecs vs. JPEG for machine vision

How much accuracy does a frozen image classifier lose when its input images are compressed by
learned codecs trained for MSE (that is, for human viewers), compared with classic JPEG?

This is the first baseline of my undergraduate research on **coding for machines** at the
Visual Computing Research Group (VisCo), Federal University of Santa Maria (UFSM), Brazil,
advised by Prof. Thiago L. T. da Silveira.

![Rate-accuracy on Imagenette](rate_accuracy.png)

## Setup

- **Data:** Imagenette validation set (10 ImageNet classes); images resized and center-cropped to 256×256.
- **Task network:** torchvision ResNet-50 (`IMAGENET1K_V2`), frozen, evaluated at 224×224.
- **Learned codecs:** CompressAI pretrained MSE models `bmshj2018-hyperprior`, `mbt2018-mean` and
  `cheng2020-anchor`, at qualities 1, 2, 3, 4 and 6.
- **JPEG:** Pillow, quality 5, 10, 20, 40 and 75.
- **Rate:** bits per pixel. For learned codecs it is estimated from the entropy model's likelihoods,
  the usual practice in the field; for JPEG it is the real file size, header included.

## Results (preliminary: 100 images)

- At about 0.3 bpp, JPEG drops ResNet-50 top-1 accuracy to 38%, while the learned codecs keep 75–79%.
- The learned codecs reach 86–87% at about 0.44–0.50 bpp; JPEG needs about 1.5 bpp for the same accuracy.
- Below about 0.25 bpp, even the learned codecs lose 18–39 points from the uncompressed 90%. These
  codecs are optimised for human perception, not for the features the classifier relies on.

With 100 images, each image is one percentage point, so differences of a few points between the
learned codecs are within noise. A run on 1,000 images is next.

| Codec | Quality | bpp | Top-1 (%) |
|---|---|---|---|
| original | – | 24.000 | 90 |
| jpeg | 5 | 0.313 | 38 |
| jpeg | 10 | 0.435 | 65 |
| jpeg | 20 | 0.632 | 76 |
| jpeg | 40 | 0.927 | 80 |
| jpeg | 75 | 1.530 | 87 |
| bmshj2018-hyperprior | 1 | 0.158 | 57 |
| bmshj2018-hyperprior | 2 | 0.237 | 69 |
| bmshj2018-hyperprior | 3 | 0.346 | 77 |
| bmshj2018-hyperprior | 4 | 0.496 | 87 |
| bmshj2018-hyperprior | 6 | 0.952 | 90 |
| mbt2018-mean | 1 | 0.154 | 51 |
| mbt2018-mean | 2 | 0.230 | 72 |
| mbt2018-mean | 3 | 0.336 | 79 |
| mbt2018-mean | 4 | 0.484 | 87 |
| mbt2018-mean | 6 | 0.933 | 89 |
| cheng2020-anchor | 1 | 0.141 | 60 |
| cheng2020-anchor | 2 | 0.209 | 67 |
| cheng2020-anchor | 3 | 0.298 | 75 |
| cheng2020-anchor | 4 | 0.437 | 86 |
| cheng2020-anchor | 6 | 0.827 | 90 |

## Run it

```bash
pip install torch torchvision compressai matplotlib pillow
wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz && tar xzf imagenette2-320.tgz
python rate_accuracy_baseline.py --data imagenette2-320/val --limit 1000
```

A GPU is recommended (it runs on a free Colab T4). The script writes `results.json` and `rate_accuracy.png`.

## Next step

Fine-tune only the encoder of a learned codec against the frozen ResNet-50 (rate + task loss),
keeping the decoder unchanged so images stay viewable by people, and measure how much of the
low-bitrate accuracy gap this recovers.
