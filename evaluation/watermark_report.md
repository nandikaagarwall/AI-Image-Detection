# Watermark robustness report

19 images stamped (visible label + PNG metadata + invisible pixel watermark).

* False positives on 19 UNSTAMPED images: **0/19**
* Invisible layer alone, PSNR vs original: **37.5 dB** (>35 dB is not noticeable to the eye)

| Edit applied after stamping | Pixel watermark found | Metadata tag found |
|---|---|---|
| none (PNG download) | 19/19 | 19/19 |
| re-saved PNG (metadata stripped) | 19/19 | 0/19 |
| JPEG q95 | 19/19 | 0/19 |
| JPEG q75 | 19/19 | 0/19 |
| JPEG q60 | 19/19 | 0/19 |
| Gaussian noise sigma=4 | 19/19 | 0/19 |
| crop right/bottom 30% (grid kept) | 19/19 | 19/19 |
| crop 5 px off the left/top | 0/19 | 19/19 |
| resize to 50% | 0/19 | 19/19 |

Metadata is kept here only when the edit is done in memory; any real re-encode (JPEG, screenshot) removes it.
