# Сводка скрининга TDNN-F

Декодер одинаковый: `lm_scale=1.0`, `word_cost=0.0`, `beam=14`.

| iter | id | frontend | WER | CER | RTF | params |
|---:|---|---|---:|---:|---:|---:|
| 1 | base | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 98.739 | 81.254 | 0.0546 | 724610 |
| 1 | rank32 | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.619 | 91.257 | 0.0459 | 437890 |
| 1 | rank48 | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.707 | 88.642 | 0.0495 | 581250 |
| 1 | rank96 | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.15 | 81.539 | 0.0532 | 1011330 |
| 1 | stride_narrow | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.443 | 86.781 | 0.0504 | 806530 |
| 1 | stride_wide | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.472 | 82.125 | 0.0533 | 740994 |
| 1 | stride_causal | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.12 | 86.031 | 0.0529 | 675458 |
| 1 | layers6 | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 98.944 | 83.07 | 0.0461 | 477826 |
| 1 | layers8 | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.355 | 87.471 | 0.0524 | 609410 |
| 1 | layers12 | pcm16-16000-mfcc40-25ms-10ms-povey-v1 | 99.326 | 88.887 | 0.0582 | 839810 |
| 2 | feat_13_39 | pcm16-16000-mfcc13-d2-25ms-10ms-povey-v1 | 98.974 | 92.723 | 0.0522 | 703874 |
| 2 | feat_26_78 | pcm16-16000-mfcc26-d2-25ms-10ms-povey-v1 | 99.413 | 83.19 | 0.056 | 713858 |
| 2 | feat_40_80 | pcm16-16000-mfcc40-d1-25ms-10ms-povey-v1 | 99.062 | 87.936 | 0.0506 | 714370 |
| 2 | feat_40_40 | pcm16-16000-mfcc40-d0-25ms-10ms-povey-v1 | 98.944 | 83.38 | 0.0517 | 704130 |
