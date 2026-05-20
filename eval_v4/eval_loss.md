[ADE20K] train: 20,210 image-mask pairs
[ADE20K] validation: 2,000 image-mask pairs
[NYUv2] Using cache: /projects/vggtMainIO/datasets/nyuv2/_cache_train
[NYUv2] train: 47,584 samples
[NYUv2] Using cache: /projects/vggtMainIO/datasets/nyuv2/_cache_val
[NYUv2] val: 654 samples

────────────────────────────────────────────────────────────
  DINOv2-L/14 (teacher)
────────────────────────────────────────────────────────────
  Params=304.4M  feat_dim=1024  radio_res=None
  Latency (bs=1, 224px): 13.7 ms
  [ADE20K Segmentation]
    [Seg 1/10] loss=0.9343  mIoU=37.40%  best=37.40%
    [Seg 2/10] loss=0.7170  mIoU=38.87%  best=38.87%
    [Seg 3/10] loss=0.6753  mIoU=39.52%  best=39.52%
    [Seg 4/10] loss=0.6503  mIoU=40.11%  best=40.11%
    [Seg 5/10] loss=0.6317  mIoU=40.29%  best=40.29%
    [Seg 6/10] loss=0.6161  mIoU=40.94%  best=40.94%
    [Seg 7/10] loss=0.6029  mIoU=40.99%  best=40.99%
    [Seg 8/10] loss=0.5916  mIoU=41.21%  best=41.21%
    [Seg 9/10] loss=0.5836  mIoU=41.68%  best=41.68%
    [Seg 10/10] loss=0.5777  mIoU=41.71%  best=41.71%
  => ADE20K mIoU: 41.71%
  [NYUv2 Depth]
    [Depth 1/10] loss=0.0625  delta1=71.31%  AbsRel=17.35%  RMSE=0.6721
    [Depth 2/10] loss=0.0552  delta1=71.76%  AbsRel=17.37%  RMSE=0.6665
    [Depth 3/10] loss=0.0549  delta1=72.17%  AbsRel=17.69%  RMSE=0.6606
    [Depth 4/10] loss=0.0545  delta1=71.76%  AbsRel=17.43%  RMSE=0.6692
    [Depth 5/10] loss=0.0540  delta1=72.42%  AbsRel=17.77%  RMSE=0.6595
    [Depth 6/10] loss=0.0535  delta1=71.83%  AbsRel=16.89%  RMSE=0.6782
    [Depth 7/10] loss=0.0530  delta1=73.14%  AbsRel=16.93%  RMSE=0.6551
    [Depth 8/10] loss=0.0526  delta1=73.18%  AbsRel=17.23%  RMSE=0.6512
    [Depth 9/10] loss=0.0523  delta1=73.32%  AbsRel=17.05%  RMSE=0.6537
    [Depth 10/10] loss=0.0520  delta1=73.52%  AbsRel=16.92%  RMSE=0.6520
  => NYUv2  delta1=73.52%  AbsRel=16.92%  RMSE=0.6520

────────────────────────────────────────────────────────────
  DINOv2-S/14 (pretrained)
────────────────────────────────────────────────────────────
  Params=22.1M  feat_dim=384  radio_res=None
  Latency (bs=1, 224px): 3.4 ms
  [ADE20K Segmentation]
    [Seg 1/10] loss=0.9451  mIoU=35.31%  best=35.31%
    [Seg 2/10] loss=0.7177  mIoU=36.95%  best=36.95%
    [Seg 3/10] loss=0.6845  mIoU=37.01%  best=37.01%
    [Seg 4/10] loss=0.6656  mIoU=37.34%  best=37.34%
    [Seg 5/10] loss=0.6497  mIoU=37.62%  best=37.62%
    [Seg 6/10] loss=0.6368  mIoU=38.25%  best=38.25%
    [Seg 7/10] loss=0.6252  mIoU=38.54%  best=38.54%
    [Seg 8/10] loss=0.6161  mIoU=38.76%  best=38.76%
    [Seg 9/10] loss=0.6089  mIoU=38.59%  best=38.76%
    [Seg 10/10] loss=0.6042  mIoU=38.79%  best=38.79%
  => ADE20K mIoU: 38.79%
  [NYUv2 Depth]
    [Depth 1/10] loss=0.0673  delta1=70.75%  AbsRel=17.96%  RMSE=0.6796
    [Depth 2/10] loss=0.0565  delta1=70.45%  AbsRel=18.14%  RMSE=0.6744
    [Depth 3/10] loss=0.0560  delta1=72.14%  AbsRel=17.57%  RMSE=0.6633
    [Depth 4/10] loss=0.0556  delta1=71.20%  AbsRel=18.38%  RMSE=0.6709
    [Depth 5/10] loss=0.0551  delta1=69.35%  AbsRel=19.84%  RMSE=0.6858
    [Depth 6/10] loss=0.0546  delta1=71.72%  AbsRel=17.85%  RMSE=0.6671
    [Depth 7/10] loss=0.0541  delta1=71.61%  AbsRel=17.48%  RMSE=0.6732
    [Depth 8/10] loss=0.0537  delta1=72.24%  AbsRel=17.57%  RMSE=0.6616
    [Depth 9/10] loss=0.0534  delta1=72.43%  AbsRel=17.71%  RMSE=0.6595
    [Depth 10/10] loss=0.0532  delta1=72.58%  AbsRel=17.40%  RMSE=0.6604
  => NYUv2  delta1=72.58%  AbsRel=17.40%  RMSE=0.6604

────────────────────────────────────────────────────────────
  DINOv2-S/14 (distilled_v1)
────────────────────────────────────────────────────────────
  Loaded ckpt | missing=0 unexpected=0
  Params=22.1M  feat_dim=384  radio_res=None
  Latency (bs=1, 224px): 3.4 ms
  [ADE20K Segmentation]
    [Seg 1/10] loss=2.4503  mIoU=4.58%  best=4.58%
    [Seg 2/10] loss=1.8792  mIoU=5.83%  best=5.83%
    [Seg 3/10] loss=1.7879  mIoU=6.35%  best=6.35%
    [Seg 4/10] loss=1.7423  mIoU=6.73%  best=6.73%
    [Seg 5/10] loss=1.7154  mIoU=7.06%  best=7.06%
    [Seg 6/10] loss=1.6977  mIoU=7.29%  best=7.29%
    [Seg 7/10] loss=1.6853  mIoU=7.37%  best=7.37%
    [Seg 8/10] loss=1.6780  mIoU=7.41%  best=7.41%
    [Seg 9/10] loss=1.6741  mIoU=7.46%  best=7.46%
    [Seg 10/10] loss=1.6722  mIoU=7.47%  best=7.47%
  => ADE20K mIoU: 7.47%
  [NYUv2 Depth]
    [Depth 1/10] loss=0.1815  delta1=44.42%  AbsRel=35.22%  RMSE=1.1101
    [Depth 2/10] loss=0.1610  delta1=44.83%  AbsRel=33.95%  RMSE=1.1008
    [Depth 3/10] loss=0.1571  delta1=45.25%  AbsRel=34.38%  RMSE=1.0929
    [Depth 4/10] loss=0.1551  delta1=45.47%  AbsRel=34.61%  RMSE=1.0892
    [Depth 5/10] loss=0.1539  delta1=45.39%  AbsRel=34.30%  RMSE=1.0877
    [Depth 6/10] loss=0.1531  delta1=45.30%  AbsRel=33.83%  RMSE=1.0873
    [Depth 7/10] loss=0.1525  delta1=45.41%  AbsRel=33.82%  RMSE=1.0880
    [Depth 8/10] loss=0.1522  delta1=45.43%  AbsRel=34.17%  RMSE=1.0862
    [Depth 9/10] loss=0.1521  delta1=45.40%  AbsRel=33.98%  RMSE=1.0865
    [Depth 10/10] loss=0.1519  delta1=45.41%  AbsRel=33.99%  RMSE=1.0862
  => NYUv2  delta1=45.47%  AbsRel=34.61%  RMSE=1.0892

────────────────────────────────────────────────────────────
  DINOv2-S/14 (distilled_v2)
────────────────────────────────────────────────────────────
  Loaded ckpt | missing=0 unexpected=0
  Params=22.1M  feat_dim=384  radio_res=None
  Latency (bs=1, 224px): 3.4 ms
  [ADE20K Segmentation]
    [Seg 1/10] loss=2.4491  mIoU=4.50%  best=4.50%
    [Seg 2/10] loss=1.8782  mIoU=5.83%  best=5.83%
    [Seg 3/10] loss=1.7871  mIoU=6.37%  best=6.37%
    [Seg 4/10] loss=1.7418  mIoU=6.79%  best=6.79%
    [Seg 5/10] loss=1.7152  mIoU=7.09%  best=7.09%
    [Seg 6/10] loss=1.6976  mIoU=7.26%  best=7.26%
    [Seg 7/10] loss=1.6849  mIoU=7.34%  best=7.34%
    [Seg 8/10] loss=1.6775  mIoU=7.42%  best=7.42%
    [Seg 9/10] loss=1.6739  mIoU=7.45%  best=7.45%
    [Seg 10/10] loss=1.6715  mIoU=7.47%  best=7.47%
  => ADE20K mIoU: 7.47%
  [NYUv2 Depth]
    [Depth 1/10] loss=0.1801  delta1=44.32%  AbsRel=33.92%  RMSE=1.1194
    [Depth 2/10] loss=0.1609  delta1=44.91%  AbsRel=34.55%  RMSE=1.1006
    [Depth 3/10] loss=0.1571  delta1=45.27%  AbsRel=34.18%  RMSE=1.0913
    [Depth 4/10] loss=0.1550  delta1=45.03%  AbsRel=33.63%  RMSE=1.0945
    [Depth 5/10] loss=0.1538  delta1=45.44%  AbsRel=34.62%  RMSE=1.0865
    [Depth 6/10] loss=0.1530  delta1=45.30%  AbsRel=34.43%  RMSE=1.0873
    [Depth 7/10] loss=0.1525  delta1=45.36%  AbsRel=34.44%  RMSE=1.0850
    [Depth 8/10] loss=0.1522  delta1=45.48%  AbsRel=34.05%  RMSE=1.0863
    [Depth 9/10] loss=0.1520  delta1=45.37%  AbsRel=33.76%  RMSE=1.0877
    [Depth 10/10] loss=0.1519  delta1=45.41%  AbsRel=34.11%  RMSE=1.0858
  => NYUv2  delta1=45.48%  AbsRel=34.05%  RMSE=1.0863
────────────────────────────────────────────────────────────
  radio_v2.5-l
────────────────────────────────────────────────────────────
  RADIO preferred_resolution: (768, 768)
  Params=319.9M  feat_dim=1024  radio_res=(768, 768)
  Latency (bs=1, 224px): 12.1 ms
  [ADE20K Segmentation]
    [Seg 1/10] loss=3.2734  mIoU=2.81%  best=2.81%
    [Seg 2/10] loss=2.4983  mIoU=4.15%  best=4.15%
    [Seg 3/10] loss=2.2824  mIoU=5.10%  best=5.10%
    [Seg 4/10] loss=2.1669  mIoU=5.83%  best=5.83%
    [Seg 5/10] loss=2.0959  mIoU=6.27%  best=6.27%
    [Seg 6/10] loss=2.0514  mIoU=6.55%  best=6.55%
    [Seg 7/10] loss=2.0219  mIoU=6.70%  best=6.70%
    [Seg 8/10] loss=2.0048  mIoU=6.81%  best=6.81%
    [Seg 9/10] loss=1.9957  mIoU=6.85%  best=6.85%
    [Seg 10/10] loss=1.9924  mIoU=6.87%  best=6.87%
  => ADE20K mIoU: 6.87%
  [NYUv2 Depth]
    [Depth 1/10] loss=0.1923  delta1=46.75%  AbsRel=34.08%  RMSE=1.1039
    [Depth 2/10] loss=0.1551  delta1=47.85%  AbsRel=33.04%  RMSE=1.0754
    [Depth 3/10] loss=0.1484  delta1=48.24%  AbsRel=32.44%  RMSE=1.0648
    [Depth 4/10] loss=0.1452  delta1=48.45%  AbsRel=32.08%  RMSE=1.0600
    [Depth 5/10] loss=0.1434  delta1=48.56%  AbsRel=31.96%  RMSE=1.0567
    [Depth 6/10] loss=0.1424  delta1=48.51%  AbsRel=32.18%  RMSE=1.0551
    [Depth 7/10] loss=0.1417  delta1=48.64%  AbsRel=32.08%  RMSE=1.0534
    [Depth 8/10] loss=0.1414  delta1=48.66%  AbsRel=31.91%  RMSE=1.0526
    [Depth 9/10] loss=0.1412  delta1=48.65%  AbsRel=31.93%  RMSE=1.0529
    [Depth 10/10] loss=0.1411  delta1=48.68%  AbsRel=31.92%  RMSE=1.0522
  => NYUv2  delta1=48.68%  AbsRel=31.92%  RMSE=1.0522
────────────────────────────────────────────────────────────
  c-radio_v4-h
────────────────────────────────────────────────────────────
  RADIO preferred_resolution: Resolution(height=512, width=512)
  Params=651.6M  feat_dim=1280  radio_res=(512, 512)
  Latency (bs=1, 224px): 14.8 ms
  [ADE20K Segmentation]
    [Seg 1/10] loss=3.3584  mIoU=2.66%  best=2.66%
    [Seg 2/10] loss=2.6243  mIoU=3.99%  best=3.99%
    [Seg 3/10] loss=2.4028  mIoU=4.88%  best=4.88%
    [Seg 4/10] loss=2.2862  mIoU=5.65%  best=5.65%
    [Seg 5/10] loss=2.2161  mIoU=6.13%  best=6.13%
    [Seg 6/10] loss=2.1715  mIoU=6.48%  best=6.48%
    [Seg 7/10] loss=2.1428  mIoU=6.70%  best=6.70%
    [Seg 8/10] loss=2.1253  mIoU=6.80%  best=6.80%
    [Seg 9/10] loss=2.1161  mIoU=6.86%  best=6.86%
    [Seg 10/10] loss=2.1124  mIoU=6.87%  best=6.87%
  => ADE20K mIoU: 6.87%
  [NYUv2 Depth]
    [Depth 1/10] loss=0.1942  delta1=46.58%  AbsRel=33.18%  RMSE=1.1057
    [Depth 2/10] loss=0.1528  delta1=47.70%  AbsRel=31.63%  RMSE=1.0802
    [Depth 3/10] loss=0.1460  delta1=48.63%  AbsRel=32.10%  RMSE=1.0620
    [Depth 4/10] loss=0.1429  delta1=48.68%  AbsRel=31.50%  RMSE=1.0579
    [Depth 5/10] loss=0.1412  delta1=48.88%  AbsRel=31.48%  RMSE=1.0532
    [Depth 6/10] loss=0.1401  delta1=49.04%  AbsRel=31.52%  RMSE=1.0505
    [Depth 7/10] loss=0.1395  delta1=48.65%  AbsRel=30.91%  RMSE=1.0558
    [Depth 8/10] loss=0.1390  delta1=48.72%  AbsRel=30.87%  RMSE=1.0549
    [Depth 9/10] loss=0.1389  delta1=48.93%  AbsRel=31.12%  RMSE=1.0515
    [Depth 10/10] loss=0.1388  delta1=48.99%  AbsRel=31.24%  RMSE=1.0506
  => NYUv2  delta1=49.04%  AbsRel=31.52%  RMSE=1.0505

| Model | Params | Latency (ms) | ADE20K mIoU (%) | NYUv2 δ1 (%) | AbsRel (%) | RMSE |
|---|---|---|---|---|---|---|
| DINOv2-L/14 (teacher) | 304.4M | 13.7 | 41.71 | 73.52 | 16.92 | 0.6520 |
| DINOv2-S/14 (pretrained) | 22.1M | 3.4 | 38.79 | 72.58 | 17.40 | 0.6604 |
| DINOv2-S/14 (distilled_v1) | 22.1M | 3.4 | 7.47 | 45.47 | 34.61 | 1.0892 |
| DINOv2-S/14 (distilled_v2) | 22.1M | 3.4 | 7.47 | 45.48 | 34.05 | 1.0863 |
| radio_v2.5-l | 319.9M | 8.8 | 6.87 | 48.68 | 31.92 | 1.0522 |
| c-radio_v4-h | 651.6M | 14.8 | 6.87 | 49.04 | 31.52 | 1.0505 |