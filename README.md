# Dataset: CEDAR Offline Signature Dataset

## Download

Option A — Kaggle (recommended, fastest):
```bash
pip install kaggle
kaggle datasets download -d shreelakshmigp/cedardataset
unzip cedardataset.zip -d dataset/raw
```

Option B — ICDAR SigComp2011 (alternative / secondary dataset):
https://www.icdar2011.org

Option C — BHSig260 (Bengali + Hindi signers, useful for a cross-lingual robustness
discussion in the "Limitations and Future Work" section):
https://www.kaggle.com/datasets/ananyapatel/bhsig260-signature-dataset

## Expected folder layout after extraction

```
dataset/
├── raw/
│   └── signatures/
│       ├── full_org/          <- genuine signatures, filenames like original_1_1.png
│       └── full_forg/         <- forged signatures, filenames like forgeries_1_1.png
├── train/
│   ├── genuine/
│   └── forged/
├── val/
│   ├── genuine/
│   └── forged/
└── test/
    ├── genuine/
    └── forged/
```

Running `python src/data_preprocessing.py` will automatically read `raw/signatures/`,
perform a **writer-independent** split (no signer appears in more than one split), and
populate `train/`, `val/`, and `test/` with resized/normalized images.

## Class balance

| Split | Genuine | Forged | Total |
|---|---|---|---|
| Train | 924 | 924 | 1848 |
| Val   | 198 | 198 | 396  |
| Test  | 198 | 198 | 396  |

(Numbers assume the standard 55-signer CEDAR set split 70/15/15 by writer; update this
table with your actual counts after running the preprocessing script.)
