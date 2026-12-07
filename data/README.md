# data/

Everything in this folder except this file and `.gitkeep` is **git-ignored**.

```
data/
├── raw/
│   ├── polyu/        # PolyU Spinal-Curvature-Dataset, unzipped as-is
│   │   ├── Subject 1/ ... .csv | .tab
│   │   ├── Subject 2/ ...
│   │   └── ...
│   └── backy/        # our own recordings: <participant>/<session>.csv
├── interim/          # temporary per-step outputs
└── processed/        # window tables used for training (windows.csv.gz, ...)
```

## PolyU setup

1. Download the *Original Format ZIP* from the [dataset page](https://researchdata.lib.polyu.edu.hk/dataset.xhtml?persistentId=doi:10.60933/PRDR/7AGONW).
2. Unzip it and move the `Subject N` folders, or the folder that contains them, into `data/raw/polyu/`. The loader searches recursively.
3. Keep the `Subject N` folder names: the subject ID comes from them, and the validation split depends on it.
4. Run `notebooks/01_data_audit.ipynb`.

Synthetic stand-in data: `python scripts/make_fake_data.py` writes to `data/raw/polyu_fake/`. Point `cfg.paths` at it, or run the notebooks with `USE_FAKE_DATA = True`.
