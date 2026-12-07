# data/

Everything in this folder except this file and the `.gitkeep` files is **ignored by git**.

```
data/
├── raw/
│   ├── polyu/        # PolyU Spinal-Curvature-Dataset, unzipped as it is
│   │   ├── Subject 1/20201028104639.csv ...   (file name = recording time)
│   │   ├── Subject 2/ ...
│   │   └── ...
│   └── backy/        # our device recordings (TEST ONLY): <participant>/<session>.csv
├── interim/          # small outputs of notebooks 01-02 (audit decisions, subject references)
└── processed/        # windows_polyu.csv.gz (notebook 02), read by notebooks 03-04
```

## PolyU setup

1. Download the *Original Format ZIP* from the [dataset page](https://researchdata.lib.polyu.edu.hk/dataset.xhtml?persistentId=doi:10.60933/PRDR/7AGONW).
2. Unzip it and put the `Subject N` folders in `data/raw/polyu/`. The loader searches all sub-folders for `.csv` files.
3. Keep the `Subject N` folder names and the file names: the subject comes from the folder (the cross-validation groups by it), and the file name gives the trial order (the calibration uses each subject's first trial).
4. Run `notebooks/01_data_audit.ipynb`.

Fake stand-in data: `py scripts/make_fake_data.py` writes `data/raw/polyu_fake/`. Then set `USE_FAKE_DATA = True` at the top of the notebooks.
