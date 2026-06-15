# Privacy-Preserving Machine Learning — Assignment Code

This bundle contains the report and all code for the four tasks.

## Contents

```
Report.pdf                 The full written report (all four tasks).
README.md                  This file.
code/
  common_data.py           Shared loader for the UCI Bank Marketing dataset.
  task1_mechanisms.py      Binary, Laplace and Exponential DP mechanisms.
  task2_dp_models.py       DP model training with diffprivlib (NB, LinReg, LogReg, KMeans).
  task3_ldp.py             LDP: randomised response, direct encoding, histogram encoding + THE.
  task4_anonymization.py   Data sanitisation + k-anonymity / l-diversity / t-closeness.
data/
  bank_raw.csv             Local copy of the dataset (so the code runs offline).
  task4_*.csv              Sample outputs produced by Task 4.
figures/
  task1_mechanisms.png
  task2_dp_models.png
  task3_ldp.png
outputs_log.txt            Captured console output of all four scripts.
```

## Dataset

UCI Bank Marketing — https://archive.ics.uci.edu/dataset/222/bank+marketing
(Portuguese bank direct-marketing campaigns; 30,488 records after removing
'unknown' values; numeric, categorical and derived boolean columns.)

This dataset was chosen specifically because it is different from the Adult
dataset that the textbook uses throughout its own examples, as the assignment
requires. A local copy `data/bank_raw.csv` is included for reproducibility.

## How to run

Requires Python 3.10+ and the following packages:

```
pip install numpy pandas matplotlib scipy scikit-learn==1.5.2 diffprivlib
```

Note: `scikit-learn==1.5.2` is pinned because diffprivlib 0.6.6 is not
compatible with the very latest scikit-learn API.

Then, from the `code/` directory:

```
python task1_mechanisms.py
python task2_dp_models.py
python task3_ldp.py
python task4_anonymization.py
```

Each script prints its results to the console and (Tasks 1–3) writes a figure
into `../figures/`.

## Notes

- The mechanisms in Tasks 1 and 3 are implemented from scratch with NumPy, so
  they differ from the implementations given in the book. Task 2 uses the
  diffprivlib library as requested.
- All four tasks use the same dataset for consistency.
- A random seed is fixed in each script so the results are reproducible.
