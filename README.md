# Telco Customer Churn Classification

CM2604 Machine Learning, Part 1, academic year 2026/2027.

This project compares KNN, Logistic Regression and Random Forest for binary
churn classification.

## Predeclared experiment

- Use the original 7,043-row IBM Telco churn CSV linked from the coursework.
- Hold out a stratified 20% test set with random seed 42.
- Use only training data for relationship analysis and five-fold stratified
  cross-validation. Fit learned preprocessing inside each training fold.
- Compare baseline and tuned settings for each required model.
- Select by mean cross-validation average precision, before inspecting tests.
- Use a fixed probability threshold of 0.5 for all classification metrics.
- Exclude customer IDs, gender and senior-citizen status from prediction;
  retain the two demographic fields separately for a final subgroup audit.
- Keep all customers, including distinct IDs that share the same attributes.
- Treat blank TotalCharges with zero tenure as zero accumulated charges;
  record this explicit business assumption. Fit fallback median imputation
  on training folds only.
- Report actual results, limitations and post-deployment ethical safeguards.

## What is included

- `churn_analysis.py`: data checks, preprocessing, EDA, models, tuning,
  evaluation, bootstrap intervals and subgroup auditing.
- `run_coursework.py`: one command to reproduce the full experiment.
- `test_coursework.py`: six checks for data handling and saved results.
- `Telco_Churn.ipynb`: companion notebook with saved tables and plots.
- `outputs/`: recorded results, all search candidates, plots,
  and runtime details. Run the experiment to regenerate local predictions and split records.

The report, raw CSV and fitted model are included in the downloadable package
but excluded from Git. The CSV can be downloaded by the script and the model
can be reproduced. This also keeps personal cover-page details out of a code
repository by default; the report is supplied separately.

## Run on Windows

Install Python 3.12 and Git if they are not already installed. Extract the
whole archive, then open a terminal in the `CM2604_Telco_Churn` folder. Keep
the Python files, data folder and outputs folder together.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run_coursework.py --jobs 2
.venv\Scripts\python.exe -m unittest test_coursework -v
```

These commands use the virtual-environment interpreter directly, so a
PowerShell activation-policy change is not needed. If the `py` launcher is
unavailable but Python 3.12 is on PATH, use `python -m venv .venv` instead.

## Run on macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_coursework.py --jobs 2
.venv/bin/python -m unittest test_coursework -v
```

The recorded full experiment took about 176 seconds in its build environment;
your computer may take longer. `--jobs 1` reduces parallel resource use.
Rerunning replaces the result files. No GPU or paid service is required.
The script verifies the dataset checksum and downloads the IBM CSV if absent.
It fails clearly if a different dataset file is supplied.

## Use the notebook

Open `Telco_Churn.ipynb` in a Jupyter-capable editor from the project
folder, using the same Python environment. Optional notebook dependencies
are listed in `requirements-notebook.txt`.

The notebook shows the saved complete results by default. Set
`RUN_EXPERIMENT = True`, restart the kernel and run all cells to retrain.
The main code is imported from `churn_analysis.py`; do not upload or move the
notebook by itself. There are no environment-specific absolute paths in it.

## Results

The selected model is the tuned Random Forest. Selection used **training
cross-validation average precision**, before evaluating the test set.

| Model | Setting | Test AP | ROC-AUC | Accuracy | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Majority dummy | Reference | 0.2654 | 0.5000 | 0.7346 | 0.0000 | 0.0000 |
| KNN | Baseline | 0.5064 | 0.7786 | 0.7573 | 0.4920 | 0.5183 |
| KNN | Tuned | 0.6051 | 0.8305 | 0.7807 | 0.5775 | 0.5830 |
| Logistic Regression | Baseline | 0.6316 | 0.8410 | 0.8013 | 0.5535 | 0.5965 |
| Logistic Regression | Tuned | 0.6316 | 0.8410 | 0.8013 | 0.5535 | 0.5965 |
| Random Forest | Baseline | 0.6021 | 0.8129 | 0.7771 | 0.5027 | 0.5449 |
| Random Forest | Tuned | 0.6532 | 0.8428 | 0.7963 | 0.5107 | 0.5710 |

All decisions use probability >= 0.5. AP is average precision, not the
trapezoidal area under the precision-recall curve. The Random Forest's
training CV AP was 0.6658, versus 0.6617 for Logistic Regression: a small
difference, not proof of statistically reliable superiority. Logistic
Regression has higher accuracy and F1 at the fixed threshold. Tuning chose
its original settings, so its baseline and tuned results are identical.

The selected forest uses 100 trees, depth 8, minimum leaf size 10,
max_features 0.5 and no class weighting. It detected 191 churners, missed
183, and incorrectly flagged 104 customers who stayed. It is an educational
benchmark, not a deployment-ready retention system. The report discusses
false-positive-rate differences between senior and non-senior customers.

## Verification

The full command-line experiment ran successfully. All six unit checks
passed, including recalculation of every recorded evaluation metric from
the saved predictions and exact comparison with a reloaded fitted model.
The seven notebook code cells were executed sequentially in an IPython
interpreter and the notebook format was validated. A live Jupyter kernel
was not tested because the build environment blocks local kernel sockets;
the command-line path is independently tested.

The DOCX was rendered and its pages visually reviewed. Appendix A contains
the exact source files and all executable notebook cells, not screenshots.
The main report is below 2,000 words even when numeric tables and captions
are counted. The source code appendix is excluded by the assessment's
word-count rules.

## Churn by length of service

The training data show a drop in churn from 822 of 1,737 customers (47.3%)
in months 0–12 to 178 of 1,789 (9.9%) in months 49–72. Contract terms
may also differ between these groups. This comparison alone cannot show
whether longer service causes customers to stay. See
`outputs/churn_by_tenure_train.csv` for all four groups.

## Interpreting the Random Forest results

At the fixed classification threshold of 0.5, the tuned Random Forest
correctly identified 191 customers who churned and incorrectly flagged
104 customers who stayed.

- Precision = 191 / (191 + 104) = 64.75%
- Recall = 191 / (191 + 183) = 51.07%

This means approximately 65% of customers predicted to churn actually
churned. However, the model missed nearly half of the actual churners.
A retention campaign using this model would therefore need to consider
both missed customers and the cost of unnecessary interventions.
