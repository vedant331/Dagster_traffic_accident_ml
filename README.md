# Dagster Pipeline for Traffic Accident Severity Prediction

A reproducible machine learning pipeline, built with Dagster in Google Colab. It predicts crash severity (No Injury, Minor, Severe or Fatal) and reruns only the parts affected by a change.

![Dagster asset graph](reports/screenshots/01_asset_graph.png)

*Two screenshots of the same graph, joined to show all 14 assets.*

## Time saved by Dagster

The same change (Random Forest from 100 to 150 trees) was applied in two ways, three times each, on Google Colab Free.

| Strategy | Assets run | Median time |
|---|---|---|
| Rerun everything | 14 | 183.4 s |
| Rerun only what changed | 4 | 79.5 s |

**Saved: 103.9 s (56.6%).** Every run is recorded in [`reports/timings.csv`](reports/timings.csv).

Dagster does not skip assets automatically. It tracks versions and dependencies and flags outdated assets, and the affected assets are then selected for the rerun. A change to the raw data affects every asset, so it saves no time.

## Model results

| Model | Accuracy | Macro F1 | Severe recall | Fatal recall |
|---|---|---|---|---|
| **Random Forest** | 0.634 | **0.330** | 0.356 | 0.143 |
| Gradient Boosting | 0.585 | 0.304 | 0.320 | 0.386 |
| Logistic Regression | 0.573 | 0.297 | 0.287 | 0.471 |
| Decision Tree | 0.568 | 0.295 | 0.284 | 0.357 |
| Baseline (always "No Injury") | 0.740 | 0.213 | 0.000 | 0.000 |

Macro F1 is the main metric because 74% of crashes caused no injury and only 0.17% were fatal. All four models beat the baseline, but none is accurate enough for real safety decisions.

## Dataset

209,275 crash records with 33 columns, stored compressed in `data/`. It is a cleaned version of the [Traffic Accidents dataset on Kaggle](https://www.kaggle.com/datasets/oktayrdeki/traffic-accidents).

Columns that reveal the outcome, such as injury counts, are not used for prediction.

## Run it

**In Google Colab:** open the notebook in `notebooks/`, and follow the steps from the top.

**On your computer** (Python 3.11 to 3.13), from the project folder:

```bash
pip install -r requirements.txt
python -m gzip -d data/traffic_accidents_clean.txt.gz
mkdir dagster_home
```

Set two environment variables. On macOS or Linux:

```bash
export PYTHONPATH="$PWD/src"
export DAGSTER_HOME="$PWD/dagster_home"
```

In Windows PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:DAGSTER_HOME = "$PWD\dagster_home"
```

Then run the pipeline:

```bash
# Everything
python -m traffic_ml.run_pipeline

# Only the Random Forest and the assets after it, with 150 trees
python -m traffic_ml.run_pipeline --select "key:random_forest_model+" --config configs/random_forest_150.yaml

# Web interface at http://localhost:3000
dagster-webserver -m traffic_ml.definitions
```

## Project structure

```text
configs/      Settings for the selective rerun
data/         Compressed dataset
notebooks/    Colab notebook with the EDA, models and Dagster demo
outputs/      Charts and evaluation results
reports/      Timings and screenshots
src/          Pipeline code (traffic_ml package)
```
