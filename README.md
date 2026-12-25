# Freight rate prediction

My solution to the technical assessment for the [Remote Machine Learning Engineer](https://careers.spotter.ai/jobs/671154-remote-machine-learning-engineer) job at Spotter. It predicts the posted rate of a truck load.

The task is in [`docs/`](docs/freight-rate-ml-assessment-1-.pdf), and my report is [`docs/report.md`](docs/report.md).

## Install

`environment.yml` and `requirements.txt` have the same packages, and either one runs everything. Pick one option.

**conda**

```bash
conda env create -f environment.yml
conda activate freight-rate
```

**pip** (with Python 3.13)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**uv**

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run the model

Each step is a notebook and also a script with the same code. Use whichever you prefer:

| Step | Notebook | Script |
|---|---|---|
| 1. Train the model and save it to `model/model.joblib` (about 8 minutes on 8 cores) | `notebooks/train.ipynb` | `python notebooks/train.ju.py` |
| 2. Fill `data/validation_predictions.csv` and the December file | `notebooks/validation.ipynb` | `python notebooks/validation.ju.py` |

To open the notebooks, run `jupyter lab`.

## Run the scorer

From the root of the repo:

```bash
python src/score.py --predictions data/validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

It checks both files and saves the chart to `scorer_results/candidate_december.png`.

## Other files

- `notebooks/messing_around.ju.py`: just me exploring the data in a messy way. Not needed to run anything.
- `transformers.py`: fills missing values with the median of a group. The model needs it.
