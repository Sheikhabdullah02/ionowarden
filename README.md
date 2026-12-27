# Ionowarden: radar signal classification on the ionosphere dataset

Can a model tell a useful radar echo from a useless one? This project compares Random Forest and XGBoost on 351 radar signals bounced off the ionosphere.

![Scores for both models on two different splits](results/performance_comparison.png)

## What I found

**There is no clear winner.** The better model changes with the way the data is split.

| Test share | Model | Correct | ROC AUC |
|---|---|---|---|
| 30% | Random Forest | 89.5% | 0.963 |
| 30% | XGBoost | 93.3% | 0.970 |
| 20% | Random Forest | 92.9% | 0.974 |
| 20% | XGBoost | 88.6% | 0.943 |

## Run it

```bash
pip install -r requirements.txt
```

```bash
python classify.py
```

The script tunes both models with cross-validation, tests them once on held-out signals and writes everything to `results/`.

## Test it

```bash
python -m unittest
```

## Limits

- The test sets hold only 70 and 105 signals, so a few signals can move a score by several points.
- The step that ranks the measurements has no fixed random seed, so each run gives slightly different scores. A second run moved every "Correct" score by 0 to 2 points. The table shows the saved run.

## Data

[Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere), UCI Machine Learning Repository, included as `ionosphere.data`.

Built with AI assistance.
