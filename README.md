# Predicting Spotify Song Popularity Using Machine Learning

**Ronak Patel and Sasha Anand** | Algorithmic Machine Learning, Fall 2026

## Research question
Can 13 audio characteristics predict whether a track's recorded Spotify popularity score is at least 60? We compare Logistic Regression, Random Forest and AdaBoost with majority-class and always-popular baselines. Positive-class F1 is the primary metric.

## Data and method
[Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset). The original 114,000 listings were consolidated into 89,741 unique track IDs. Approximately 10.92% meet the cutoff. Related recordings were grouped before a deterministic approximately 70/15/15 train/validation/test split. Imputation, encoding and (for Logistic Regression) scaling were fitted on training data. Hyperparameters and classification thresholds were selected using validation F1; the test set was held out for final evaluation.

## Findings
Random Forest achieved the highest held-out test F1 (0.2792), followed by AdaBoost (0.2573) and Logistic Regression (0.2453). All three exceeded both trivial baselines in F1. Random Forest achieved test ROC-AUC of 0.7103, but its precision was only 0.1920. Audio features provide some predictive signal, yet do not reliably identify popularity on their own. These results describe recorded popularity, not future success.

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | .8958 | .0000 | .0000 | .0000 | .5000 |
| Always popular | .1042 | .1042 | 1.0000 | .1887 | .5000 |
| Logistic Regression | .6583 | .1593 | .5329 | .2453 | .6511 |
| Random Forest | .7249 | .1920 | .5112 | .2792 | .7103 |
| AdaBoost | .6816 | .1700 | .5293 | .2573 | .6741 |

## Reproduce the experiment
1. Download the Kaggle dataset separately; raw data is not committed to this repository. Extract `dataset.csv` into the notebook's working directory (or use the original single-CSV ZIP named `Spotifydata.zip`). The notebook also accepts an existing `tracks_clean.csv` from the same cleaning procedure. If both raw and cleaned files exist, it rebuilds and compares them.
2. Use a compatible Python environment and install the dependencies: `pip install -r requirements.txt`. The saved run recorded Python 3.13.18 and the four package versions listed in the requirements file. These are direct dependencies, not a complete environment lockfile.
3. Open `Spotify_AMLFinalProject.ipynb` in Jupyter or Google Colab. In Colab, upload the data using the Files panel. Run the notebook from the first cell to the last in a fresh kernel. Training all configurations can take substantial time.
4. The final-test switch is enabled in the completed notebook. It evaluates models after validation-based selection. Do not change settings based on test scores.
5. Compare the generated validation/test tables and environment information against the saved notebook outputs. The saved cleaned CSV SHA-256 was `9158960dc69ddcbecf96094d88cbbc8b1702fe44be0383ac859d355a1f56c218`. Byte-level hashes may differ across CSV serialization environments even when table contents agree. A fresh end-to-end execution using the original raw dataset was completed successfully, reproducing the reported validation and test scores to four decimal places.

## Repository contents
- `Spotify_AMLFinalProject.ipynb` — cleaning, modeling, evaluation and interpretation.
- `requirements.txt` — recorded direct Python dependency versions.
- `.gitignore` — excludes local data and fitted model backups.
- Add the final presentation slides before submission.

## Sources and assistance
ChatGPT was used for assistance.
