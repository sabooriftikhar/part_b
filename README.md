# ReviewSense — Streamlit app (Part B)

A Streamlit interface for the Part B IMDb review sentiment experiment.

## Project structure

```text
repository-root/
├── app.py
├── requirements.txt
├── models/
│   ├── rnn_model.keras
│   └── lstm_model.keras
└── results/
    ├── metrics.json
    ├── rnn_training.png
    ├── lstm_training.png
    └── confusion_matrices.png
```

You can also keep the original training output structure:
`part_b_output/models/` and `part_b_output/results/`. The app checks both locations.

## Important model requirement

The training notebook must save complete `.keras` models with the `TextVectorization`
preprocessing layer included. This app passes raw review strings to each model.

If only `.weights.h5` files are available, they are not sufficient by themselves:
the exact model architecture must be reconstructed before loading those weights.

## Run locally

Use Python 3.11, 3.12, or 3.13 in a virtual environment. The saved models were created
with Keras 3.13.2, so keep the Keras pin in `requirements.txt` aligned with that
version unless you re-save the models using another version.

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud

1. Push this repository, including `app.py`, `requirements.txt`, both `.keras`
   model files, and the `results/` folder, to GitHub.
2. Create a new app in Streamlit Community Cloud.
3. Select `app.py` as the main file. The app and `requirements.txt` are at the
   repository root, so Community Cloud can detect the dependencies there.
4. Confirm both `.keras` files and the `results/` folder are committed; the app
   loads them from paths relative to `app.py`.

## Notes

- The app reports actual saved metrics; it does not invent performance values.
- Model output confidence is not calibrated certainty.
- IMDb is a third-party public dataset, not personally collected data.
- Keep the dataset source and licensing information in the repository.
