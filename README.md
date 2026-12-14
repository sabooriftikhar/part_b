# ReviewSense — Streamlit app (Part B)

A Streamlit interface for the Part B IMDb review sentiment experiment.

## Expected folder structure

```text
part_b_streamlit/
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

Use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud

1. Push this folder and the two `.keras` model files to a GitHub repository.
2. Create a new app in Streamlit Community Cloud.
3. Select `part_b_streamlit/app.py` as the main file.
4. Select `part_b_streamlit/requirements.txt` as the dependency file if the deployment interface permits it.
5. Ensure the model files are committed and paths match the expected structure.

## Notes

- The app reports actual saved metrics; it does not invent performance values.
- Model output confidence is not calibrated certainty.
- IMDb is a third-party public dataset, not personally collected data.
- Keep the dataset source and licensing information in the repository.
