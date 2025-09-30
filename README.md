Gold Price Prediction (Streamlit)

This app predicts gold prices using a model stored in `picklemodels/goldpickle`. You can retrain the model offline using `train_gold.py`.

Steps to run the app:
1. Clone the repository.
2. Create and activate a Python environment (Anaconda or venv).
3. Install dependencies:
   - Windows PowerShell:
     ```powershell
     cd C:\MLBC\Price-Prediction-main
     py -3 -m venv .venv
     .\.venv\Scripts\Activate.ps1
     python -m pip install --upgrade pip
     pip install -r requirements.txt
     ```
   - Windows CMD (alternative):
     ```bat
     cd C:\MLBC\Price-Prediction-main
     py -3 -m venv .venv
     .\.venv\Scripts\activate.bat
     python -m pip install --upgrade pip
     pip install -r requirements.txt
     ```
 4. Start the app:
   - After training (next section), run:
     ```bash
     streamlit run app.py
     ```

Train or refresh the model (optional, recommended for better accuracy):
- Ensure you have a CSV with date and price columns. Supported schemas: `Date,Close` or `ds,y`.
- Decide on your price unit in the data (important for correct conversions):
  - `USD_per_ounce` (default)
  - `USD_per_g`
  - `INR_per_g`
- Run the training script (saves to `picklemodels/goldpickle` by default) and record the unit via `--unit`:
  - PowerShell/CMD (from repo root):
    ```bash
    python train_gold.py --data datasets/Gold.csv --unit USD_per_ounce
    ```
- Tune key parameters as needed:
  - `--cps` changepoint_prior_scale (e.g., 0.05)
  - `--cpr` changepoint_range (0..1)
  - `--seasonality` additive|multiplicative
  - Cross-validation knobs: `--cv_horizon`, `--cv_period`, `--cv_initial`

Notes:
- The app reads `picklemodels/goldpickle` and a sidecar `goldpickle.meta.json` (unit). If the metadata is missing/incorrect, you can override the unit in the app sidebar.
- Predictions are for educational purposes only.
