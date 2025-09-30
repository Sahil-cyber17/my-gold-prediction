import argparse
import os
import sys
import pickle
from typing import Tuple

import pandas as pd
from prophet import Prophet
import json


def _infer_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe with columns renamed to Prophet's ds/y.

    Supports common schemas:
    - Date/Close
    - ds/y
    Falls back to first datetime-like column as ds and first numeric column as y.
    """
    df = raw.copy()

    # Common schemas
    if {'Date', 'Close'}.issubset(df.columns):
        df = df[['Date', 'Close']].rename(columns={'Date': 'ds', 'Close': 'y'})
    elif {'ds', 'y'}.issubset(df.columns):
        df = df[['ds', 'y']]
    else:
        # Fallback: try to infer
        datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]  # already datetime
        if not datetime_cols:
            # try to parse any column that looks like a date
            for c in df.columns:
                try:
                    parsed = pd.to_datetime(df[c], errors='raise')
                    df[c] = parsed
                    datetime_cols.append(c)
                    break
                except Exception:
                    continue
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not datetime_cols or not numeric_cols:
            raise ValueError("Could not infer date (ds) and value (y) columns. Ensure your CSV has Date/Close or ds/y.")
        df = df[[datetime_cols[0], numeric_cols[0]]]
        df.columns = ['ds', 'y']

    # Ensure correct dtypes and sort
    df['ds'] = pd.to_datetime(df['ds'])
    df['y'] = pd.to_numeric(df['y'], errors='coerce')
    df = df.dropna(subset=['ds', 'y']).sort_values('ds')
    return df


def train_model(
    df: pd.DataFrame,
    changepoint_prior_scale: float = 0.05,
    changepoint_range: float = 1.0,
    seasonality_mode: str = 'multiplicative',
) -> Prophet:
    model = Prophet(
        changepoint_prior_scale=changepoint_prior_scale,
        changepoint_range=changepoint_range,
        yearly_seasonality='auto',
        weekly_seasonality='auto',
        daily_seasonality=False,
        seasonality_mode=seasonality_mode,
    )
    model.fit(df)
    return model


def evaluate_model(model: Prophet, horizon: str = '90 days', period: str = '30 days', initial: str = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run Prophet cross-validation and return (cv, metrics) dataframes if available.
    If diagnostics not available, returns empty dataframes.
    """
    try:
        from prophet.diagnostics import cross_validation, performance_metrics
        cv_kwargs = {
            'model': model,
            'horizon': horizon,
            'period': period,
        }
        if initial:
            cv_kwargs['initial'] = initial
        df_cv = cross_validation(**cv_kwargs)
        df_metrics = performance_metrics(df_cv)
        return df_cv, df_metrics
    except Exception as ex:
        print(f"[warn] Skipping diagnostics (reason: {ex})")
        return pd.DataFrame(), pd.DataFrame()


def save_model(model: Prophet, output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)


def main():
    parser = argparse.ArgumentParser(description='Train a Prophet model for gold prices and save it.')
    parser.add_argument('--data', default=os.path.join('datasets', 'Gold.csv'), help='Path to CSV data (default: datasets/Gold.csv)')
    parser.add_argument('--out', default=os.path.join('picklemodels', 'goldpickle'), help='Output path for pickled model')
    parser.add_argument('--unit', choices=['USD_per_ounce', 'USD_per_g', 'INR_per_g'], default='USD_per_ounce', help='Unit of the training target y (default: USD_per_ounce)')
    parser.add_argument('--cps', type=float, default=0.05, help='changepoint_prior_scale (default: 0.05)')
    parser.add_argument('--cpr', type=float, default=1.0, help='changepoint_range 0..1 (default: 1.0)')
    parser.add_argument('--seasonality', choices=['multiplicative', 'additive'], default='multiplicative', help='Seasonality mode (default: multiplicative)')
    parser.add_argument('--cv_horizon', default='90 days', help='CV horizon (default: 90 days)')
    parser.add_argument('--cv_period', default='30 days', help='CV period (default: 30 days)')
    parser.add_argument('--cv_initial', default=None, help='CV initial window (optional)')

    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"[error] Data file not found: {args.data}")
        sys.exit(1)

    print(f"[info] Reading data: {args.data}")
    raw = pd.read_csv(args.data)
    df = _infer_columns(raw)
    print(f"[info] Rows after cleaning: {len(df)}; range: {df['ds'].min()} -> {df['ds'].max()}")

    print("[info] Training Prophet model...")
    model = train_model(
        df,
        changepoint_prior_scale=args.cps,
        changepoint_range=args.cpr,
        seasonality_mode=args.seasonality,
    )

    print("[info] Running cross-validation (may take a while)...")
    df_cv, df_metrics = evaluate_model(model, horizon=args.cv_horizon, period=args.cv_period, initial=args.cv_initial)
    if not df_metrics.empty:
        summary_cols = ['horizon', 'rmse', 'mape', 'mae']
        print("[metrics] CV performance (last rows):")
        print(df_metrics[summary_cols].tail())
    else:
        print("[metrics] CV metrics unavailable.")

    print(f"[info] Saving model to: {args.out}")
    save_model(model, args.out)
    # Save sidecar metadata with unit info for the app to handle conversions correctly
    meta = {
        'unit': args.unit
    }
    try:
        with open(args.out + '.meta.json', 'w', encoding='utf-8') as mf:
            json.dump(meta, mf)
        print(f"[info] Saved metadata to: {args.out}.meta.json -> {meta}")
    except Exception as ex:
        print(f"[warn] Could not save metadata sidecar: {ex}")
    print("[done] Model saved.")


if __name__ == '__main__':
    main()


