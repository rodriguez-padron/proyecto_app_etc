# src/model_trainer.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_absolute_error, r2_score, mean_squared_error,
    roc_auc_score, average_precision_score, brier_score_loss, f1_score
)
import joblib

# RMSE compatible con versiones viejas
try:
    from sklearn.metrics import root_mean_squared_error as rmse_fn
except Exception:
    def rmse_fn(y_true, y_pred):
        return mean_squared_error(y_true, y_pred, squared=False)

from .data_processor import load_and_clean

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)

SEED = 42


def features_targets(df: pd.DataFrame):
    feats = [
        'latitud','longitud','altitud',
        'temp_max','temp_min','hr_media','viento','rad_solar','vpd',
        'doy_sin','doy_cos','year',
        'daylength','ra'  # 👈 nuevas
        # 'south',        # 👈 opcional
    ]
    X = df[feats].copy()
    y_etc  = df['etc_penman'].values if 'etc_penman' in df.columns else None
    y_rain = df['lluvia_bin'].values if 'lluvia_bin' in df.columns else None
    groups = df['id_estacion'].values
    return X, y_etc, y_rain, groups, feats



def _build_pipelines():
    rfr_pipe = make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestRegressor(
            random_state=SEED, n_estimators=500, n_jobs=-1,
            max_depth=None, min_samples_leaf=2, min_samples_split=4, max_features='sqrt'
        )
    )
    rfc_base = make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestClassifier(
            random_state=SEED, n_estimators=600, class_weight='balanced', n_jobs=-1,
            max_depth=None, min_samples_leaf=2, min_samples_split=4, max_features='sqrt'
        )
    )
    return rfr_pipe, rfc_base



def _splits_for_task(X: pd.DataFrame, groups: np.ndarray, cv_splits: int):
    """Devuelve (splits, cv_strategy, unique_groups) según haya ≥2 estaciones o no."""
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    if n_groups >= 2:
        n_splits = min(cv_splits, n_groups)
        n_splits = max(2, n_splits)
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(X, groups=groups))
        cv_strategy = f"GroupKFold(n_splits={n_splits}, n_groups={n_groups})"
    else:
        n_samples = len(X)
        if n_samples < 3:
            raise ValueError("Muy pocos registros para TimeSeriesSplit (se requieren ≥3).")
        n_splits = min(cv_splits, 5, n_samples - 1)
        n_splits = max(2, n_splits)
        splitter = TimeSeriesSplit(n_splits=n_splits)
        splits = list(splitter.split(X))
        cv_strategy = f"TimeSeriesSplit(n_splits={n_splits}, single_station)"
    return splits, cv_strategy, unique_groups


def _proba_class_one(pipe, X_te: pd.DataFrame) -> np.ndarray:
    """Devuelve P(y=1) robusta aunque el modelo haya visto una sola clase."""
    proba = pipe.predict_proba(X_te)
    try:
        classes = pipe.named_steps['randomforestclassifier'].classes_
    except Exception:
        classes = pipe.steps[-1][1].classes_  # fallback

    if proba.ndim == 1:
        proba = proba.reshape(-1, 1)

    if proba.shape[1] == 2:
        if 1 in classes:
            idx1 = int(np.where(classes == 1)[0][0])
            return proba[:, idx1]
        else:
            return np.zeros(proba.shape[0], dtype=float)
    elif proba.shape[1] == 1:
        cls = int(classes[0]) if len(classes) == 1 else 0
        return np.ones(proba.shape[0], dtype=float) if cls == 1 else np.zeros(proba.shape[0], dtype=float)
    else:
        return proba[:, -1]


def _nanmean_or_none(values):
    arr = np.asarray(values, dtype=float)
    return None if np.all(np.isnan(arr)) else float(np.nanmean(arr))




def train_models(n_iter: int = 30, cv_splits: int = 6):
    # ===== Cargar y ordenar =====
    df = load_and_clean()
    df = df.sort_values(['id_estacion', 'fecha']).reset_index(drop=True)

    # ===== Conjuntos por tarea =====
    # ETc: requiere etc_penman conocido
    df_etc = df[df['etc_penman'].notna()].copy()

    # Lluvia: requiere lluvia_bin conocido (precip válido)
    df_rain = df[df['lluvia_bin'].notna()].copy()
    df_rain['lluvia_bin'] = df_rain['lluvia_bin'].astype('int8')

    # Estaciones con ambas clases (0 y 1) -> para CV y para entrenamiento final de lluvia
    has_pos = df_rain.groupby('id_estacion', observed=True)['lluvia_bin'].apply(lambda s: (s == 1).any())
    has_neg = df_rain.groupby('id_estacion', observed=True)['lluvia_bin'].apply(lambda s: (s == 0).any())
    valid_stations = has_pos[has_pos].index.intersection(has_neg[has_neg].index)
    df_rain_cv = df_rain[df_rain['id_estacion'].isin(valid_stations)].copy() if len(valid_stations) >= 1 else df_rain.copy()

    # ===== Features / Targets =====
    # ETc
    X_e, y_e, _, g_e, feats = features_targets(df_etc)
    splits_e, cv_strategy_e, unique_groups_e = _splits_for_task(X_e, g_e, cv_splits)

    # Lluvia (para CV)
    X_c_cv, _, y_c_cv, g_c_cv, _ = features_targets(df_rain_cv)
    splits_c, cv_strategy_c, unique_groups_c = _splits_for_task(X_c_cv, g_c_cv, cv_splits)

    # Lluvia (entrenamiento final SOLO con estaciones válidas)
    df_rain_train = df_rain_cv
    X_c_full, _, y_c_full, g_c_full, _ = features_targets(df_rain_train)

    # ====== Regressor (ETc) ======
    rmse_list, mae_list, r2_list = [], [], []
    for tr_idx, te_idx in splits_e:
        rfr_pipe, _ = _build_pipelines()
        rfr_pipe.fit(X_e.iloc[tr_idx], y_e[tr_idx])
        pred = rfr_pipe.predict(X_e.iloc[te_idx])
        y_te = y_e[te_idx]
        rmse_list.append(rmse_fn(y_te, pred))
        mae_list.append(mean_absolute_error(y_te, pred))
        r2_list.append(r2_score(y_te, pred))

    # Modelo final ETc
    rfr_pipe_full, _ = _build_pipelines()
    rfr_pipe_full.fit(X_e, y_e)
    joblib.dump(rfr_pipe_full, MODELS_DIR / 'modelo_etc.pkl')

    rfr_report = {
        'features': feats,
        'cv_strategy': cv_strategy_e,
        'folds_total': len(splits_e),
        'rmse_cv_mean': _nanmean_or_none(rmse_list),
        'mae_cv_mean':  _nanmean_or_none(mae_list),
        'r2_cv_mean':   _nanmean_or_none(r2_list),
        'n_groups': int(len(unique_groups_e)),
        'unique_stations': [str(g) for g in unique_groups_e]
    }

    # ====== Classifier (Probabilidad de lluvia) ======
    auc_list, ap_list, brier_list, f1_list = [], [], [], []
    auc_valid_folds = 0
    f1_valid_folds = 0

    for tr_idx, te_idx in splits_c:
        _, rfc_pipe = _build_pipelines()  # Pipeline: SimpleImputer + RandomForestClassifier
        rfc_pipe.fit(X_c_cv.iloc[tr_idx], y_c_cv[tr_idx])

        proba = _proba_class_one(rfc_pipe, X_c_cv.iloc[te_idx])
        y_te  = y_c_cv[te_idx]
        brier_list.append(brier_score_loss(y_te, proba))

        has_pos_fold = np.any(y_te == 1)
        has_neg_fold = np.any(y_te == 0)

        # PR-AUC (AP)
        if has_pos_fold and has_neg_fold:
            ap_list.append(average_precision_score(y_te, proba))
        elif has_pos_fold and not has_neg_fold:
            ap_list.append(1.0)
        else:
            ap_list.append(0.0)

        if has_pos_fold and has_neg_fold:
            auc_list.append(roc_auc_score(y_te, proba)); auc_valid_folds += 1
            pred = (proba >= 0.5).astype(int)
            f1_list.append(f1_score(y_te, pred));        f1_valid_folds += 1
        else:
            auc_list.append(np.nan)
            f1_list.append(np.nan)

    # Modelo final lluvia + calibración (isotónica) usando SOLO estaciones válidas
    _, rfc_base_full = _build_pipelines()  # mismo pipeline (imputer + RF)
    try:
        # Si el dataset es pequeño, 3–5 folds suele ir bien
        rfc_cal = CalibratedClassifierCV(estimator=rfc_base_full, method='isotonic', cv=min(5, max(3, len(np.unique(y_c_full)))))
        rfc_cal.fit(X_c_full, y_c_full)
        clf_to_save = rfc_cal
    except Exception:
        rfc_base_full.fit(X_c_full, y_c_full)
        clf_to_save = rfc_base_full

    joblib.dump(clf_to_save, MODELS_DIR / 'modelo_precipitacion.pkl')

    rfc_report = {
        'features': feats,
        'cv_strategy': cv_strategy_c,
        'folds_total': len(splits_c),
        'folds_auc_valid': int(auc_valid_folds),
        'folds_f1_valid':  int(f1_valid_folds),
        'roc_auc_cv_mean': _nanmean_or_none(auc_list),
        'pr_auc_cv_mean':  _nanmean_or_none(ap_list),
        'brier_cv_mean':   _nanmean_or_none(brier_list),
        'f1_cv_mean':      _nanmean_or_none(f1_list),
        'n_groups': int(len(unique_groups_c)),
        'unique_stations': [str(g) for g in unique_groups_c],
        'note': "Si folds válidos < total, hubo test sin ambas clases en algunos splits."
    }

    # Actualización del reporte general aquí, con EVAP_TANQUE_RF si está disponible
    report = {'ETC_RF': rfr_report, 'RAIN_RF': rfc_report}


    # ====== Regressor (Evap. Tanque A ~ Piché + meteo) ======
    if ('evap_tanque' in df.columns) and ('evap_piche' in df.columns):
        df_ev = df[df['evap_tanque'].notna() & df['evap_piche'].notna()].copy()
        if len(df_ev) >= 50:  # algo de tamaño mínimo
            feats_ev = [
                'evap_piche','temp_max','temp_min','hr_media','viento','rad_solar','vpd',
                'latitud','longitud','altitud','doy_sin','doy_cos','year','daylength','ra'
            ]
            X_ev = df_ev[feats_ev].copy()
            y_ev = df_ev['evap_tanque'].values
            g_ev = df_ev['id_estacion'].values
            splits_ev, cv_strategy_ev, uniq_ev = _splits_for_task(X_ev, g_ev, cv_splits)

            rmse_ev, mae_ev, r2_ev = [], [], []
            for tr, te in splits_ev:
                rfr_ev, _ = _build_pipelines()
                rfr_ev.fit(X_ev.iloc[tr], y_ev[tr])
                p = rfr_ev.predict(X_ev.iloc[te])
                rmse_ev.append(rmse_fn(y_ev[te], p))
                mae_ev.append(mean_absolute_error(y_ev[te], p))
                r2_ev.append(r2_score(y_ev[te], p))

            rfr_ev_full, _ = _build_pipelines()
            rfr_ev_full.fit(X_ev, y_ev)
            joblib.dump(rfr_ev_full, MODELS_DIR / 'modelo_evap_tanque.pkl')

            evap_report = {
                'features': feats_ev,
                'cv_strategy': cv_strategy_ev,
                'folds_total': len(splits_ev),
                'rmse_cv_mean': _nanmean_or_none(rmse_ev),
                'mae_cv_mean' : _nanmean_or_none(mae_ev),
                'r2_cv_mean'  : _nanmean_or_none(r2_ev),
                'n_groups': int(len(uniq_ev)),
                'unique_stations': [str(s) for s in uniq_ev]
            }
            report['EVAP_TANQUE_RF'] = evap_report # Añadir al reporte general
        else:
            evap_report = {'note': 'Muy pocos datos para entrenar EVAP_TANQUE_RF'}
            report['EVAP_TANQUE_RF'] = evap_report # Añadir al reporte general (incluso si hay pocos datos)
    else:
        evap_report = {'note': 'Columnas evap_tanque/evap_piche no disponibles'}
        report['EVAP_TANQUE_RF'] = evap_report # Añadir al reporte general

    # Añadir el timestamp 'trained_at' al reporte final
    report['trained_at'] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    (MODELS_DIR / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

    return report