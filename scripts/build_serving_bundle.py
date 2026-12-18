"""Build the serving bundle: preprocessors, model, bands, metrics, golden test set.

Run from the repo root:
    python scripts/build_serving_bundle.py

The shipped model is the winning configuration from the Kaggle notebook
(single XGBoost, 195 features: listing + sentiment + Vision + TF-IDF SVD 20 +
first-photo PCA 32 + rescuer profile v1 + engineered features + mean-of-up-to-4-photo
PCA 32). The notebook artifact itself is not needed: the booster is retrained
locally with the same fixed tree count / seed / split protocol.

Inputs (local, gitignored):
    data/adoption/train.csv, train_json_features.csv,
    train_image_features.npz (first photo), adoption_photo_embeddings_mean4.npz

Outputs (model_bundle/):
    long_stay_model.json, risk_bundle.json, preprocessors.joblib, bands.json, metrics.json,
    golden_inputs.json, golden_embeddings.npz, golden_scores.csv

Developer shortcut: `--oof-cache <npz>` reuses a saved 3-seed OOF .npz
(produced by the same fold loop below) instead of recomputing it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.features import (  # noqa: E402
    FEATURE_COLUMNS, SENT_COLUMNS, META_COLUMNS, LISTING_COLUMNS, PROFILE_COLUMNS,
    N_FOLDS, SEED, build_feature_matrix, fit_preprocessors, rescuer_folds,
)
from app.model_service import ModelService  # noqa: E402

DATA = ROOT / 'data' / 'adoption'
BUNDLE = ROOT / 'model_bundle'
BUNDLE.mkdir(exist_ok=True)

BUNDLE_VERSION = 'long-stay-v1.1'
MODEL_FILE = 'long_stay_model.json'
REPEAT_SEEDS = [42, 43, 44]
N_FOLDS = 5

# Winning single-model config from notebook Section 10.10 (XGBoost hist, depth 5).
XGB_PARAMS = dict(n_estimators=2000, learning_rate=0.02, max_depth=5, min_child_weight=5,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method='hist',
                  enable_categorical=True, eval_metric='auc', early_stopping_rounds=100,
                  n_jobs=-1)

# Reference numbers from the Kaggle notebook run (result notebook, 3-repeat grouped CV).
NOTEBOOK_GROUPED_AUC = 0.8024
NOTEBOOK_GROUPED_AUC_SD = 0.0010
NOTEBOOK_LGBM_GROUPED_AUC = 0.7836
NOTEBOOK_LGBM_GROUPED_AUC_SD = 0.0020
NOTEBOOK_BASE_GROUPED_AUC = 0.7622
NOTEBOOK_BASE_GROUPED_AUC_SD = 0.0033
NOTEBOOK_ABLATION = [
    ('base (listing + rescuer features)', 0.7622, 0.0033),
    ('+ description sentiment', 0.7621, 0.0019),
    ('+ first-photo Vision labels/colours', 0.7718, 0.0009),
    ('+ description TF-IDF (SVD 20)', 0.7676, 0.0050),
    ('+ first-photo embedding (PCA 32)', 0.7836, 0.0020),
]
NOTEBOOK_IMAGE_ONLY_AUC = {'auc': 0.6682, 'std': 0.0004}
NOTEBOOK_RANDOM_FOLDS_BASE_AUC = 0.8172
NOTEBOOK_SINGLE_SPLIT_REF_AUC = 0.7663
NOTEBOOK_AGE_ONLY_AUC = 0.6431
NOTEBOOK_PHOTOS_ONLY_AUC = 0.5800
NOTEBOOK_PAW = {
    'flags_best_abs_r': 0.024, 'predict_mean_rmse': 20.59,
    'flags_ridge_rmse': 20.61, 'flags_ridge_corr': -0.01,
    'embedding_ridge_rmse': 18.32, 'embedding_ridge_corr': 0.46,
}


def to_py(v):
    """JSON-safe value (NaN -> None)."""
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def load_aligned(path, pet_ids, n_cols=1280):
    """Load an embeddings npz (ids, X) aligned to ``pet_ids`` -> (X, have)."""
    z = np.load(path, allow_pickle=True)
    ids, Xz = [str(i) for i in z['ids']], np.asarray(z['X'], dtype=np.float32)
    pos = {pid: i for i, pid in enumerate(ids)}
    X = np.full((len(pet_ids), n_cols), np.nan, np.float32)
    have = np.zeros(len(pet_ids), bool)
    for k, pid in enumerate(pet_ids):
        j = pos.get(str(pid))
        if j is not None:
            X[k] = Xz[j]
            have[k] = True
    return X, have


def run_local_oof(train, y, desc_lower, img_X, have, m_img, m_have, sent, meta, counts):
    """Honest 3-repeat, 5-fold rescuer-grouped OOF for the final config."""
    from sklearn.metrics import roc_auc_score

    t0 = time.time()
    aucs, rep_oofs, all_trees = [], [], []
    for rep_seed in REPEAT_SEEDS:
        folds = rescuer_folds(train, seed=rep_seed)
        oof, trees = np.zeros(len(train)), []
        for i, j in folds:
            p_fold = fit_preprocessors(
                desc_lower.iloc[i].values, img_X[i], have[i],
                multi_embeddings=m_img[i], multi_have=m_have[i], listings_df=train)
            Xtr = build_feature_matrix(
                train.iloc[i], sent.iloc[i], meta.iloc[i], p_fold,
                embeddings=img_X[i], have_photo=have[i], rescuer_counts=counts,
                multi_embeddings=m_img[i], multi_have=m_have[i], snapshot_df=train)
            Xva = build_feature_matrix(
                train.iloc[j], sent.iloc[j], meta.iloc[j], p_fold,
                embeddings=img_X[j], have_photo=have[j], rescuer_counts=counts,
                multi_embeddings=m_img[j], multi_have=m_have[j], snapshot_df=train)
            assert Xtr.shape == (len(i), len(FEATURE_COLUMNS)), Xtr.shape
            assert Xva.shape == (len(j), len(FEATURE_COLUMNS)), Xva.shape
            m = xgb.XGBClassifier(**XGB_PARAMS, random_state=rep_seed)
            m.fit(Xtr, y[i], eval_set=[(Xva, y[j])], verbose=False)
            oof[j] = m.predict_proba(Xva)[:, 1]
            trees.append(int(getattr(m, 'best_iteration', 0)) + 1)
        auc = roc_auc_score(y, oof)
        aucs.append(auc)
        rep_oofs.append(oof)
        all_trees += trees
        print(f'  seed {rep_seed}: AUC {auc:.4f}  trees ~{np.mean(trees):.0f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    return {
        'aucs': np.asarray(aucs), 'oofs': np.stack(rep_oofs),
        'trees': np.asarray(all_trees), 'y': y,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof-cache', default=None,
                    help='optional .npz with local 3-seed OOF to reuse (must match seeds/folds)')
    args = ap.parse_args(argv)

    from sklearn.metrics import roc_auc_score

    t_start = time.time()
    train = pd.read_csv(DATA / 'train.csv')
    test = pd.read_csv(DATA / 'test.csv')
    y = (train.AdoptionSpeed == 4).astype(int).values
    desc_lower = train.Description.fillna('').str.lower()
    counts = train.RescuerID.value_counts()
    test_counts = test.RescuerID.value_counts()

    print('== JSON features')
    jf = pd.read_csv(DATA / 'train_json_features.csv').set_index('PetID').reindex(train.PetID)
    sent = jf.reindex(columns=SENT_COLUMNS).reset_index(drop=True)
    meta = jf.reindex(columns=META_COLUMNS).reset_index(drop=True)
    print(f'  sentiment coverage {(sent.sent_has_sentiment == 1).mean():.1%}, '
          f'meta coverage {meta.meta_n_labels.notna().mean():.1%}')

    print('== Image embeddings (cached train: first photo + mean of up to 4 photos)')
    img_X, have = load_aligned(DATA / 'train_image_features.npz', train.PetID)
    m_img, m_have = load_aligned(DATA / 'adoption_photo_embeddings_mean4.npz', train.PetID)
    print(f'  first-photo coverage {have.mean():.1%} ({have.sum():,}/{len(train):,}); '
          f'mean4 coverage {m_have.mean():.1%} ({m_have.sum():,}/{len(train):,})')
    assert have.mean() > 0.97 and m_have.mean() > 0.97, 'image embeddings are not aligned'

    print('== Fit preprocessors (full train, unsupervised, fixed seed)')
    prep = fit_preprocessors(
        desc_lower.values, img_X, have,
        multi_embeddings=m_img, multi_have=m_have, listings_df=train)
    joblib.dump(prep, BUNDLE / 'preprocessors.joblib', compress=3)
    print('  saved preprocessors.joblib',
          round((BUNDLE / 'preprocessors.joblib').stat().st_size / 1e6, 2), 'MB')

    X_full = build_feature_matrix(
        train, sent, meta, prep, embeddings=img_X, have_photo=have, rescuer_counts=counts,
        multi_embeddings=m_img, multi_have=m_have, snapshot_df=train)
    assert X_full.shape == (len(train), len(FEATURE_COLUMNS))
    print(f'  full-train feature matrix {X_full.shape}')

    # ---- honest local OOF check (or reuse saved 3-seed OOF)
    print('== Pipeline check: 3-repeat grouped OOF with the local feature code')
    if args.oof_cache:
        z = np.load(args.oof_cache, allow_pickle=True)
        oofs = np.asarray(z['oofs'], dtype=float)
        rep_trees = [int(t) for t in z['trees']]
        assert oofs.shape == (len(REPEAT_SEEDS), len(train)), oofs.shape
        oof_aucs = [float(roc_auc_score(y, o)) for o in oofs]
        print(f'  reused OOF cache {args.oof_cache}: per-seed {[round(a, 4) for a in oof_aucs]}')
    else:
        res = run_local_oof(train, y, desc_lower, img_X, have, m_img, m_have,
                            sent, meta, counts)
        oofs = res['oofs']
        oof_aucs = [float(a) for a in res['aucs']]
        rep_trees = [int(t) for t in res['trees']]
    rep_aucs = oof_aucs
    oof_mean = np.mean(oofs, axis=0)
    local_auc, local_sd = float(np.mean(rep_aucs)), float(np.std(rep_aucs))
    print(f'  local OOF  AUC {local_auc:.4f} +/- {local_sd:.4f}  '
          f'mean trees {np.mean(rep_trees):.0f}')
    print(f'  notebook   AUC {NOTEBOOK_GROUPED_AUC:.4f} +/- {NOTEBOOK_GROUPED_AUC_SD:.4f}  '
          f'trees ~658')
    drift = abs(local_auc - NOTEBOOK_GROUPED_AUC)
    print(f'  |difference| = {drift:.4f}')
    if drift > 0.003:
        print('  WARNING: pipeline differs from the notebook by more than 0.003 AUC - inspect before shipping.')
    assert not (drift > 0.003), 'local OOF drifted from notebook reference'

    # ---- final model: fixed tree count = mean OOF trees, seed 42, no early stopping
    n_trees = int(round(float(np.mean(rep_trees))))
    print(f'== Train final XGBoost on all {len(train):,} listings ({n_trees} trees, seed {SEED})')
    t0 = time.time()
    final_params = {**XGB_PARAMS, 'n_estimators': n_trees, 'random_state': SEED}
    final_params.pop('early_stopping_rounds', None)
    final = xgb.XGBClassifier(**final_params)
    final.fit(X_full, y, verbose=False)
    model_path = BUNDLE / MODEL_FILE
    final.get_booster().save_model(str(model_path))
    size_kb = model_path.stat().st_size / 1024
    print(f'  trained in {time.time() - t0:.0f}s; saved {MODEL_FILE} {size_kb:.0f} KB')
    assert int(final.get_booster().num_boosted_rounds()) == n_trees

    # in-sample sanity (ranking sanity only; validation is the OOF above)
    print(f'  in-sample AUC {roc_auc_score(y, final.predict_proba(X_full)[:, 1]):.4f}')

    # ---- latency (same path as ModelService.predict_matrix: DMatrix build + booster.predict)
    sample = X_full.sample(1000, random_state=0)
    booster = final.get_booster()

    def _score_sample(X):
        d = xgb.DMatrix(X, enable_categorical=True)
        return booster.predict(d)

    _score_sample(sample)
    t0 = time.perf_counter()
    for _ in range(20):
        _score_sample(sample)
    per_1000_ms = (time.perf_counter() - t0) / 20 * 1000
    per_listing_ms = per_1000_ms / 1000
    print(f'  scoring 1,000 listings: {per_1000_ms:.1f} ms ({per_listing_ms * 1000:.0f} microseconds per listing)')

    # ---- gain importance for the model card
    gain = booster.get_score(importance_type='total_gain')
    gain_s = pd.Series({c: float(gain.get(c, 0.0)) for c in X_full.columns})
    gain_pct = (gain_s / gain_s.sum() * 100).sort_values(ascending=False)
    top10 = [(name, round(float(pct), 1)) for name, pct in gain_pct.head(10).items()]
    print('  top features by total gain (%):', top10)

    # ---- risk bands from grouped OOF scores
    cuts = {
        'critical': float(np.quantile(oof_mean, 0.90)),
        'high': float(np.quantile(oof_mean, 0.80)),
        'watch': float(np.quantile(oof_mean, 0.50)),
    }

    def band_mask(key):
        if key == 'critical':
            return oof_mean >= cuts['critical']
        if key == 'high':
            return (oof_mean >= cuts['high']) & (oof_mean < cuts['critical'])
        if key == 'watch':
            return (oof_mean >= cuts['watch']) & (oof_mean < cuts['high'])
        return oof_mean < cuts['watch']

    band_meta = {
        'critical': ('Critical', 'Riskiest 10%'),
        'high': ('High', '80th–90th percentile'),
        'watch': ('Watch', '50th–80th percentile'),
        'lower': ('Lower', 'Safest half'),
    }
    bands = {
        'method': 'Quantile cutoffs of rescuer-grouped out-of-fold predictions on the 14,993 training listings '
                  '(3 repeats x 5 folds, seeds 42-44). Historical rates are observed long-stay shares in those bands.',
        'cutoffs': {k: round(v, 6) for k, v in cuts.items()},
        'bands': {},
    }
    for key in ('critical', 'high', 'watch', 'lower'):
        m = band_mask(key)
        label, rng = band_meta[key]
        bands['bands'][key] = {
            'key': key, 'label': label, 'range': rng,
            'min_score': 0.0 if key == 'lower' else round(cuts[key], 6),
            'max_score': 1.0 if key == 'critical' else round(cuts[{'high': 'critical', 'watch': 'high', 'lower': 'watch'}[key]], 6),
            'oof_rate_pct': round(float(y[m].mean() * 100), 1),
            'share_pct': round(float(m.mean() * 100), 1),
            'listings': int(m.sum()),
        }
        print(f'  band {key:<8} cutoff >= {bands["bands"][key]["min_score"]:.3f}  '
              f'OOF long-stay {bands["bands"][key]["oof_rate_pct"]:.1f}%  '
              f'share {bands["bands"][key]["share_pct"]:.1f}%')
    (BUNDLE / 'bands.json').write_text(json.dumps(bands, indent=2), encoding='utf-8')

    # ---- calibration deciles from the averaged OOF scores
    dec = pd.qcut(oof_mean, 10, labels=False, duplicates='drop')
    dec_df = (pd.DataFrame({'decile': dec + 1, 'actual': y, 'predicted': oof_mean})
              .groupby('decile').agg(listings=('actual', 'size'), actual=('actual', 'mean'),
                                     predicted=('predicted', 'mean')))
    dec_df[['actual', 'predicted']] *= 100
    calibration_deciles = {
        int(k): {'listings': int(v['listings']), 'actual': round(float(v['actual']), 3),
                 'predicted': round(float(v['predicted']), 3)}
        for k, v in dec_df.iterrows()
    }

    # ---- error slices on the averaged OOF
    slices_spec = {
        'Dogs': train.Type == 1, 'Cats': train.Type == 2,
        'Age 0–3 months': train.Age <= 3, 'Age 4+ months': train.Age > 3,
        'Rescuer with 1 listing': train.RescuerID.map(counts) == 1,
        'Rescuer with 20+ listings': train.RescuerID.map(counts) >= 20,
        'No photos': train.PhotoAmt == 0,
    }
    slices = []
    for label, mask in slices_spec.items():
        m = mask.values
        slices.append({
            'group': label, 'listings': int(m.sum()),
            'long_stay_rate_pct': round(float(y[m].mean() * 100), 1),
            'auc': round(float(roc_auc_score(y[m], oof_mean[m])), 3),
        })
        print(f'  slice {label:<26} n={int(m.sum()):>5}  rate {y[m].mean() * 100:4.1f}%  '
              f'AUC {slices[-1]["auc"]:.3f}')

    # ---- risk_bundle.json
    risk_bundle = {
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'model_file': MODEL_FILE,
        'model_type': 'xgboost.XGBClassifier (hist, 195 features, categorical state)',
        'features': FEATURE_COLUMNS,
        'params': {k: v for k, v in final_params.items() if k not in ('n_jobs',)},
        'n_trees': n_trees,
        'grouped_cv_auc': round(local_auc, 4),
        'grouped_cv_auc_sd': round(local_sd, 4),
        'repeats': REPEAT_SEEDS,
        'random_cv_auc': NOTEBOOK_RANDOM_FOLDS_BASE_AUC,
        'calibration_deciles': {str(k): {**v, 'actual_pct': v['actual'],
                                         'predicted_pct': v['predicted']}
                                for k, v in calibration_deciles.items()},
        'latency_ms_per_1000': round(per_1000_ms, 2),
        'size_kb': round(size_kb, 1),
        'note': 'Single XGBoost on 195 features (listing + sentiment + Vision + TF-IDF SVD + '
                'first-photo PCA + rescuer profile v1 + engineered + mean4-photo PCA). '
                'grouped_cv_auc is the local 3-repeat grouped OOF recompute; the Kaggle notebook '
                f'reported {NOTEBOOK_GROUPED_AUC:.4f} +/- {NOTEBOOK_GROUPED_AUC_SD:.4f} (~658 trees). '
                'Rank listings by risk; show reasons; do not treat the score as a precise probability.',
    }
    (BUNDLE / 'risk_bundle.json').write_text(json.dumps(risk_bundle, indent=2), encoding='utf-8')
    print('  saved risk_bundle.json (features 195, n_trees', n_trees, ')')

    svc = ModelService(BUNDLE)

    # ---- reason example: riskiest OOF listing explained by the shipped model
    idx_ex = int(np.argmax(oof_mean))
    X_ex = X_full.iloc[[idx_ex]]
    ex_reasons, _ = svc.explain_matrix(X_ex)[0]
    reason_example = {
        'pet_id': str(train.PetID.iloc[idx_ex]),
        'risk_pct': round(float(oof_mean[idx_ex]) * 100, 1),
        'actually_long_stay': int(y[idx_ex]),
        'reasons': [
            {'text': r['text'], 'contribution': round(float(r['contribution']), 3)}
            for r in ex_reasons[:6]
        ],
    }

    # ---- metrics.json for the /about model card
    ablation = [
        {'model': m, 'auc': a, 'std': s,
         'gain': 0.0 if k == 0 else round(a - NOTEBOOK_ABLATION[k - 1][1], 4)}
        for k, (m, a, s) in enumerate(NOTEBOOK_ABLATION)
    ]
    ablation.append({
        'model': '+ rescuer profile, engineered features, mean4 photos, XGBoost (shipped)',
        'auc': round(local_auc, 4), 'std': round(local_sd, 4),
        'gain': round(local_auc - NOTEBOOK_ABLATION[-1][1], 4),
    })
    seen_test = test.RescuerID.isin(set(train.RescuerID.unique())).mean() * 100
    m = {
        'bundle_version': BUNDLE_VERSION,
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'target': 'long_stay = 1 when AdoptionSpeed == 4 (not adopted within 100 days)',
        'data': {
            'train_listings': int(len(train)), 'test_listings': int(len(test)),
            'train_rescuers': int(train.RescuerID.nunique()), 'test_rescuers': int(test.RescuerID.nunique()),
            'test_rescuers_seen_in_train_pct': round(float(seen_test), 1),
            'base_rate_pct': round(float(y.mean() * 100), 1), 'n_long_stay': int(y.sum()),
            'photo_coverage_pct': round(float(m_have.mean() * 100), 1),
            'sentiment_coverage_pct': round(float((sent.sent_has_sentiment == 1).mean() * 100), 1),
            'pawpularity_photos': 9912, 'features': len(FEATURE_COLUMNS),
        },
        'validation': {
            'grouped_auc': round(local_auc, 4), 'grouped_auc_sd': round(local_sd, 4),
            'n_folds': N_FOLDS, 'repeats': REPEAT_SEEDS, 'grouped_by': 'RescuerID',
            'base_grouped_auc': NOTEBOOK_BASE_GROUPED_AUC, 'base_grouped_auc_sd': NOTEBOOK_BASE_GROUPED_AUC_SD,
            'random_folds_base_auc': NOTEBOOK_RANDOM_FOLDS_BASE_AUC,
            'single_split_grouped_ref_auc': NOTEBOOK_SINGLE_SPLIT_REF_AUC,
            'age_only_auc': NOTEBOOK_AGE_ONLY_AUC, 'photos_only_auc': NOTEBOOK_PHOTOS_ONLY_AUC,
            'local_oof_recompute_auc': round(local_auc, 4), 'local_oof_recompute_sd': round(local_sd, 4),
            'local_oof_per_seed_auc': [round(a, 4) for a in rep_aucs],
            'local_oof_trees_mean': round(float(np.mean(rep_trees)), 0),
            'notebook_grouped_auc': NOTEBOOK_GROUPED_AUC, 'notebook_grouped_auc_sd': NOTEBOOK_GROUPED_AUC_SD,
            'notebook_lgbm_baseline_auc': NOTEBOOK_LGBM_GROUPED_AUC,
            'notebook_lgbm_baseline_sd': NOTEBOOK_LGBM_GROUPED_AUC_SD,
            'local_vs_kaggle_booster_corr': None,
            'local_vs_kaggle_booster_mean_abs_diff': None,
        },
        'ablation': ablation,
        'image_only_logistic_auc': NOTEBOOK_IMAGE_ONLY_AUC,
        'calibration_deciles': [
            {'decile': int(k), 'listings': int(v['listings']),
             'actual_pct': round(float(v['actual']), 1),
             'predicted_pct': round(float(v['predicted']), 1)}
            for k, v in sorted(calibration_deciles.items())
        ],
        'slices': slices,
        'pawpularity': NOTEBOOK_PAW,
        'deployment': {
            'n_trees': n_trees, 'size_kb': round(size_kb, 1),
            'latency_ms_per_1000': round(per_1000_ms, 1),
            'microseconds_per_listing': round(per_listing_ms * 1000, 1),
            'monthly_scorings_per_1000_users': 20000,
            'monthly_cpu_sec_per_1000_users': round(20000 * per_listing_ms / 1000, 1),
        },
        'top_features_gain_pct': [[n, p] for n, p in top10],
        'reason_example': reason_example,
        'cost': {
            'hosting_usd_month': [7, 12],
            'inference_usd_month': 0.0,
            'total_usd_month': [8, 13],
            'per_1000_active_users_usd_month': 0.01,
            'scenario': {
                'active_users': 1000, 'conversion_pct': 5, 'avg_pledge_rm': 25,
                'gross_rm_month': 1250, 'processing_fees_rm_month': 88, 'hosting_rm_month': 50,
                'net_to_rescues_rm_month': 1110,
            },
        },
        'runtime': {
            'notebook_compute': 'Tesla T4', 'internet': 'on — used only to download the 20.5 MB EfficientNet-B0 weights',
            'json_parse_sec': 141, 'adoption_photos_sec': 172, 'adoption_photos': 14652,
            'pawpularity_photos_sec': 139, 'pawpularity_photos': 9912,
        },
        'limitations': [
            'Trained on ~15k historical Malaysian listings from one platform; performance on other rescuer populations and species is unverified.',
            'The score ranks risk; it does not show that sponsorship causes faster adoption. That needs an A/B test.',
            'The image lift depends on an ImageNet-pretrained EfficientNet-B0; a domain-tuned encoder could do better.',
            f'The riskiest decile is {calibration_deciles[max(calibration_deciles)]["actual"]:.1f}% long-stay, '
            f'so about {100 - calibration_deciles[max(calibration_deciles)]["actual"]:.0f}% of pets there are still adopted within 100 days.',
            'Rescuer profile features use a snapshot of the rescuer\'s listings; a brand-new rescuer with one listing falls back to a single-row profile and scores weaker (see slices).',
            'Weak slices: single-listing rescuers and no-photo listings (see slices).',
        ],
    }
    (BUNDLE / 'metrics.json').write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding='utf-8')
    print('  saved metrics.json')

    # ---- golden test set (raw fields + sent/meta + first/mean4 embeddings + snapshot profile)
    rp_all = profile_all(train)
    rng = np.random.RandomState(SEED)
    n = len(train)
    chosen = []

    def add_rows(idx_list, k):
        pool = [int(i) for i in idx_list if int(i) not in chosen]
        if len(pool) > k:
            pool = list(rng.choice(pool, size=k, replace=False))
        chosen.extend(pool)

    add_rows(np.where(~have)[0], 4)
    add_rows(np.where((sent.sent_has_sentiment.values == 0))[0], 4)
    add_rows(np.where(meta.meta_n_labels.isna().values)[0], 4)
    order = np.argsort(oof_mean)
    bins = np.array_split(order, 10)
    for b in bins:
        add_rows(b, 3)
    if len(chosen) < 36:
        add_rows(np.arange(n), 36 - len(chosen))
    chosen = chosen[:36]

    real_inputs, embs, multi_embs = [], [], []
    for k, idx in enumerate(chosen):
        row = train.iloc[idx]
        listing = {c: to_py(row[c]) for c in LISTING_COLUMNS}
        if listing.get('Description') is None:
            listing['Description'] = ''
        if listing.get('RescuerID') is None:
            listing['RescuerID'] = '__new__'
        rc = int(counts.get(row.RescuerID, 1))
        sent_dict = {c: to_py(sent.iloc[idx][c]) for c in SENT_COLUMNS}
        meta_dict = {c: to_py(meta.iloc[idx][c]) for c in META_COLUMNS}
        emb_row = None
        if have[idx]:
            emb_row = len(embs)
            embs.append(img_X[idx].astype(np.float32))
        multi_row = None
        if m_have[idx]:
            multi_row = len(multi_embs)
            multi_embs.append(m_img[idx].astype(np.float32))
        profile = {c: to_py(rp_all.iloc[idx][c]) for c in PROFILE_COLUMNS}
        real_inputs.append({
            'golden_id': f'train_{k:02d}', 'listing': listing, 'sent': sent_dict, 'meta': meta_dict,
            'has_embedding': emb_row is not None, 'embedding_row': emb_row,
            'has_multi_embedding': multi_row is not None, 'multi_embedding_row': multi_row,
            'profile': profile,
            'rescuer_listings': rc, 'pet_id': row.PetID,
        })

    fresh = [
        {'golden_id': 'fresh_01', 'listing': {
            'Type': 1, 'Age': 3, 'Breed1': 307, 'Breed2': 0, 'Gender': 1, 'Color1': 1, 'Color2': 2, 'Color3': 0,
            'MaturitySize': 1, 'FurLength': 1, 'Vaccinated': 2, 'Dewormed': 2, 'Sterilized': 2, 'Health': 1,
            'Quantity': 1, 'Fee': 0, 'State': 41326, 'RescuerID': '__new__', 'VideoAmt': 0,
            'Description': 'Friendly mixed-breed puppy, playful and good with children. Needs a loving home.',
            'Name': 'Biscuit', 'PhotoAmt': 0}},
        {'golden_id': 'fresh_02', 'listing': {
            'Type': 2, 'Age': 24, 'Breed1': 0, 'Breed2': 0, 'Gender': 2, 'Color1': 1, 'Color2': 0, 'Color3': 0,
            'MaturitySize': 2, 'FurLength': 2, 'Vaccinated': 3, 'Dewormed': 3, 'Sterilized': 3, 'Health': 1,
            'Quantity': 1, 'Fee': 50, 'State': 41380, 'RescuerID': '__new__', 'VideoAmt': 0,
            'Description': '', 'PhotoAmt': 0}},
        {'golden_id': 'fresh_03', 'listing': {
            'Type': 1, 'Age': 60, 'Breed1': 307, 'Breed2': 307, 'Gender': 3, 'Color1': 1, 'Color2': 2, 'Color3': 3,
            'MaturitySize': 4, 'FurLength': 2, 'Vaccinated': 1, 'Dewormed': 1, 'Sterilized': 2, 'Health': 2,
            'Quantity': 5, 'Fee': 0, 'State': 41326, 'RescuerID': '__new__', 'VideoAmt': 1,
            'Description': 'Five rescue dogs looking for a home.  They are vaccinated and dewormed, please contact the vet for records.',
            'Name': 'Pack', 'PhotoAmt': 5}},
        {'golden_id': 'fresh_04', 'listing': {
            'Type': 2, 'Age': 8, 'Breed1': 0, 'Breed2': 0, 'Gender': 2, 'Color1': 1, 'Color2': 0, 'Color3': 0,
            'MaturitySize': 1, 'FurLength': 1, 'Vaccinated': 2, 'Dewormed': 3, 'Sterilized': 3, 'Health': 3,
            'Quantity': 1, 'Fee': 100, 'State': 99999, 'RescuerID': '__new__', 'VideoAmt': 0,
            'Description': 'Kitten with a minor eye issue, treatment ongoing.   We will arrange spaying later.',
            'Name': '', 'PhotoAmt': 2}},
    ]

    (BUNDLE / 'golden_inputs.json').write_text(
        json.dumps({'real': real_inputs, 'fresh': fresh}, indent=1), encoding='utf-8')
    np.savez_compressed(BUNDLE / 'golden_embeddings.npz',
                        X=np.stack(embs).astype(np.float32),
                        multi_X=np.stack(multi_embs).astype(np.float32))

    # expected scores, computed through the serving ModelService (same code the test uses)
    def nan(v):
        return np.nan if v is None else v

    rows = []
    for rec in real_inputs:
        listing = dict(rec['listing'])
        df = pd.DataFrame([listing])
        sent_df = pd.DataFrame([{c: nan(rec['sent'][c]) for c in SENT_COLUMNS}])
        meta_df = pd.DataFrame([{c: nan(rec['meta'][c]) for c in META_COLUMNS}])
        emb = have_row = None
        if rec['has_embedding']:
            emb = embs[rec['embedding_row']][None, :]
            have_row = np.array([True])
        multi = multi_have = None
        if rec['has_multi_embedding']:
            multi = multi_embs[rec['multi_embedding_row']][None, :]
            multi_have = np.array([True])
        rc = pd.Series({listing['RescuerID']: rec['rescuer_listings']})
        prof_df = pd.DataFrame([rec['profile']])
        X = svc.build_matrix(df, sent_df, meta_df, emb, have_row, rescuer_counts=rc,
                             multi_embeddings=multi, multi_have=multi_have, profile_df=prof_df)
        risk = float(svc.predict_matrix(X)[0])
        rows.append({'golden_id': rec['golden_id'], 'kind': 'real', 'expected_risk': risk,
                     'expected_band': svc.band_for(risk)})
    for rec in fresh:
        out = svc.score_single(rec['listing'])
        rows.append({'golden_id': rec['golden_id'], 'kind': 'fresh', 'expected_risk': out['risk'],
                     'expected_band': out['band']})
    pd.DataFrame(rows).to_csv(BUNDLE / 'golden_scores.csv', index=False)
    print(f'  saved golden set: {len(real_inputs)} real + {len(fresh)} fresh rows; '
          f'embeddings {len(embs)} first + {len(multi_embs)} mean4 (1280-d)')

    # sanity: reason example
    rr = svc.explain_matrix(X_full.iloc[[idx_ex]])[0][0]
    print(f'  reason sanity ({train.PetID.iloc[idx_ex]}):',
          [(r['text'], r['contribution']) for r in rr[:3]])

    print(f'\nDone in {time.time() - t_start:.0f}s ->', BUNDLE)


def profile_all(train):
    """Full-train rescuer profile rows (same function used by the notebook §10.3)."""
    from app.features import rescuer_profile_features
    return rescuer_profile_features(train)


if __name__ == '__main__':
    main()
