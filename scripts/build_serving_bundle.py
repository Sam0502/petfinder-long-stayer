"""Build the serving bundle: preprocessors, bands, metrics, golden test set.

Run from the repo root:
    python scripts/build_serving_bundle.py

Inputs (local, gitignored):
    long_stay_model_result.txt, risk_bundle_result.json   (artifacts of the Kaggle notebook run)
    data/adoption/train.csv, train_json_features.csv, train_image_features.npz

Outputs (model_bundle/):
    long_stay_model.txt, risk_bundle.json, preprocessors.joblib, bands.json, metrics.json,
    golden_inputs.json, golden_embeddings.npz, golden_scores.csv
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.features import (  # noqa: E402
    FEATURE_COLUMNS, SENT_COLUMNS, META_COLUMNS, LISTING_COLUMNS, N_FOLDS, SEED,
    build_feature_matrix, fit_preprocessors, rescuer_folds, json_feature_frames,
)

DATA = ROOT / 'data' / 'adoption'
BUNDLE = ROOT / 'model_bundle'
BUNDLE.mkdir(exist_ok=True)

PARAMS = dict(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)
REPEAT_SEEDS = [42, 43, 44]
N_TREES = 440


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


def main():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    t_start = time.time()
    train = pd.read_csv(DATA / 'train.csv')
    y = (train.AdoptionSpeed == 4).astype(int).values
    desc_lower = train.Description.fillna('').str.lower()
    counts = train.RescuerID.value_counts()

    print('== JSON features')
    jf = pd.read_csv(DATA / 'train_json_features.csv').set_index('PetID').reindex(train.PetID)
    sent = jf.reindex(columns=SENT_COLUMNS).reset_index(drop=True)
    meta = jf.reindex(columns=META_COLUMNS).reset_index(drop=True)
    print(f'  sentiment coverage {(sent.sent_has_sentiment == 1).mean():.1%}, '
          f'meta coverage {meta.meta_n_labels.notna().mean():.1%}')

    print('== Image embeddings (cached train)')
    z = np.load(DATA / 'train_image_features.npz', allow_pickle=True)
    ids, X_img = list(z['ids']), z['X']
    pos = {pid: i for i, pid in enumerate(ids)}
    img_X = np.full((len(train), X_img.shape[1]), np.nan, np.float32)
    have = np.zeros(len(train), bool)
    for k, pid in enumerate(train.PetID):
        j = pos.get(pid)
        if j is not None:
            img_X[k] = X_img[j]
            have[k] = True
    print(f'  photo coverage {have.mean():.1%} ({have.sum():,}/{len(train):,})')
    assert have.mean() > 0.97, 'train image embeddings are not aligned — check the npz file'

    print('== Fit preprocessors (full train, unsupervised, fixed seed)')
    prep = fit_preprocessors(desc_lower.values, img_X, have)
    joblib.dump(prep, BUNDLE / 'preprocessors.joblib', compress=3)
    print('  saved preprocessors.joblib', round((BUNDLE / 'preprocessors.joblib').stat().st_size / 1e6, 2), 'MB')

    # copy the Kaggle-run booster + risk bundle
    shutil.copy2(ROOT / 'long_stay_model_result.txt', BUNDLE / 'long_stay_model.txt')
    shutil.copy2(ROOT / 'risk_bundle_result.json', BUNDLE / 'risk_bundle.json')
    risk_bundle = json.loads((BUNDLE / 'risk_bundle.json').read_text(encoding='utf-8'))
    booster = lgb.Booster(model_file=str(BUNDLE / 'long_stay_model.txt'))
    assert booster.feature_name() == FEATURE_COLUMNS == risk_bundle['features'], 'feature order mismatch'
    assert booster.num_trees() == risk_bundle['n_trees'] == N_TREES
    print('  booster + risk_bundle copied; features/order verified (108)')

    X_full = build_feature_matrix(train, sent, meta, prep, img_X, have, rescuer_counts=counts)
    assert X_full.shape == (len(train), 108)

    print('== Pipeline check: 3-repeat grouped OOF with the local feature code')
    t0 = time.time()
    rep_aucs, rep_oofs, rep_trees = [], [], []
    for rep_seed in REPEAT_SEEDS:
        folds = rescuer_folds(train, seed=rep_seed)
        oof, trees = np.zeros(len(train)), []
        for i, j in folds:
            p_fold = fit_preprocessors(desc_lower.iloc[i].values, img_X[i], have[i])
            Xtr = build_feature_matrix(train.iloc[i].reset_index(drop=True), sent.iloc[i].reset_index(drop=True),
                                       meta.iloc[i].reset_index(drop=True), p_fold, img_X[i], have[i],
                                       rescuer_counts=counts)
            Xva = build_feature_matrix(train.iloc[j].reset_index(drop=True), sent.iloc[j].reset_index(drop=True),
                                       meta.iloc[j].reset_index(drop=True), p_fold, img_X[j], have[j],
                                       rescuer_counts=counts)
            m = lgb.LGBMClassifier(**PARAMS, random_state=rep_seed).fit(
                Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
                callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[j] = m.predict_proba(Xva)[:, 1]
            trees.append(m.best_iteration_)
        auc = roc_auc_score(y, oof)
        rep_aucs.append(auc)
        rep_oofs.append(oof)
        rep_trees += trees
        print(f'  seed {rep_seed}: AUC {auc:.4f}  trees ~{np.mean(trees):.0f}  ({time.time() - t0:.0f}s)', flush=True)
    oof_mean = np.mean(rep_oofs, axis=0)
    local_auc, local_sd = float(np.mean(rep_aucs)), float(np.std(rep_aucs))
    nb_auc, nb_sd = risk_bundle['grouped_cv_auc'], risk_bundle['grouped_cv_auc_sd']
    print(f'  local OOF  AUC {local_auc:.4f} ± {local_sd:.4f}  trees ~{np.mean(rep_trees):.0f}')
    print(f'  notebook   AUC {nb_auc:.4f} ± {nb_sd:.4f}  trees ~{risk_bundle["n_trees"]}')
    drift = abs(local_auc - nb_auc)
    print(f'  |difference| = {drift:.4f}')
    if drift > 0.003:
        print('  WARNING: pipeline differs from the notebook by more than 0.003 AUC — inspect before shipping.')

    print('== Kaggle booster vs locally retrained booster on X_full')
    final_local = lgb.LGBMClassifier(**{**PARAMS, 'n_estimators': N_TREES}, random_state=SEED).fit(X_full, y)
    p_k = booster.predict(X_full)
    p_l = final_local.predict_proba(X_full)[:, 1]
    diff = np.abs(p_k - p_l)
    print(f'  corr {np.corrcoef(p_k, p_l)[0, 1]:.6f}  mean|diff| {diff.mean():.5f}  max|diff| {diff.max():.4f}  '
          f'in-sample AUC kaggle {roc_auc_score(y, p_k):.4f} / local {roc_auc_score(y, p_l):.4f}')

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
              f'OOF long-stay {bands["bands"][key]["oof_rate_pct"]:.1f}%  share {bands["bands"][key]["share_pct"]:.1f}%')
    (BUNDLE / 'bands.json').write_text(json.dumps(bands, indent=2), encoding='utf-8')

    # ---- metrics for the /about model card
    dec = risk_bundle['calibration_deciles']
    ablation = [
        ('base (listing + rescuer features)', 0.7622, 0.0033, 0.0),
        ('+ description sentiment', 0.7617, 0.0019, -0.0005),
        ('+ first-photo Vision labels/colours', 0.7727, 0.0012, 0.0111),
        ('+ description TF-IDF (SVD 20)', 0.7673, 0.0051, -0.0055),
        ('+ first-photo embedding (PCA 32)', 0.7839, 0.0026, 0.0167),
    ]
    metrics = {
        'bundle_version': 'long-stay-v1.0',
        'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'target': 'long_stay = 1 when AdoptionSpeed == 4 (not adopted within 100 days)',
        'data': {
            'train_listings': 14993, 'test_listings': 3972,
            'train_rescuers': 5595, 'test_rescuers': 1518,
            'test_rescuers_seen_in_train_pct': 0.0,
            'base_rate_pct': 28.0, 'n_long_stay': 4197,
            'photo_coverage_pct': 97.7, 'sentiment_coverage_pct': 96.3,
            'pawpularity_photos': 9912, 'features': 108,
        },
        'validation': {
            'grouped_auc': 0.7839, 'grouped_auc_sd': 0.0026,
            'n_folds': 5, 'repeats': REPEAT_SEEDS, 'grouped_by': 'RescuerID',
            'base_grouped_auc': 0.7622, 'base_grouped_auc_sd': 0.0033,
            'random_folds_base_auc': 0.8172, 'single_split_grouped_ref_auc': 0.7663,
            'age_only_auc': 0.6431, 'photos_only_auc': 0.5800,
            'local_oof_recompute_auc': round(local_auc, 4), 'local_oof_recompute_sd': round(local_sd, 4),
            'local_oof_trees_mean': round(float(np.mean(rep_trees)), 0),
            'local_vs_kaggle_booster_corr': round(float(np.corrcoef(p_k, p_l)[0, 1]), 6),
            'local_vs_kaggle_booster_mean_abs_diff': round(float(diff.mean()), 5),
        },
        'ablation': [
            {'model': m, 'auc': a, 'std': s, 'gain': g} for m, a, s, g in ablation
        ],
        'image_only_logistic_auc': {'auc': 0.6682, 'std': 0.0004},
        'calibration_deciles': [
            {'decile': int(k), 'listings': int(v['listings']), 'actual_pct': float(v['actual']), 'predicted_pct': float(v['predicted'])}
            for k, v in sorted(dec.items(), key=lambda kv: int(kv[0]))
        ],
        'slices': [
            {'group': 'Dogs', 'listings': 8132, 'long_stay_rate_pct': 30, 'auc': 0.792},
            {'group': 'Cats', 'listings': 6861, 'long_stay_rate_pct': 26, 'auc': 0.789},
            {'group': 'Age 0–3 months', 'listings': 7952, 'long_stay_rate_pct': 18, 'auc': 0.790},
            {'group': 'Age 4+ months', 'listings': 7041, 'long_stay_rate_pct': 39, 'auc': 0.744},
            {'group': 'Rescuer with 1 listing', 'listings': 3783, 'long_stay_rate_pct': 44, 'auc': 0.735},
            {'group': 'Rescuer with 20+ listings', 'listings': 4479, 'long_stay_rate_pct': 18, 'auc': 0.786},
            {'group': 'No photos', 'listings': 341, 'long_stay_rate_pct': 62, 'auc': 0.697},
        ],
        'pawpularity': {
            'flags_best_abs_r': 0.024, 'predict_mean_rmse': 20.59,
            'flags_ridge_rmse': 20.61, 'flags_ridge_corr': -0.01,
            'embedding_ridge_rmse': 18.32, 'embedding_ridge_corr': 0.46,
        },
        'deployment': {
            'n_trees': 440, 'size_kb': 775, 'latency_ms_per_1000': 20.0,
            'microseconds_per_listing': 20,
            'monthly_scorings_per_1000_users': 20000,
            'monthly_cpu_sec_per_1000_users': 0.4,
        },
        'top_features_gain_pct': [
            ['rescuer_listings', 15.2], ['age_months', 12.4], ['mixed_breed', 5.2], ['img_pc4', 3.9],
            ['sterilized', 3.5], ['meta_crop_height', 3.4], ['img_pc5', 3.2], ['meta_max_label_score', 2.9],
            ['state', 2.6], ['meta_crop_area', 2.1],
        ],
        'reason_example': {
            'pet_id': '79e5de9a7', 'risk_pct': 93.0, 'actually_long_stay': 0,
            'reasons': [
                {'text': 'Age: 24 months', 'contribution': 0.586},
                {'text': 'Mixed breed', 'contribution': 0.454},
                {'text': 'Quantity: 20 animals in the listing', 'contribution': 0.398},
                {'text': 'State: Negeri Sembilan', 'contribution': 0.321},
                {'text': 'Photo crop height', 'contribution': 0.273},
                {'text': 'First-photo appearance pattern', 'contribution': 0.212},
            ],
        },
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
            'pawpularity_photos_sec': 191, 'pawpularity_photos': 9912,
        },
        'limitations': [
            'Trained on ~15k historical Malaysian listings from one platform; performance on other rescuer populations and species is unverified.',
            'The score ranks risk; it does not show that sponsorship causes faster adoption. That needs an A/B test.',
            'The image lift depends on an ImageNet-pretrained EfficientNet-B0; a domain-tuned encoder could do better.',
            'The riskiest decile is 68.6% long-stay, so roughly one in three pets there is still adopted within 100 days.',
            'Weaker slices: single-listing rescuers (AUC 0.735) and no-photo listings (0.697).',
        ],
    }
    (BUNDLE / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print('  saved bands.json + metrics.json')

    # ---- golden test set (self-contained: raw listing fields + sent/meta dicts + embeddings)
    from app.model_service import ModelService

    svc = ModelService(BUNDLE)
    rng = np.random.RandomState(SEED)
    n = len(train)
    chosen = []

    def add_rows(idx_list, k):
        pool = [int(i) for i in idx_list if int(i) not in chosen]
        if len(pool) > k:
            pool = list(rng.choice(pool, size=k, replace=False))
        chosen.extend(pool)

    add_rows(np.where(~have)[0], 4)
    add_rows(np.where(sent.sent_has_sentiment.values == 0)[0], 4)
    add_rows(np.where(meta.meta_n_labels.isna().values)[0], 4)
    order = np.argsort(oof_mean)
    bins = np.array_split(order, 10)
    for b in bins:
        add_rows(b, 3)
    if len(chosen) < 36:
        add_rows(np.arange(n), 36 - len(chosen))
    chosen = chosen[:36]

    real_inputs, embs = [], []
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
        real_inputs.append({
            'golden_id': f'train_{k:02d}', 'listing': listing, 'sent': sent_dict, 'meta': meta_dict,
            'has_embedding': emb_row is not None, 'embedding_row': emb_row,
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
    np.savez_compressed(BUNDLE / 'golden_embeddings.npz', X=np.stack(embs).astype(np.float32))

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
        rc = pd.Series({listing['RescuerID']: rec['rescuer_listings']})
        X = svc.build_matrix(df, sent_df, meta_df, emb, have_row, rescuer_counts=rc)
        risk = float(svc.predict_matrix(X)[0])
        rows.append({'golden_id': rec['golden_id'], 'kind': 'real', 'expected_risk': risk,
                     'expected_band': svc.band_for(risk)})
    for rec in fresh:
        out = svc.score_single(rec['listing'])
        rows.append({'golden_id': rec['golden_id'], 'kind': 'fresh', 'expected_risk': out['risk'],
                     'expected_band': out['band']})
    pd.DataFrame(rows).to_csv(BUNDLE / 'golden_scores.csv', index=False)
    print(f'  saved golden set: {len(real_inputs)} real + {len(fresh)} fresh rows; '
          f'embeddings {len(embs)} x 1280')

    # sanity: reason example matches the notebook
    rr = svc.explain_matrix(X_full.iloc[[int(np.where(train.PetID.values == "79e5de9a7")[0])]])[0][0]
    print('  reason sanity (79e5de9a7):', [(r['text'], r['contribution']) for r in rr[:3]])

    print(f'\nDone in {time.time() - t_start:.0f}s ->', BUNDLE)


if __name__ == '__main__':
    main()
