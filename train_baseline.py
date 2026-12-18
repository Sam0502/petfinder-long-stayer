"""Legacy baseline: reproduce the early notebook's rescuer-grouped LightGBM long-stay model.

This is an exploration/reference script for the 108-feature LightGBM baseline, not the
shipped serving model. The shipped bundle is the 195-feature XGBoost model built by
`scripts/build_serving_bundle.py` and served from `app/`.

Usage: python train_baseline.py
Outputs: artifacts/long_stay_model.txt, artifacts/long_stay_risk_oof.csv, prints metrics.
"""
import os
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(ROOT, 'artifacts')
os.makedirs(ART, exist_ok=True)

train = pd.read_csv(os.path.join(ROOT, 'data/adoption/train.csv'))
train['long_stay'] = (train.AdoptionSpeed == 4).astype(int)
desc = train.Description.fillna('').str.lower()
y = train.long_stay.values


def build_features(df, rescuer_counts, desc_lower):
    return pd.DataFrame({
        'dog': (df.Type == 1).astype(int), 'age_months': df.Age, 'mixed_breed': (df.Breed1 == 307).astype(int),
        'two_breeds': (df.Breed2 > 0).astype(int), 'gender': df.Gender, 'maturity_size': df.MaturitySize,
        'fur_length': df.FurLength, 'vaccinated': df.Vaccinated, 'dewormed': df.Dewormed, 'sterilized': df.Sterilized,
        'health': df.Health, 'quantity': df.Quantity, 'fee': df.Fee, 'state': df.State.astype('category'),
        'photos': df.PhotoAmt, 'videos': df.VideoAmt, 'n_colors': (df[['Color1', 'Color2', 'Color3']] > 0).sum(axis=1),
        'has_name': df.Name.notna().astype(int), 'desc_words': desc_lower.str.split().str.len(),
        'rescuer_listings': df.RescuerID.map(rescuer_counts),
        'mentions_spay_neuter': desc_lower.str.contains(r'neuter|spay|steril').astype(int),
        'mentions_vet': desc_lower.str.contains(r'\bvet|medical|treatment').astype(int),
    })


X = build_features(train, train.RescuerID.value_counts(), desc)
params = dict(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def run_cv(folds):
    oof, trees = np.zeros(len(y)), []
    for i, j in folds:
        m = lgb.LGBMClassifier(**params).fit(X.iloc[i], y[i], eval_set=[(X.iloc[j], y[j])], eval_metric='auc',
                                              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[j] = m.predict_proba(X.iloc[j])[:, 1]
        trees.append(m.best_iteration_)
    return oof, trees


# Exact same grouped folds as the notebook: rescuer IDs sorted, permuted with seed 42, mod 5.
rescuers = np.sort(train.RescuerID.unique())
rescuer_fold = pd.Series(np.random.RandomState(42).permutation(len(rescuers)) % 5, index=rescuers)
group_fold = train.RescuerID.map(rescuer_fold).values
grouped_folds = [(np.where(group_fold != f)[0], np.where(group_fold == f)[0]) for f in range(5)]

oof_random, _ = run_cv(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
t0 = time.time()
oof_group, trees = run_cv(grouped_folds)
print(f'grouped CV trained in {time.time() - t0:.1f}s, mean trees {np.mean(trees):.0f}')

res = pd.Series({
    'age only (older = riskier)': roc_auc_score(y, X.age_months),
    'photos only (fewer = riskier)': roc_auc_score(y, -X.photos),
    'LightGBM, rescuer-grouped folds': roc_auc_score(y, oof_group),
    'LightGBM, random folds': roc_auc_score(y, oof_random),
}).sort_values()
print(res.round(4).to_string())

dec = pd.qcut(oof_group, 10, labels=False)
d = pd.DataFrame({'dec': dec + 1, 'y': y, 'p': oof_group}).groupby('dec').agg(
    n=('y', 'size'), actual=('y', 'mean'), predicted=('p', 'mean')) * [1, 100, 100]
print('\nrisk deciles (1 = safest):')
print(d.round(1).to_string())

seg = {'dogs': train.Type == 1, 'cats': train.Type == 2, 'age 0-3 months': train.Age <= 3,
       'age 4+ months': train.Age > 3, 'rescuer with 1 listing': X.rescuer_listings == 1,
       'rescuer with 20+ listings': X.rescuer_listings >= 20, 'no photos': train.PhotoAmt == 0}
print('\nwithin-group AUC:')
for k, m in seg.items():
    print(f'  {k:<26} n={int(m.sum()):>5}  long-stay {y[m].mean():.0%}  AUC {roc_auc_score(y[m], oof_group[m]):.3f}')

final = lgb.LGBMClassifier(**{**params, 'n_estimators': int(np.mean(trees))}).fit(X, y)
model_path = os.path.join(ART, 'long_stay_model.txt')
final.booster_.save_model(model_path)
print(f'\nmodel: {int(np.mean(trees))} trees, {os.path.getsize(model_path) / 1024:.0f} KB')

sample = X.sample(1000, random_state=0)
t0 = time.perf_counter()
for _ in range(20):
    final.predict_proba(sample)
print(f'scoring 1,000 listings: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms')

imp = pd.Series(final.booster_.feature_importance('gain'), index=X.columns)
print('\nmost useful features (share of split gain):')
print((imp / imp.sum() * 100).sort_values(ascending=False).head(8).round(1).to_string())

pd.DataFrame({'PetID': train.PetID, 'long_stay': y, 'long_stay_risk_oof': oof_group}).to_csv(
    os.path.join(ART, 'long_stay_risk_oof.csv'), index=False)
print('\nsaved artifacts to', ART)
