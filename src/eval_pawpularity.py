"""Does the photo itself predict attention (Pawpularity)? Flags vs. EfficientNet-B0 features.

Replicates the starter notebook's section-5/6 claims on the local data:
  * the 12 yes/no composition flags: correlation with Pawpularity and CV RMSE
  * ridge regression on the 1280-d image embedding: CV RMSE and correlation
Baseline is the training mean (no features).

Usage:
    python src/eval_pawpularity.py
Outputs:
    artifacts/pawpularity_summary.json
"""
import json
import os
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAW = os.path.join(ROOT, 'data', 'pawpularity')
ART = os.path.join(ROOT, 'artifacts')
os.makedirs(ART, exist_ok=True)

train = pd.read_csv(os.path.join(PAW, 'train.csv'))
flags = [c for c in train.columns if c not in ('Id', 'Pawpularity')]
y = train.Pawpularity.values.astype(float)

corr = train[flags].corrwith(train.Pawpularity)
print('Flag correlations with Pawpularity (max |r| = {:.3f}):'.format(corr.abs().max()))
print(corr.round(3).to_string())

kf = KFold(5, shuffle=True, random_state=0)


def cv_ridge(X, name, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)):
    oof = np.zeros(len(y))
    for tr, va in kf.split(X):
        m = RidgeCV(alphas=alphas).fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
    rmse = mean_squared_error(y, oof) ** 0.5
    r = np.corrcoef(y, oof)[0, 1]
    print(f'  {name:<42} RMSE {rmse:.2f}  corr {r:.2f}')
    return rmse, float(r)


# mean baseline (5-fold CV so it is comparable)
oof_mean = np.zeros(len(y))
for tr, va in kf.split(train):
    oof_mean[va] = y[tr].mean()
rmse_mean = mean_squared_error(y, oof_mean) ** 0.5
print(f'\nMean baseline (CV):                          RMSE {rmse_mean:.2f}')

res = {'mean_baseline_rmse': rmse_mean,
       'flag_corr': {k: float(v) for k, v in corr.items()},
       'flag_corr_max_abs': float(corr.abs().max())}

rmse_flags, r_flags = cv_ridge(train[flags].values.astype(float), '12 composition flags (ridge)')
res['flags_rmse'] = rmse_flags
res['flags_corr'] = r_flags

feat_path = os.path.join(PAW, 'train_image_features.npz')
if os.path.exists(feat_path):
    z = np.load(feat_path, allow_pickle=True)
    pos = {pid: i for i, pid in enumerate(z['ids'])}
    X = np.stack([z['X'][pos[i]] for i in train.Id])
    print(f'  image features: {X.shape}')
    rmse_img, r_img = cv_ridge(X, 'EfficientNet-B0 embedding (ridge)',
                               alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0))
    res['image_rmse'] = rmse_img
    res['image_corr'] = r_img
else:
    print('image feature file not found yet:', feat_path)

with open(os.path.join(ART, 'pawpularity_summary.json'), 'w') as f:
    json.dump(res, f, indent=2)
print('\nsaved', os.path.join(ART, 'pawpularity_summary.json'))
