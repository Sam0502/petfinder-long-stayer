"""Legacy baseline ablation (LightGBM, 108 features) — notebook Section 4 reference.

Not the shipped serving pipeline: the production bundle is the 195-feature XGBoost
model built by `scripts/build_serving_bundle.py` and served from `app/`.

Follows the starter notebook's section 6, locally and reproducibly:
    base -> + description sentiment -> + first-photo Vision labels/colours -> + description TF-IDF
         -> + first-photo EfficientNet-B0 features

Every transformer that learns from data (TF-IDF/SVD, image PCA) is fit on the training folds only,
inside each rescuer-grouped fold, so no validation listing leaks into the representation.
Uses the exact same rescuer-grouped folds and LightGBM parameters as the starter notebook.

Usage:
    python src/train_eval.py                 # full ablation
    python src/train_eval.py --skip-images   # before image features exist
Outputs:
    artifacts/ablation.csv, artifacts/eval_summary.json, artifacts/long_stay_model.txt
"""
import argparse
import json
import os
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADOPT = os.path.join(ROOT, 'data', 'adoption')
ART = os.path.join(ROOT, 'artifacts')
os.makedirs(ART, exist_ok=True)

PARAMS = dict(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=40, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def load_all(use_images=True):
    train = pd.read_csv(os.path.join(ADOPT, 'train.csv'))
    train['long_stay'] = (train.AdoptionSpeed == 4).astype(int)
    desc = train.Description.fillna('').str.lower()
    y = train.long_stay.values

    base = pd.DataFrame({
        'dog': (train.Type == 1).astype(int), 'age_months': train.Age, 'mixed_breed': (train.Breed1 == 307).astype(int),
        'two_breeds': (train.Breed2 > 0).astype(int), 'gender': train.Gender, 'maturity_size': train.MaturitySize,
        'fur_length': train.FurLength, 'vaccinated': train.Vaccinated, 'dewormed': train.Dewormed,
        'sterilized': train.Sterilized, 'health': train.Health, 'quantity': train.Quantity, 'fee': train.Fee,
        'state': train.State.astype('category'), 'photos': train.PhotoAmt, 'videos': train.VideoAmt,
        'n_colors': (train[['Color1', 'Color2', 'Color3']] > 0).sum(axis=1),
        'has_name': train.Name.notna().astype(int), 'desc_words': desc.str.split().str.len(),
        'rescuer_listings': train.RescuerID.map(train.RescuerID.value_counts()),
        'mentions_spay_neuter': desc.str.contains(r'neuter|spay|steril').astype(int),
        'mentions_vet': desc.str.contains(r'\bvet|medical|treatment').astype(int),
    })

    jf = pd.read_csv(os.path.join(ADOPT, 'train_json_features.csv')).set_index('PetID').reindex(train.PetID)
    jf.index = train.index
    sent_cols = ['sent_doc_score', 'sent_doc_magnitude', 'sent_n_sentences', 'sent_min_sentence_score',
                 'sent_mean_sentence_score', 'sent_max_sentence_score', 'sent_mean_sentence_magnitude',
                 'sent_n_entities', 'sent_mean_entity_salience', 'sent_mean_entity_score', 'sent_n_entity_types',
                 'sent_is_english']
    meta_cols = [c for c in jf.columns if c.startswith('meta_') and c not in ('meta_has_metadata',)]
    sent = jf[sent_cols].copy()
    meta = jf[meta_cols].copy()

    # description text -> TF-IDF + SVD is computed inside folds; expose raw descriptions
    texts = train.Description.fillna('').str.lower().values

    img = None
    if use_images:
        img_path = os.path.join(ADOPT, 'train_image_features.npz')
        if os.path.exists(img_path):
            z = np.load(img_path, allow_pickle=True)
            pos = {pid: i for i, pid in enumerate(z['ids'])}
            X = np.full((len(train), z['X'].shape[1]), np.nan, np.float32)
            have = np.zeros(len(train), bool)
            for i, pid in enumerate(train.PetID):
                j = pos.get(pid)
                if j is not None:
                    X[i] = z['X'][j]
                    have[i] = True
            img = (X, have)
            print(f'image features: {have.sum()} / {len(train)} listings covered ({have.mean():.1%})')
    return train, y, base, sent, meta, texts, img


def rescuer_folds(train):
    """The starter notebook's exact rescuer-grouped folds: rescuer IDs sorted, seed-42 permutation mod 5."""
    rescuers = np.sort(train.RescuerID.unique())
    rescuer_fold = pd.Series(np.random.RandomState(42).permutation(len(rescuers)) % 5, index=rescuers)
    group_fold = train.RescuerID.map(rescuer_fold).values
    return [(np.where(group_fold != f)[0], np.where(group_fold == f)[0]) for f in range(5)]


def tfidf_svd_fold(texts, tr_idx, va_idx, n_components=20):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20000, sublinear_tf=True)
    A = vec.fit_transform(texts[tr_idx])
    B = vec.transform(texts[va_idx])
    svd = TruncatedSVD(n_components=n_components, random_state=0)
    A = svd.fit_transform(A)
    B = svd.transform(B)
    cols = [f'txt_svd{i}' for i in range(n_components)]
    return pd.DataFrame(A, index=tr_idx, columns=cols), pd.DataFrame(B, index=va_idx, columns=cols)


def fit_predict(name, base, extras, folds, y, run_base=None, cv_fn=None):
    """Train LightGBM on base (+ extra frames) with the given folds; return OOF AUC and predictions."""
    oof = np.zeros(len(y))
    trees = []
    for i, j in folds:
        parts_tr = [base.iloc[i].reset_index(drop=True)]
        parts_va = [base.iloc[j].reset_index(drop=True)]
        for frame in extras:
            if frame is None:
                continue
            parts_tr.append(frame.iloc[i].reset_index(drop=True))
            parts_va.append(frame.iloc[j].reset_index(drop=True))
        Xtr = pd.concat(parts_tr, axis=1)
        Xva = pd.concat(parts_va, axis=1)
        m = lgb.LGBMClassifier(**PARAMS).fit(Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
                                              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[j] = m.predict_proba(Xva)[:, 1]
        trees.append(m.best_iteration_)
    auc = roc_auc_score(y, oof)
    print(f'  {name:<44} AUC {auc:.4f}  (mean trees {np.mean(trees):.0f})', flush=True)
    return oof, trees, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-images', action='store_true')
    args = ap.parse_args()

    train, y, base, sent, meta, texts, img = load_all(use_images=not args.skip_images)
    folds = rescuer_folds(train)

    # ---------- baselines ----------
    print('\nBaselines and reference models:')
    print(f'  age only (older = riskier)                   AUC {roc_auc_score(y, base.age_months):.4f}')
    print(f'  photos only (fewer = riskier)                AUC {roc_auc_score(y, -base.photos):.4f}')

    results = {}
    oof_random = np.zeros(len(y))
    skf = StratifiedKFold(5, shuffle=True, random_state=42).split(base, y)
    for i, j in skf:
        m = lgb.LGBMClassifier(**PARAMS).fit(base.iloc[i], y[i], eval_set=[(base.iloc[j], y[j])], eval_metric='auc',
                                              callbacks=[lgb.early_stopping(100, verbose=False)])
        oof_random[j] = m.predict_proba(base.iloc[j])[:, 1]
    results['random folds (base)'] = roc_auc_score(y, oof_random)
    print(f'  base model, random folds                     AUC {results["random folds (base)"]:.4f}  (leaky reference)')

    # ---------- incremental ablation (rescuer-grouped folds) ----------
    print('\nAblation with rescuer-grouped folds:')
    steps = [('base (notebook features)', [])]
    steps.append(('+ description sentiment', [sent]))
    steps.append(('+ first-photo Vision labels/colours', [sent, meta]))
    steps.append(('+ description TF-IDF (SVD 20)', [sent, meta, 'tfidf']))

    oof = {}
    trees = {}
    for name, extras in steps:
        if extras == [sent, meta, 'tfidf']:
            # TF-IDF/SVD is fit inside each fold
            oof_arr, tree_list = np.zeros(len(y)), []
            for i, j in folds:
                Xtr = pd.concat([base.iloc[i].reset_index(drop=True), sent.iloc[i].reset_index(drop=True),
                                 meta.iloc[i].reset_index(drop=True)], axis=1)
                Xva = pd.concat([base.iloc[j].reset_index(drop=True), sent.iloc[j].reset_index(drop=True),
                                 meta.iloc[j].reset_index(drop=True)], axis=1)
                A, B = tfidf_svd_fold(texts, i, j)
                Xtr = pd.concat([Xtr, A.reset_index(drop=True)], axis=1)
                Xva = pd.concat([Xva, B.reset_index(drop=True)], axis=1)
                m = lgb.LGBMClassifier(**PARAMS).fit(Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
                                                      callbacks=[lgb.early_stopping(100, verbose=False)])
                oof_arr[j] = m.predict_proba(Xva)[:, 1]
                tree_list.append(m.best_iteration_)
            auc = roc_auc_score(y, oof_arr)
            print(f'  {name:<44} AUC {auc:.4f}  (mean trees {np.mean(tree_list):.0f})', flush=True)
        else:
            oof_arr, tree_list, auc = fit_predict(name, base, extras, folds, y)
        oof[name] = oof_arr
        trees[name] = tree_list
        results[name] = auc

    # ---------- image features ----------
    Ximg, have = img if img is not None else (None, None)
    if Ximg is not None:
        n_comp = 32
        pca_cols = [f'img_pc{i}' for i in range(n_comp)]
        # PCA fit inside each fold on covered listings only; missing listings -> zeros (after mean centring -> 0 PCs)
        feats_img = pd.DataFrame(np.zeros((len(train), n_comp), np.float32), columns=pca_cols)
        for i, j in folds:
            ci = i[have[i]]
            pca = PCA(n_components=n_comp, random_state=0)
            pca.fit(Ximg[ci])
            feats_img.iloc[i] = pca.transform(np.nan_to_num(Ximg[i], nan=0.0)).astype(np.float32) * have[i, None]
            feats_img.iloc[j] = pca.transform(np.nan_to_num(Ximg[j], nan=0.0)).astype(np.float32) * have[j, None]

        # image features on their own (logistic regression on 32 PCs)
        oof_img_alone = np.zeros(len(y))
        for i, j in folds:
            clf = LogisticRegression(max_iter=2000, C=0.5).fit(feats_img.iloc[i], y[i])
            oof_img_alone[j] = clf.predict_proba(feats_img.iloc[j])[:, 1]
        results['image features only (logistic on 32 PCs)'] = roc_auc_score(y, oof_img_alone)
        print(f'  image features only (logistic on 32 PCs)     AUC {results["image features only (logistic on 32 PCs)"]:.4f}', flush=True)

        # add image PCs to everything
        oof_arr, tree_list = np.zeros(len(y)), []
        for i, j in folds:
            Xtr = pd.concat([base.iloc[i].reset_index(drop=True), sent.iloc[i].reset_index(drop=True),
                             meta.iloc[i].reset_index(drop=True), feats_img.iloc[i].reset_index(drop=True)], axis=1)
            Xva = pd.concat([base.iloc[j].reset_index(drop=True), sent.iloc[j].reset_index(drop=True),
                             meta.iloc[j].reset_index(drop=True), feats_img.iloc[j].reset_index(drop=True)], axis=1)
            A, B = tfidf_svd_fold(texts, i, j)
            Xtr = pd.concat([Xtr, A.reset_index(drop=True)], axis=1)
            Xva = pd.concat([Xva, B.reset_index(drop=True)], axis=1)
            m = lgb.LGBMClassifier(**PARAMS).fit(Xtr, y[i], eval_set=[(Xva, y[j])], eval_metric='auc',
                                                  callbacks=[lgb.early_stopping(100, verbose=False)])
            oof_arr[j] = m.predict_proba(Xva)[:, 1]
            tree_list.append(m.best_iteration_)
        auc = roc_auc_score(y, oof_arr)
        name = '+ first-photo EfficientNet-B0 (PCA 32)'
        print(f'  {name:<44} AUC {auc:.4f}  (mean trees {np.mean(tree_list):.0f})', flush=True)
        oof[name] = oof_arr
        trees[name] = tree_list
        results[name] = auc

    # ---------- save ablation ----------
    tab = pd.Series(results).to_frame('roc_auc')
    tab.to_csv(os.path.join(ART, 'ablation.csv'))
    print('\nSummary:')
    print(tab.round(4).to_string())

    best_name = max((k for k in results if k.startswith('+')), key=lambda k: results[k])
    best_oof = oof[best_name]
    pd.DataFrame({'PetID': train.PetID, 'long_stay': y, 'long_stay_risk_oof': best_oof}).to_csv(
        os.path.join(ART, 'long_stay_risk_oof.csv'), index=False)
    dec = pd.qcut(best_oof, 10, labels=False)
    d = pd.DataFrame({'dec': dec + 1, 'y': y, 'p': best_oof}).groupby('dec').agg(
        n=('y', 'size'), actual=('y', 'mean'), predicted=('p', 'mean')) * [1, 100, 100]
    print(f'\nRisk deciles for "{best_name}":')
    print(d.round(1).to_string())
    d.to_csv(os.path.join(ART, 'deciles.csv'))

    summary = {'results': results, 'best': best_name, 'best_auc': results[best_name],
               'deciles': d.round(2).to_dict(orient='index'), 'mean_trees': {k: float(np.mean(v)) for k, v in trees.items()}}
    with open(os.path.join(ART, 'eval_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()
