"""Serving wrapper around the exported model bundle.

Loads the XGBoost booster, the frozen preprocessors and the ONNX
EfficientNet-B0 encoder. Every score comes from the exact feature pipeline in
``app.features`` (same code used to build the golden test set).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from app.features import (
    FEATURE_COLUMNS, LISTING_COLUMNS, SENT_COLUMNS, META_COLUMNS, STATE_CATEGORIES,
    build_feature_matrix, preprocess_pil_for_embed, embed_batch_onnx,
)
from app.reasons import build_reasons, group_for

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_DIR = Path(os.environ.get('MODEL_BUNDLE_DIR', REPO_ROOT / 'model_bundle'))

# Defaults for optional listing fields when a rescuer scores a brand-new listing.
LISTING_DEFAULTS = {
    'Type': 1, 'Age': 12, 'Breed1': 0, 'Breed2': 0, 'Gender': 3, 'Color1': 0, 'Color2': 0,
    'Color3': 0, 'MaturitySize': 2, 'FurLength': 2, 'Vaccinated': 3, 'Dewormed': 3,
    'Sterilized': 3, 'Health': 1, 'Quantity': 1, 'Fee': 0, 'State': None, 'RescuerID': '__new__',
    'VideoAmt': 0, 'Description': '', 'Name': None, 'PhotoAmt': 0,
}


def normalize_listing(listing: dict) -> dict:
    """Fill defaults / coerce types for a fresh listing payload."""
    row = dict(LISTING_DEFAULTS)
    for k in LISTING_COLUMNS:
        if k in listing and listing[k] is not None and listing[k] != '':
            row[k] = listing[k]
    for k in ('Type', 'Age', 'Breed1', 'Breed2', 'Gender', 'Color1', 'Color2', 'Color3',
              'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health',
              'Quantity', 'Fee', 'VideoAmt', 'PhotoAmt'):
        try:
            row[k] = int(float(row[k]))
        except (TypeError, ValueError):
            row[k] = LISTING_DEFAULTS[k]
    if row['Name'] in (None, '', 'null'):
        row['Name'] = None
    else:
        row['Name'] = str(row['Name']).strip()[:100] or None
    row['Description'] = str(row.get('Description') or '')
    if row.get('State') in (None, ''):
        row['State'] = None
    else:
        try:
            row['State'] = int(float(row['State']))
        except (TypeError, ValueError):
            row['State'] = None
    if row['State'] not in STATE_CATEGORIES:
        row['State'] = None
    row['RescuerID'] = str(row.get('RescuerID') or '__new__')
    # Fields the model expects but that are derived/not user editable
    row['Age'] = max(0, row['Age'])
    row['Quantity'] = max(1, row['Quantity'])
    row['Fee'] = max(0, row['Fee'])
    row['PhotoAmt'] = max(0, row['PhotoAmt'])
    row['VideoAmt'] = max(0, row['VideoAmt'])
    if row['Type'] not in (1, 2):
        row['Type'] = 1
    return row


class ModelService:
    def __init__(self, bundle_dir=None):
        self.bundle_dir = Path(bundle_dir) if bundle_dir else DEFAULT_BUNDLE_DIR
        self.meta = json.loads((self.bundle_dir / 'risk_bundle.json').read_text(encoding='utf-8'))
        self.bands = json.loads((self.bundle_dir / 'bands.json').read_text(encoding='utf-8'))
        self.prep = joblib.load(self.bundle_dir / 'preprocessors.joblib')
        self.state_categories = [int(c) for c in self.prep.get('state_categories', STATE_CATEGORIES)]
        if self.state_categories != list(STATE_CATEGORIES):
            # keep features.py and preprocessors aligned
            raise RuntimeError('preprocessors.joblib state categories differ from app.features')
        import xgboost as xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(self.bundle_dir / self.meta['model_file']))
        names = list(getattr(self.booster, 'feature_names', None) or [])
        if names != FEATURE_COLUMNS or self.meta['features'] != FEATURE_COLUMNS:
            raise RuntimeError('booster / risk_bundle feature order does not match app.features.FEATURE_COLUMNS')
        types = list(getattr(self.booster, 'feature_types', None) or [])
        if len(types) == len(FEATURE_COLUMNS) and types[FEATURE_COLUMNS.index('state')] != 'c':
            raise RuntimeError('state feature was not trained as a categorical in this booster')
        if int(self.booster.num_boosted_rounds()) != int(self.meta['n_trees']):
            raise RuntimeError('booster trees do not match risk_bundle n_trees')
        self.onnx_path = self.bundle_dir / 'efficientnet_b0_embed.onnx'
        self._onnx = None
        self._onnx_lock = threading.Lock()
        self.bundle_version = json.loads((self.bundle_dir / 'metrics.json').read_text(encoding='utf-8')).get('bundle_version')

    # ------------------------------------------------------------------ image embedding
    def _session(self):
        with self._onnx_lock:
            if self._onnx is None:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = min(8, os.cpu_count() or 1)
                opts.inter_op_num_threads = 1
                self._onnx = ort.InferenceSession(str(self.onnx_path), sess_options=opts,
                                                  providers=['CPUExecutionProvider'])
            return self._onnx

    def embed_pil(self, images, batch_size=32):
        """List of PIL images -> (n, 1280) float32 embeddings via the ONNX encoder."""
        if not images:
            return np.zeros((0, 1280), dtype=np.float32)
        sess = self._session()
        outs = []
        buf = []
        for im in images:
            buf.append(preprocess_pil_for_embed(im))
            if len(buf) >= batch_size:
                outs.append(embed_batch_onnx(sess, buf))
                buf = []
        if buf:
            outs.append(embed_batch_onnx(sess, buf))
        return np.concatenate(outs, axis=0).astype(np.float32)

    def embed_path(self, path):
        """One image path -> (1280,) float32 embedding or None if unreadable."""
        from PIL import Image
        try:
            with Image.open(path) as im:
                return self.embed_pil([im], batch_size=1)[0]
        except Exception:
            return None

    # ------------------------------------------------------------------ scoring
    def _dmatrix(self, X):
        if list(X.columns) != FEATURE_COLUMNS:
            X = X[FEATURE_COLUMNS]
        dtype = X['state'].dtype
        if not isinstance(dtype, pd.CategoricalDtype) or list(dtype.categories) != self.state_categories:
            X = X.copy()
            X['state'] = pd.Categorical(X['state'], categories=self.state_categories)
        return xgb.DMatrix(X, enable_categorical=True)

    def build_matrix(self, listings_df, sent_df=None, meta_df=None, embeddings=None,
                     have_photo=None, rescuer_counts=None, multi_embeddings=None,
                     multi_have=None, snapshot_df=None, profile_df=None):
        n = len(listings_df)
        if sent_df is None:
            sent_df = pd.DataFrame([{'sent_has_sentiment': 0}] * n).reindex(columns=SENT_COLUMNS)
        if meta_df is None:
            meta_df = pd.DataFrame([{}] * n).reindex(columns=META_COLUMNS)
        return build_feature_matrix(listings_df, sent_df, meta_df, self.prep,
                                    embeddings=embeddings, have_photo=have_photo,
                                    rescuer_counts=rescuer_counts,
                                    multi_embeddings=multi_embeddings, multi_have=multi_have,
                                    snapshot_df=snapshot_df, profile_df=profile_df)

    def predict_matrix(self, X):
        return np.asarray(self.booster.predict(self._dmatrix(X)), dtype=np.float64)

    def explain_matrix(self, X):
        """TreeSHAP contributions for every row -> list of (reasons, grouped)."""
        contribs = np.asarray(self.booster.predict(self._dmatrix(X), pred_contribs=True), dtype=float)
        if contribs.ndim == 1:
            contribs = contribs[None, :]
        out = []
        vals = X[FEATURE_COLUMNS].to_numpy(dtype=object)
        for i in range(len(X)):
            reasons, grouped, bias = build_reasons(FEATURE_COLUMNS, vals[i], contribs[i])
            out.append((reasons, grouped))
        return out

    # ------------------------------------------------------------------ bands
    def band_for(self, risk):
        cut = self.bands['cutoffs']
        if risk >= cut['critical']:
            return 'critical'
        if risk >= cut['high']:
            return 'high'
        if risk >= cut['watch']:
            return 'watch'
        return 'lower'

    def band_info(self, band_key):
        return self.bands['bands'][band_key]

    def describe_risk(self, risk):
        key = self.band_for(risk)
        info = self.band_info(key)
        return {
            'risk': float(risk),
            'risk_pct': round(float(risk) * 100, 1),
            'band': key,
            'band_label': info['label'],
            'band_range': info['range'],
            'band_oof_rate_pct': info['oof_rate_pct'],
        }

    # ------------------------------------------------------------------ fresh input
    def score_single(self, listing: dict, photo=None, rescuer_counts=None):
        """Score one fresh/pasted listing. ``photo`` is a PIL image or None.

        Missing sentiment / Vision metadata are treated as missing (sent_has_sentiment=0,
        other fields NaN), exactly like listings without JSON files in training.
        """
        t0 = time.perf_counter()
        row = normalize_listing(listing)
        df = pd.DataFrame([row])
        embeddings = have_photo = None
        if photo is not None:
            embeddings = self.embed_pil([photo])
            have_photo = np.array([True])
        t_emb = time.perf_counter()
        X = self.build_matrix(df, None, None, embeddings, have_photo, rescuer_counts)
        risk = float(self.predict_matrix(X)[0])
        contribs = np.asarray(self.booster.predict(self._dmatrix(X), pred_contribs=True), dtype=float)[0]
        reasons, grouped, _ = build_reasons(FEATURE_COLUMNS, X[FEATURE_COLUMNS].iloc[0].to_numpy(dtype=object), contribs)
        out = self.describe_risk(risk)
        out.update({
            'reasons': reasons,
            'grouped': grouped,
            'latency_ms': {
                'total': round((time.perf_counter() - t0) * 1000, 1),
                'photo_embedding': round((t_emb - t0) * 1000, 1),
                'model': round((time.perf_counter() - t_emb) * 1000, 1),
            },
            'notes': [],
        })
        rc_n = 1
        if rescuer_counts is not None:
            try:
                rc_n = int(rescuer_counts.get(row['RescuerID'], 1))
            except Exception:
                rc_n = 1
        if photo is None:
            out['notes'].append('No photo supplied: photo features are treated as missing, as in training listings without a first photo.')
        if row['RescuerID'] in ('__new__', '', 'new'):
            out['notes'].append(f'Unknown rescuer: treated as a rescuer with {rc_n} listing'
                                f'{"s" if rc_n != 1 else ""} in this snapshot.')
        if row['State'] is None:
            out['notes'].append('State not seen in the training data (or not given): treated as missing.')
        if not row['Description'].strip():
            out['notes'].append('Empty description: description wording features are zero and sentiment is missing.')
        return out
