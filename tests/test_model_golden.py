"""Golden regression tests: the serving pipeline must reproduce the exported scores."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.features import FEATURE_COLUMNS, SENT_COLUMNS, META_COLUMNS  # noqa: E402
from app.model_service import ModelService  # noqa: E402

BUNDLE = ROOT / 'model_bundle'


@pytest.fixture(scope='module')
def svc():
    return ModelService(BUNDLE)


@pytest.fixture(scope='module')
def golden():
    inputs = json.loads((BUNDLE / 'golden_inputs.json').read_text(encoding='utf-8'))
    embs = np.load(BUNDLE / 'golden_embeddings.npz')
    expected = pd.read_csv(BUNDLE / 'golden_scores.csv').set_index('golden_id')
    return inputs, embs, expected


def _nan(v):
    return np.nan if v is None else v


def test_feature_order_matches_booster(svc):
    assert len(FEATURE_COLUMNS) == 195
    assert svc.booster.feature_names == FEATURE_COLUMNS
    assert svc.meta['features'] == FEATURE_COLUMNS
    assert svc.booster.num_boosted_rounds() == 622
    assert svc.booster.feature_types[FEATURE_COLUMNS.index('state')] == 'c'


def test_golden_real_rows(svc, golden):
    inputs, embs, expected = golden
    first_embs, multi_embs = embs['X'], embs['multi_X']
    assert len(inputs['real']) >= 30
    for rec in inputs['real']:
        listing = dict(rec['listing'])
        sent_df = pd.DataFrame([{c: _nan(rec['sent'][c]) for c in SENT_COLUMNS}])
        meta_df = pd.DataFrame([{c: _nan(rec['meta'][c]) for c in META_COLUMNS}])
        emb = have = None
        if rec['has_embedding']:
            emb = first_embs[rec['embedding_row']][None, :]
            have = np.array([True])
        multi = multi_have = None
        if rec['has_multi_embedding']:
            multi = multi_embs[rec['multi_embedding_row']][None, :]
            multi_have = np.array([True])
        rc = pd.Series({listing['RescuerID']: rec['rescuer_listings']})
        prof_df = pd.DataFrame([rec['profile']])
        X = svc.build_matrix(pd.DataFrame([listing]), sent_df, meta_df, emb, have, rescuer_counts=rc,
                             multi_embeddings=multi, multi_have=multi_have, profile_df=prof_df)
        risk = float(svc.predict_matrix(X)[0])
        ref = expected.loc[rec['golden_id']]
        assert abs(risk - float(ref['expected_risk'])) < 1e-6, rec['golden_id']
        assert svc.band_for(risk) == ref['expected_band']


def test_golden_fresh_rows(svc, golden):
    inputs, _, expected = golden
    assert len(inputs['fresh']) >= 4
    for rec in inputs['fresh']:
        out = svc.score_single(rec['listing'])
        ref = expected.loc[rec['golden_id']]
        assert abs(out['risk'] - float(ref['expected_risk'])) < 1e-6, rec['golden_id']
        assert out['band'] == ref['expected_band']
        assert 1 <= len(out['reasons']) <= 6
        for reason in out['reasons']:
            assert reason['direction'] in ('up', 'down')
            assert reason['group'] in ('listing', 'rescuer', 'description', 'photo')
            assert reason['text']


def test_shap_contributions_sum_to_logit(svc, golden):
    inputs, _, _ = golden
    rec = inputs['fresh'][0]
    out = svc.score_single(rec['listing'])
    from app.model_service import normalize_listing
    X = svc.build_matrix(pd.DataFrame([normalize_listing(rec['listing'])]))
    contrib = np.asarray(svc.booster.predict(svc._dmatrix(X), pred_contribs=True), dtype=float)[0]
    risk = float(svc.predict_matrix(X)[0])
    logit = np.log(risk / (1 - risk))
    assert abs(contrib.sum() - logit) < 1e-4
    assert abs(risk - out['risk']) < 1e-12


def test_missing_photo_and_unknown_state_notes(svc):
    out = svc.score_single({
        'Type': 2, 'Age': 6, 'Breed1': 0, 'Breed2': 0, 'Gender': 2, 'Color1': 1, 'Color2': 0,
        'Color3': 0, 'MaturitySize': 1, 'FurLength': 1, 'Vaccinated': 2, 'Dewormed': 3,
        'Sterilized': 3, 'Health': 1, 'Quantity': 1, 'Fee': 0, 'State': 41380,
        'RescuerID': '__new__', 'VideoAmt': 0, 'Description': '', 'Name': '', 'PhotoAmt': 0,
    })
    assert 0.0 <= out['risk'] <= 1.0
    assert out['band'] in ('lower', 'watch', 'high', 'critical')
    joined = ' '.join(out['notes']).lower()
    assert 'no photo supplied' in joined
    assert 'state not seen' in joined
    assert 'unknown rescuer' in joined
    assert 'empty description' in joined


def test_bands_are_monotonic(svc):
    b = svc.bands['bands']
    assert b['critical']['min_score'] > b['high']['min_score'] > b['watch']['min_score'] > 0
    assert b['critical']['oof_rate_pct'] > b['high']['oof_rate_pct'] > b['watch']['oof_rate_pct'] > b['lower']['oof_rate_pct']
    assert svc.band_for(0.0) == 'lower'
    assert svc.band_for(1.0) == 'critical'
