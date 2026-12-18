"""Score the test split, build the ~600-pet demo catalog, and generate WebP photos.

Run from the repo root after scripts/build_serving_bundle.py:
    python scripts/score_catalog.py

Outputs:
    data/adoption/test_image_features.npz        cached ONNX embeddings for the test split
    model_bundle/test_scores_all.csv             scores for all 3,972 test listings
    model_bundle/catalog.json                    ~600-pet demo catalog + demo rescuer profiles
    app/static/assets/pets/{PetID}-256.webp      256x256 card thumbnails
    app/static/assets/pets/{PetID}-720.webp      up to 720px detail photos
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.features import (  # noqa: E402
    SENT_COLUMNS, META_COLUMNS, LISTING_COLUMNS, json_feature_frames, preprocess_pil_for_embed,
    embed_batch_onnx,
)
from app.model_service import ModelService  # noqa: E402
from app.reasons import STATE_NAMES  # noqa: E402

DATA = ROOT / 'data' / 'adoption'
BUNDLE = ROOT / 'model_bundle'
ASSETS = ROOT / 'app' / 'static' / 'assets' / 'pets'
TARGET_CATALOG = 600
SEED = 42


def to_py(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def clear_first_photo(pet_id, photo_amt):
    """First existing photo path for the test listing (for the catalog card assets)."""
    for suffix in range(1, int(photo_amt) + 1):
        p = DATA / 'test_images' / f'{pet_id}-{suffix}.jpg'
        if p.exists():
            return p
    return None


def load_aligned(path, pet_ids):
    """Load cached ONNX embeddings (ids, X) aligned to ``pet_ids`` -> (X, have)."""
    z = np.load(path, allow_pickle=True)
    ids, Xz = [str(i) for i in z['ids']], np.asarray(z['X'], dtype=np.float32)
    pos = {pid: i for i, pid in enumerate(ids)}
    X = np.full((len(pet_ids), Xz.shape[1] if Xz.ndim == 2 else 1280), np.nan, np.float32)
    have = np.zeros(len(pet_ids), bool)
    for k, pid in enumerate(pet_ids):
        j = pos.get(str(pid))
        if j is not None:
            X[k] = Xz[j]
            have[k] = True
    return X, have


def build_test_embedding_caches(svc, test):
    """Compute first-photo + mean-of-up-to-4-photo ONNX embeddings for the test split.

    Written once to data/adoption/test_image_features.npz and
    data/adoption/test_multi_photo_embeddings_mean4.npz so reruns are instant.
    """
    from PIL import Image
    t0 = time.time()
    items = []
    for pid, amt in zip(test.PetID, test.PhotoAmt):
        taken = 0
        for suffix in range(1, int(amt) + 1):
            p = DATA / 'test_images' / f'{pid}-{suffix}.jpg'
            if p.exists():
                items.append((str(pid), p))
                taken += 1
                if taken >= 4:
                    break
    print(f'  embedding {len(items):,} test photos (up to 4 per listing, CPU ONNX) ...', flush=True)

    def prep_one(path):
        try:
            with Image.open(path) as im:
                return preprocess_pil_for_embed(im)
        except Exception:
            return None

    arrs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        arrs = list(ex.map(prep_one, [p for _, p in items]))
    sess = svc._session()
    emb = np.zeros((len(items), 1280), np.float32)
    valid = np.array([a is not None for a in arrs])
    idx_valid = np.where(valid)[0]
    for s in range(0, len(idx_valid), 64):
        batch = idx_valid[s:s + 64]
        emb[batch] = embed_batch_onnx(sess, [arrs[k] for k in batch])
    print(f'  embedded {len(idx_valid):,}/{len(items):,} photos in {time.time() - t0:.0f}s')

    # mean of up to 4 photos per listing, preserving test order
    sums, counts, first_row = {}, {}, {}
    for k, (pid, _) in enumerate(items):
        if not valid[k]:
            continue
        if pid not in sums:
            sums[pid] = emb[k].astype(np.float64)
            counts[pid] = 1
            first_row[pid] = emb[k]
        else:
            sums[pid] += emb[k]
            counts[pid] += 1
    ids_m, X_m, ids_f, X_f = [], [], [], []
    for pid in test.PetID.astype(str):
        if pid in sums:
            ids_m.append(pid)
            X_m.append((sums[pid] / counts[pid]).astype(np.float32))
            ids_f.append(pid)
            X_f.append(first_row[pid])
    np.savez_compressed(DATA / 'test_image_features.npz',
                        ids=np.array(ids_f), X=np.stack(X_f).astype(np.float32))
    np.savez_compressed(DATA / 'test_multi_photo_embeddings_mean4.npz',
                        ids=np.array(ids_m), X=np.stack(X_m).astype(np.float32))
    print(f'  cached first-photo {len(ids_f):,} + mean4 {len(ids_m):,} test embeddings')


def make_assets(args):
    """(pet_id, src_path) -> (pet_id, thumb_bytes, hero_bytes) or None."""
    from PIL import Image, ImageOps
    import io
    pet_id, src = args
    try:
        with Image.open(src) as im:
            im = im.convert('RGB')
            thumb = ImageOps.fit(im, (256, 256), Image.LANCZOS, centering=(0.5, 0.5))
            b1 = io.BytesIO()
            thumb.save(b1, 'WEBP', quality=72, method=4)
            hero = im.copy()
            hero.thumbnail((720, 720), Image.LANCZOS)
            b2 = io.BytesIO()
            hero.save(b2, 'WEBP', quality=72, method=4)
        return pet_id, b1.getvalue(), b2.getvalue()
    except Exception as e:
        print(f'  photo failed for {pet_id}: {e}')
        return None


def main():
    t_start = time.time()
    test = pd.read_csv(DATA / 'test.csv')
    n = len(test)
    rescuer_counts = test.RescuerID.value_counts()
    print(f'test listings: {n:,}; rescuers: {test.RescuerID.nunique():,}; no-photo: {(test.PhotoAmt == 0).sum()}')

    svc = ModelService(BUNDLE)
    labels = pd.read_csv(DATA / 'breed_labels.csv')
    breed_name = dict(zip(labels.BreedID.astype(int), labels.BreedName.astype(str)))

    print('== JSON features for the test split')
    t0 = time.time()
    sent_te, meta_te = json_feature_frames(test.PetID, str(DATA / 'test_sentiment'), str(DATA / 'test_metadata'))
    print(f'  parsed in {time.time() - t0:.0f}s — sentiment coverage {(sent_te.sent_has_sentiment == 1).mean():.1%}, '
          f'metadata coverage {meta_te.meta_n_labels.notna().mean():.1%}')

    print('== Photo embeddings for the test split (first photo + mean of up to 4 photos)')
    cache_first = DATA / 'test_image_features.npz'
    cache_multi = DATA / 'test_multi_photo_embeddings_mean4.npz'
    if not (cache_first.exists() and cache_multi.exists()):
        build_test_embedding_caches(svc, test)
    photo_paths = [clear_first_photo(pid, amt) for pid, amt in zip(test.PetID, test.PhotoAmt)]
    img_te, have = load_aligned(cache_first, test.PetID.astype(str))
    mimg_te, mhave = load_aligned(cache_multi, test.PetID.astype(str))
    print(f'  first-photo coverage {have.mean():.1%} ({have.sum():,}/{n:,}); '
          f'mean4 coverage {mhave.mean():.1%} ({mhave.sum():,}/{n:,})')

    print('== Score all test listings')
    X_te = svc.build_matrix(test, sent_te, meta_te, img_te, have, rescuer_counts=rescuer_counts,
                            multi_embeddings=mimg_te, multi_have=mhave, snapshot_df=test)
    assert X_te.shape == (n, 195), X_te.shape
    risk = svc.predict_matrix(X_te)
    ranks = np.empty(n, int)
    order = np.argsort(-risk, kind='stable')
    ranks[order] = np.arange(1, n + 1)
    bands = np.array([svc.band_for(r) for r in risk])
    all_df = pd.DataFrame({'PetID': test.PetID, 'risk': risk.round(6), 'risk_pct': (risk * 100).round(1),
                           'band': bands, 'rank': ranks})
    all_df.to_csv(BUNDLE / 'test_scores_all.csv', index=False)
    print('  test risk distribution:', {k: int((bands == k).sum()) for k in ('critical', 'high', 'watch', 'lower')})
    print(pd.Series(risk).describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict())

    # ------------------------------------------------------------------ demo rescuers
    vc = rescuer_counts
    large_pool = sorted([(int(c), r) for r, c in vc.items() if 20 <= c <= 40])
    large_ids = [r for _, r in large_pool[:4]]
    med_pool = sorted([(int(c), r) for r, c in vc.items() if 8 <= c <= 12])
    med_ids = [r for _, r in med_pool[:2]]
    single_all = sorted(vc[vc == 1].index.tolist())
    no_photo_singles = [r for r in single_all if int(test.loc[test.RescuerID == r, 'PhotoAmt'].iloc[0]) == 0]
    single_ids = [single_all[0], no_photo_singles[0] if no_photo_singles and no_photo_singles[0] != single_all[0]
                  else single_all[1]]
    demo_ids = large_ids + med_ids + single_ids
    print('  demo rescuers:', [(r[:8], int(vc[r])) for r in demo_ids])

    profiles = [
        ('Riverside Paws Rescue', 'Shelter', 'large',
         'A small volunteer-run shelter caring for up to thirty cats and dogs at a time. Demo profile.'),
        ('Hilltop Animal Aid', 'Shelter', 'large',
         'Volunteers foster rescued animals until they find a home. Demo profile.'),
        ('Jalan Rehome Project', 'Foster network', 'large',
         'Neighbours fostering rescued pets and helping them get adopted. Demo profile.'),
        ('Harbour Cats & Dogs Network', 'Foster network', 'large',
         'A network of fosterers looking after rescue cats and dogs. Demo profile.'),
        ('Two-Paws Foster Home', 'Foster home', 'medium',
         'A family fostering a handful of pets at a time. Demo profile.'),
        ('Sri Damai Foster', 'Foster home', 'medium',
         'A small foster home helping pets get noticed. Demo profile.'),
        ('Auntie Mei\u2019s Rescue', 'Individual rescuer', 'single',
         'An individual rescuer rehoming a pet they found. Demo profile.'),
        ('Kampung Kitten Care', 'Individual rescuer', 'single',
         'An individual rescuer caring for rescued pets. Demo profile.'),
    ]
    demo_rescuers = []
    for k, (rid, (dname, org, role, blurb)) in enumerate(zip(demo_ids, profiles)):
        sub = test[test.RescuerID == rid]
        st = int(sub.State.mode().iloc[0])
        state_name = STATE_NAMES.get(st, str(st))
        demo_rescuers.append({
            'id': rid, 'email': f'rescuer{k + 1}@demo.local', 'display_name': dname, 'org_type': org,
            'role': role, 'state_name': state_name,
            'blurb': blurb.replace('Demo profile.', f'{state_name} · demo profile.'),
            'listings_in_test': int(len(sub)),
        })

    # ------------------------------------------------------------------ catalog selection
    # Keep the existing catalog's pet set when refreshing scores, so a model
    # rebuild does not churn ~1,300 generated photo assets. Fresh builds fill
    # the catalog from scratch with the band-weighted selection below.
    existing_ids = []
    catalog_path = BUNDLE / 'catalog.json'
    if catalog_path.exists():
        try:
            prev = json.loads(catalog_path.read_text(encoding='utf-8'))
            available = set(test.PetID.astype(str))
            existing_ids = [str(p['id']) for p in prev.get('pets', []) if str(p.get('id')) in available]
        except Exception:
            existing_ids = []

    if len(existing_ids) >= TARGET_CATALOG:
        id_to_idx = {str(pid): i for i, pid in enumerate(test.PetID)}
        chosen = list(dict.fromkeys(id_to_idx[pid] for pid in existing_ids[:TARGET_CATALOG]))
        chosen = chosen[:TARGET_CATALOG]
        demo_count = no_photo_count = perlis_count = None
        print(f'  catalog: kept existing {len(chosen)}-pet membership to avoid asset churn')
    else:
        chosen = []
        seen = set()

        def add(idx_iter):
            for i in idx_iter:
                i = int(i)
                if i not in seen:
                    seen.add(i)
                    chosen.append(i)

        # all listings of the 8 demo rescuers
        add(np.where(test.RescuerID.isin(demo_ids).values)[0])
        demo_count = len(chosen)
        # all no-photo listings (valuable edge case; no image cost)
        add(np.where((test.PhotoAmt == 0).values)[0])
        no_photo_count = len(chosen) - demo_count
        # all Perlis listings (state unseen in training)
        add(np.where((test.State == 41380).values)[0])
        perlis_count = len(chosen) - demo_count - no_photo_count

        rng = np.random.RandomState(SEED)
        remaining = TARGET_CATALOG - len(chosen)
        # fill proportionally to the test band distribution, random within each band
        shares = {'critical': 0.10, 'high': 0.10, 'watch': 0.30, 'lower': 0.50}
        used = 0
        for band_key in ('critical', 'high', 'watch', 'lower'):
            want = int(round(remaining * shares[band_key]))
            if band_key == 'lower':
                want = remaining - used
            pool = np.where((bands == band_key) & (~np.isin(np.arange(n), list(seen))))[0]
            take = rng.choice(pool, size=min(want, len(pool)), replace=False) if len(pool) else np.array([], int)
            add(take)
            used += len(take)
        if len(chosen) < TARGET_CATALOG:
            pool = np.where(~np.isin(np.arange(n), list(seen)))[0]
            add(rng.choice(pool, size=min(TARGET_CATALOG - len(chosen), len(pool)), replace=False))
        chosen = chosen[:TARGET_CATALOG]
        print(f'  catalog: {len(chosen)} pets (demo rescuers {demo_count}, no-photo {no_photo_count}, perlis {perlis_count}, '
              f'filled {len(chosen) - demo_count - no_photo_count - perlis_count})')

    print('== Reasons for catalog pets')
    X_sel = X_te.iloc[chosen].reset_index(drop=True)
    explained = svc.explain_matrix(X_sel)
    print(f'  explained {len(explained)} pets')

    # ------------------------------------------------------------------ photos
    print('== Photo assets')
    ASSETS.mkdir(parents=True, exist_ok=True)
    for old in ASSETS.glob('*.webp'):
        old.unlink()
    jobs = [(test.PetID.iloc[i], photo_paths[i]) for i in chosen if photo_paths[i]]
    t0 = time.time()
    out_assets = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(make_assets, jobs):
            if res is None:
                continue
            pet_id, b1, b2 = res
            (ASSETS / f'{pet_id}-256.webp').write_bytes(b1)
            (ASSETS / f'{pet_id}-720.webp').write_bytes(b2)
            out_assets[pet_id] = (len(b1), len(b2))
    total_mb = sum((ASSETS / f.name).stat().st_size for f in ASSETS.glob('*.webp')) / 1e6
    print(f'  wrote {len(out_assets):,} photos (thumb + hero) in {time.time() - t0:.0f}s, {total_mb:.1f} MB total')

    # ------------------------------------------------------------------ catalog records
    demo_role = {r['id']: (k + 1, r['role']) for k, r in enumerate(demo_rescuers)}

    pets = []
    for idx, (reasons, grouped) in zip(chosen, explained):
        row = test.iloc[idx]
        pid = row.PetID
        has_asset = pid in out_assets
        b1 = breed_name.get(int(row.Breed1), 'Mixed Breed') if int(row.Breed1) > 0 else 'Mixed Breed'
        b2 = breed_name.get(int(row.Breed2)) if int(row.Breed2) > 0 else None
        if b1 and b2 and b1 == b2:
            b2 = None
        breed_display = f'{b1} \u00d7 {b2}' if b2 else b1
        st = int(row.State)
        listing = {c: to_py(row[c]) for c in LISTING_COLUMNS}
        listing['Description'] = '' if listing.get('Description') is None else str(listing['Description'])
        listing['RescuerID'] = str(row.RescuerID)
        rr = int(rescuer_counts.get(row.RescuerID, 1))
        rec = {
            'id': pid,
            'name': None if pd.isna(row.Name) or not str(row.Name).strip() else str(row.Name).strip(),
            'species': 'dog' if int(row.Type) == 1 else 'cat',
            'type_code': int(row.Type),
            'age_months': int(row.Age),
            'breed': breed_display,
            'breed1_name': b1, 'breed2_name': b2,
            'gender': int(row.Gender),
            'maturity_size': int(row.MaturitySize),
            'fur_length': int(row.FurLength),
            'vaccinated': int(row.Vaccinated), 'dewormed': int(row.Dewormed), 'sterilized': int(row.Sterilized),
            'health': int(row.Health),
            'quantity': int(row.Quantity), 'fee': int(row.Fee),
            'color_amt': int((row[['Color1', 'Color2', 'Color3']] > 0).sum()),
            'state_code': st, 'state_name': STATE_NAMES.get(st, str(st)),
            'state_seen_in_training': st in svc.state_categories,
            'photo_amt': int(row.PhotoAmt), 'video_amt': int(row.VideoAmt),
            'desc_words': int(X_te.at[idx, 'desc_words']),
            'description': listing['Description'],
            'rescuer_id': str(row.RescuerID), 'rescuer_listings': rr,
            'risk': round(float(risk[idx]), 6), 'risk_pct': round(float(risk[idx]) * 100, 1),
            'band': str(bands[idx]), 'rank': int(ranks[idx]), 'rank_total': int(n),
            'reasons': reasons, 'grouped': grouped,
            'has_photo': has_asset,
            'thumb': f'assets/pets/{pid}-256.webp' if has_asset else None,
            'hero': f'assets/pets/{pid}-720.webp' if has_asset else None,
            'listing': listing,
        }
        pets.append(rec)

    # keep catalog ordered by risk (stable demo feed order before API sorting)
    pets.sort(key=lambda r: r['rank'])

    band_counts = {k: sum(1 for p in pets if p['band'] == k) for k in ('critical', 'high', 'watch', 'lower')}
    species_counts = {'dog': sum(1 for p in pets if p['species'] == 'dog'),
                      'cat': sum(1 for p in pets if p['species'] == 'cat')}
    metrics = json.loads((BUNDLE / 'metrics.json').read_text(encoding='utf-8'))
    version = metrics.get('bundle_version', 'long-stay-v1.1')
    catalog = {
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source': f'competition test split (3,972 listings), scored with {version}',
        'bundle_version': version,
        'n_scored_test': n, 'n_pets': len(pets),
        'stats': {
            'by_band': band_counts, 'by_species': species_counts,
            'with_photo': sum(1 for p in pets if p['has_photo']),
            'no_photo': sum(1 for p in pets if not p['has_photo']),
            'state_unseen_in_training': sum(1 for p in pets if not p['state_seen_in_training']),
            'states': len({p['state_code'] for p in pets}),
        },
        'demo_rescuers': demo_rescuers,
        'pets': pets,
    }
    (BUNDLE / 'catalog.json').write_text(json.dumps(catalog, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print(f'  catalog.json: {len(pets)} pets, {(BUNDLE / "catalog.json").stat().st_size / 1e6:.2f} MB')
    print('  bands:', band_counts, 'species:', species_counts,
          'with_photo:', catalog['stats']['with_photo'], 'unseen-state:', catalog['stats']['state_unseen_in_training'])
    demo_pets = [p for p in pets if p['rescuer_id'] in demo_role]
    for k, r in enumerate(demo_rescuers):
        mine = [p for p in demo_pets if p['rescuer_id'] == r['id']]
        print(f'  demo rescuer {k + 1} [{r["role"]:<6}] {r["display_name"]:<28} {len(mine):>3} pets  '
              f'bands={dict(pd.Series([p["band"] for p in mine]).value_counts())}  photo={sum(p["has_photo"] for p in mine)}')
    print(f'\nDone in {time.time() - t_start:.0f}s')


if __name__ == '__main__':
    main()
