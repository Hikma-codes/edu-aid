"""Pilot: trivial (copy-source) and TF-IDF retrieval baselines on GhanaNLP public corpora.
Fixed seed 42; 80/10/10 split on unique English sentences."""
import pandas as pd
import numpy as np
import sacrebleu
import json
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
rng = np.random.default_rng(42)
out = {}
for lang in ['twi', 'ewe', 'ga']:
    d = pd.read_csv(f'data/{lang}_clean.csv').sample(frac=1,
                                                     random_state=42).reset_index(drop=True)
    n = len(d)
    ntr = int(.8*n)
    nva = int(.1*n)
    tr, va, te = d[:ntr], d[ntr:ntr+nva], d[ntr+nva:]
    te.to_csv(f'results/{lang}_test.csv', index=False)
    tr.to_csv(f'results/{lang}_train.csv', index=False)
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(tr.en)
    nn = NearestNeighbors(n_neighbors=1, metric='cosine').fit(
        vec.transform(tr.en))
    dist, idx = nn.kneighbors(vec.transform(te.en))
    hyp_ret = tr.tgt.values[idx[:, 0]].tolist()
    refs = [te.tgt.tolist()]
    hyp_copy = te.en.tolist()

    def score(h):
        c = sacrebleu.corpus_chrf(h, refs).score
        b = sacrebleu.corpus_bleu(h, refs).score
        # bootstrap 95% CI for chrF
        bs = []
        H = np.array(h, dtype=object)
        R = np.array(refs[0], dtype=object)
        for _ in range(300):
            s = rng.integers(0, len(H), len(H))
            bs.append(sacrebleu.corpus_chrf(
                H[s].tolist(), [R[s].tolist()]).score)
        return dict(chrF=round(c, 1), chrF_lo=round(np.percentile(bs, 2.5), 1), chrF_hi=round(np.percentile(bs, 97.5), 1), BLEU=round(b, 1))
    out[lang] = dict(n_total=n, n_train=len(tr), n_val=len(va), n_test=len(te),
                     copy=score(hyp_copy), tfidf=score(hyp_ret), median_nn_cos_sim=round(float(1-np.median(dist)), 2))
    print(lang, out[lang], flush=True)
json.dump(out, open('results/pilot_results.json', 'w'), indent=1)
