"""Download and clean the public GhanaNLP English-Twi, English-Ewe and English-Ga corpora.
Run once before pilot_baselines.py. Writes data/{twi,ewe,ga}_clean.csv with columns en, tgt."""
import os, urllib.parse
import pandas as pd

BASE = "https://huggingface.co/datasets/Ghana-NLP"
# (repo, file, column holding English, column holding the Ghanaian language)
FILES = {
    "twi": [("TWI_ENGLISH_PARALLEL_TEXT", "Public - Twi[Twi-En]_70.csv", "label", "text"),
            ("ENGLISH_TWI_PARALLEL_TEXT", "Public - Twi[En-Twi]_70.csv", "text", "label")],
    "ewe": [("EWE_ENGLISH_PARALLEL_TEXT", "Public - Ewe_70.csv", "text", "label")],
    "ga":  [("GA_ENGLISH_PARALLEL_TEXT", "Public- GA_70.csv", "text", "label")],
}
os.makedirs("data", exist_ok=True)
for lang, parts in FILES.items():
    frames = []
    for repo, fname, en_col, tgt_col in parts:
        url = f"{BASE}/{repo}/resolve/main/{urllib.parse.quote(fname)}"
        d = pd.read_csv(url)[[en_col, tgt_col]].rename(columns={en_col: "en", tgt_col: "tgt"})
        frames.append(d)
    d = pd.concat(frames).dropna()
    d["en"] = d.en.astype(str).str.strip(); d["tgt"] = d.tgt.astype(str).str.strip()
    d = d[(d.en != "") & (d.tgt != "")].drop_duplicates().drop_duplicates("en")
    d.to_csv(f"data/{lang}_clean.csv", index=False)
    print(lang, len(d), "pairs")  # expected (17 Dec 2026): twi 10096, ewe 3460, ga 8126