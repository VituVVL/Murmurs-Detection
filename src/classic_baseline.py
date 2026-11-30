"""Referência clássica (sem redes): features resumidas por paciente + regressão logística / gradient boosting.

Porquê: para saber se a WA da RNN é boa, além de "prever sempre Present" (0.499) convém comparar com um modelo de
machine learning clássico treinado nos mesmos 5 folds. Se a rede não ganhasse a este modelo, a complexidade não se
justificava.

Features de cada gravação: média e desvio, no tempo, dos 13 MFCC (os mesmos da RNN) e as medidas de qualidade de
src/patient_features.py. Por paciente: média e máximo nas suas gravações, mais os dados demográficos. Pesos 5/3/1 nas
amostras, hiperparâmetros fixos.

Uso: uv run python -m src.classic_baseline
"""
import numpy as np
import pandas as pd

from src.data import ROOT, load_split
from src.features import load_features
from src.metrics import CLASSES
from src.patient_features import demographics, quality
from src.run_cv import N_FOLDS, make_folds
from src.stacking import QUALITY, cross_val_predict, paired_bootstrap, summarize


def mfcc_stats():
    """Média e desvio dos 13 MFCC em cada gravação (sobre todas as janelas e instantes)."""
    parts = []
    for subset in ("train", "val", "test"):
        X, meta = load_features(subset, "mfcc")          # (janelas, 313, 13), sem normalizar
        m = meta[["patient_id", "recording", "murmur"]].copy()
        mean, std = X.mean(axis=1), X.std(axis=1)          # por janela
        for i in range(X.shape[2]):
            m[f"mfcc{i}_mean"], m[f"mfcc{i}_std"] = mean[:, i], std[:, i]
        parts.append(m.groupby(["patient_id", "recording", "murmur"], as_index=False).mean())
    return pd.concat(parts, ignore_index=True)


def main():
    rec = mfcc_stats().merge(quality("labeled").drop(columns=["location"]), on=["patient_id", "recording"])
    feats = [c for c in rec.columns if c.startswith("mfcc")] + QUALITY
    g = rec.groupby(["patient_id", "murmur"])[feats].agg(["mean", "max"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    table = g.reset_index().merge(demographics("labeled"), on="patient_id")
    table["n_recordings"] = table["patient_id"].map(rec.groupby("patient_id").size())
    folds = make_folds(table)
    table = table.merge(folds, on="patient_id")
    features = [c for c in table.columns if c not in ("patient_id", "murmur", "fold")]
    split = load_split().set_index("patient_id")["subset"]
    dev = table["patient_id"].map(split).isin(["train", "val"]).to_numpy()

    # A RNN (regra mean, 3 seeds) para comparar nos mesmos pacientes
    from src.stacking import mean_rule, oof_window_probs, recording_probs
    rnn = table["patient_id"].map(mean_rule(recording_probs(oof_window_probs("rnn_wmetric", [42, 1, 2]))))
    rows = [summarize("RNN, regra mean (referência)", table, rnn, dev),
            summarize("sempre Present", table, pd.Series("Present", index=table.index), dev)]
    for kind in ("logreg", "hgb"):
        pred = cross_val_predict(table, features, kind)[0]
        r = summarize(f"clássico {kind}: MFCC + qualidade + demografia ({len(features)} features)", table, pred, dev)
        lo, hi = paired_bootstrap(table["murmur"], rnn, pred, dev)
        r["dif. vs RNN (dev), IC 95%"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))
    out.round(4).to_csv(ROOT / "results" / "classico_vs_rnn.csv", index=False)
    print("\nGravado results/classico_vs_rnn.csv")


if __name__ == "__main__":
    main()
