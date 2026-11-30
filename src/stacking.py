"""Modelo de segundo nível (stacking) por paciente, sobre as previsões fora do fold de src/run_cv.py.

Porquê: a regra `mean` é fixa (média das probabilidades das gravações). Um modelo simples por paciente pode aprender a
juntar as gravações (usa a média e o máximo das probabilidades, ou seja, algo entre `mean` e `any`) e acrescentar o que
a rede não vê: a idade e os outros dados demográficos, e a qualidade do sinal, que a exploração ligou ao Unknown.

Sem fuga de informação: as features de cada paciente vêm das previsões fora do fold (o modelo que o previu não o viu
no treino). O modelo de segundo nível é avaliado com os mesmos 5 folds: para o fold k, treina com os pacientes dos
outros 4 folds e prevê os do fold k. Os hiperparâmetros são fixos (não se afinam).

Para decidir, olha-se só para os 800 pacientes de desenvolvimento (treino + validação da divisão antiga). Os 142 do
teste antigo nunca entram numa decisão: mostram-se à parte, como verificação.

Uso:
    uv run python -m src.stacking                          # RNN, 3 seeds
    uv run python -m src.stacking --seeds 42 1 2 3 4
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import ROOT, load_split
from src.metrics import CLASSES, WEIGHTS, confusion_matrix, weighted_accuracy
from src.patient_features import demographics, quality
from src.run_cv import CV_DIR, N_FOLDS, select_epoch

QUALITY = ["log_rms", "clip_frac", "duration", "zcr", "centroid", "bandwidth", "flatness", "crest",
           "energy_0_150", "energy_150_400", "energy_400_800", "energy_800_2000"]


def oof_window_probs(exp, seeds, cv_dir=CV_DIR):
    """Probabilidades por janela fora do fold (média das seeds, cada uma na sua época), com o fold de cada janela."""
    parts = []
    for k in range(N_FOLDS):
        fold_dir = cv_dir / exp / f"fold{k}"
        meta = pd.read_csv(fold_dir / "test_meta.csv")
        probs = []
        for s in seeds:
            d = fold_dir / f"seed{s}"
            epoch = select_epoch(pd.read_csv(d / "history.csv"))
            probs.append(np.load(d / "test_probs.npy")[epoch - 1].astype(np.float32))
        meta[CLASSES] = np.mean(probs, axis=0)
        parts.append(meta.assign(fold=k))
    return pd.concat(parts, ignore_index=True)


def recording_probs(window_probs):
    """Média das janelas de cada gravação."""
    keys = ["patient_id", "recording", "location", "murmur", "fold"]
    return window_probs.groupby(keys, as_index=False, dropna=False)[CLASSES].mean()


def patient_table(rec_by_exp, qual, demo):
    """Uma linha por paciente com as features dos blocos 'prob_<exp>', 'quality', 'demo'. Devolve (tabela, blocos)."""
    blocks = {}
    base = None
    for exp, rec in rec_by_exp.items():
        g = rec.groupby(["patient_id", "murmur", "fold"], dropna=False)
        f = pd.concat([
            g[CLASSES].mean().add_prefix(f"{exp}_mean_"),
            g["Present"].max().rename(f"{exp}_max_Present"),
            g["Unknown"].max().rename(f"{exp}_max_Unknown"),
            g["Absent"].min().rename(f"{exp}_min_Absent"),
            g["Present"].std().fillna(0).rename(f"{exp}_std_Present"),
        ], axis=1)
        # log das probabilidades: o modelo linear trabalha melhor com log-odds do que com probabilidades
        logs = [c for c in f.columns if "std" not in c]
        f[logs] = np.log(f[logs].clip(lower=1e-4))
        blocks[f"prob_{exp}"] = list(f.columns)
        base = f if base is None else base.join(f)
    base = base.reset_index()
    base["n_recordings"] = base["patient_id"].map(next(iter(rec_by_exp.values())).groupby("patient_id").size())
    blocks[f"prob_{next(iter(rec_by_exp))}"].append("n_recordings")

    q = qual.groupby("patient_id")[QUALITY].agg(["mean", "max", "min"])
    q.columns = [f"q_{a}_{b}" for a, b in q.columns]
    blocks["quality"] = list(q.columns)
    blocks["demo"] = [c for c in demo.columns if c != "patient_id"]
    table = base.merge(q, left_on="patient_id", right_index=True, how="left").merge(demo, on="patient_id", how="left")
    return table, blocks


def make_model(kind):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.3, max_iter=2000))
    return make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                                        min_samples_leaf=20, l2_regularization=1.0, random_state=0))


def cross_val_predict(table, features, kind):
    """Previsão de cada paciente por um modelo treinado nos outros 4 folds (pesos 5/3/1 nas amostras)."""
    preds = pd.Series(index=table.index, dtype=object)
    probs = np.zeros((len(table), len(CLASSES)))
    for k in range(N_FOLDS):
        tr, te = table["fold"] != k, table["fold"] == k
        model = make_model(kind)
        y = table.loc[tr, "murmur"]
        model.fit(table.loc[tr, features], y, **{f"{model.steps[-1][0]}__sample_weight": y.map(WEIGHTS).to_numpy()})
        p = model.predict_proba(table.loc[te, features])
        p = p[:, [list(model.classes_).index(c) for c in CLASSES]]
        probs[te.to_numpy()] = p
        preds[te] = np.array(CLASSES)[p.argmax(1)]
    return preds, probs


def mean_rule(rec):
    """A regra congelada: média das probabilidades das gravações, classe mais provável."""
    p = rec.groupby(["patient_id"])[CLASSES].mean()
    return p.idxmax(axis=1)


def summarize(name, table, pred, dev):
    y = table["murmur"]
    per_fold = [weighted_accuracy(y[table["fold"] == k], pred[table["fold"] == k]) for k in range(N_FOLDS)]
    recall = {c: (pred[y == c] == c).mean() for c in CLASSES}
    return {"modelo": name,
            "WA dev (800)": weighted_accuracy(y[dev], pred[dev]),
            "WA folds": np.mean(per_fold), "desvio folds": np.std(per_fold, ddof=1),
            "WA 942": weighted_accuracy(y, pred),
            "WA teste antigo (142)": weighted_accuracy(y[~dev], pred[~dev]),
            **{f"recall {c}": recall[c] for c in CLASSES}}


def paired_bootstrap(y, pred_a, pred_b, mask, n=2000, seed=0):
    """IC 95% da diferença de WA (b - a) reamostrando pacientes."""
    rng = np.random.default_rng(seed)
    y, a, b = y[mask].to_numpy(), pred_a[mask].to_numpy(), pred_b[mask].to_numpy()
    w = pd.Series(y).map(WEIGHTS).to_numpy()
    ha, hb = (a == y) * w, (b == y) * w
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append((hb[i].sum() - ha[i].sum()) / w[i].sum())
    return np.percentile(diffs, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    parser.add_argument("--exps", nargs="+", default=["rnn_wmetric", "cnn_wmetric"])
    args = parser.parse_args()

    rec = {e: recording_probs(oof_window_probs(e, args.seeds)) for e in args.exps}
    table, blocks = patient_table(rec, quality("labeled"), demographics("labeled"))
    split = load_split().set_index("patient_id")["subset"]
    dev = table["patient_id"].map(split).isin(["train", "val"]).to_numpy()
    y = table["murmur"]
    rnn, cnn = args.exps[0], args.exps[1] if len(args.exps) > 1 else None

    candidates = {"RNN, regra mean (congelada)": table["patient_id"].map(mean_rule(rec[rnn]))}
    if cnn:
        candidates["CNN, regra mean"] = table["patient_id"].map(mean_rule(rec[cnn]))
        both = rec[rnn].copy()
        both[CLASSES] = (rec[rnn].set_index("recording")[CLASSES] + rec[cnn].set_index("recording")[CLASSES]
                         ).loc[both["recording"]].to_numpy() / 2
        candidates["CNN + RNN (média), regra mean"] = table["patient_id"].map(mean_rule(both))

    means = [f"{rnn}_mean_{c}" for c in CLASSES]
    age = [c for c in blocks["demo"] if c.startswith("age_")]
    q_mean = [c for c in blocks["quality"] if c.startswith("q_") and c.endswith("_mean")]
    sets = {"médias RNN (3 features: recalibração)": means,
            "probs RNN": blocks[f"prob_{rnn}"],
            "probs RNN + idade": blocks[f"prob_{rnn}"] + age,
            "probs RNN + qualidade (médias)": blocks[f"prob_{rnn}"] + q_mean,
            "probs RNN + demografia": blocks[f"prob_{rnn}"] + blocks["demo"],
            "probs RNN + qualidade": blocks[f"prob_{rnn}"] + blocks["quality"],
            "probs RNN + demografia + qualidade": blocks[f"prob_{rnn}"] + blocks["demo"] + blocks["quality"]}
    if cnn:
        sets["probs RNN + CNN"] = blocks[f"prob_{rnn}"] + blocks[f"prob_{cnn}"]
        sets["probs RNN + CNN + demografia + qualidade"] = (blocks[f"prob_{rnn}"] + blocks[f"prob_{cnn}"]
                                                            + blocks["demo"] + blocks["quality"])
    for kind in ("logreg", "hgb"):
        for name, feats in sets.items():
            candidates[f"{kind}: {name}"] = cross_val_predict(table, feats, kind)[0]

    ref = candidates["RNN, regra mean (congelada)"]
    rows = []
    for name, pred in candidates.items():
        r = summarize(name, table, pred, dev)
        lo, hi = paired_bootstrap(y, ref, pred, dev)
        r["dif. vs ref (dev), IC 95%"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"Seeds: {args.seeds}. Decisões só com 'WA dev (800)'; o teste antigo (142) é só verificação.\n")
    print(out.round(3).to_string(index=False))
    tag = "_".join(map(str, args.seeds))
    out.round(4).to_csv(ROOT / "results" / f"stacking_s{len(args.seeds)}.csv", index=False)
    print(f"\nGravado results/stacking_s{len(args.seeds)}.csv")


if __name__ == "__main__":
    main()
