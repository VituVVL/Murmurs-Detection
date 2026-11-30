"""Informação do paciente que a rede não vê: dados demográficos e medidas da qualidade de cada gravação.

Porquê: a rede recebe janelas de 5 s normalizadas (média 0, desvio 1), por isso não sabe o volume original da gravação
nem a idade do paciente. A exploração (notebook 01) mostrou que o Unknown está ligado à má qualidade da gravação
(mais ruído agudo, mais tempo sem segmentação) e é mais frequente em bebés. Estas features servem ao modelo de
segundo nível (src/stacking.py), que junta as probabilidades da rede com elas para decidir por paciente.

- Demografia (training_data.csv, ou o <paciente>.txt nos dados do bónus): idade (categoria), sexo, altura, peso,
  gravidez.
- Qualidade, por gravação, a partir do sinal original: volume (RMS), fração de amostras saturadas, duração e, já com
  o sinal normalizado, a taxa de passagens por zero, o centroide, a largura de banda, a planura espectral e a
  fração da energia por bandas de frequência.

Uso: as funções são chamadas por src/stacking.py; a qualidade fica em cache em data/cache/quality_<conjunto>.csv.
"""
import numpy as np
import pandas as pd
import librosa

from src.data import BONUS_DIR, SAMPLE_RATE, load_audio, load_patients, load_recordings, load_unlabeled_recordings
from src.features import CACHE_DIR, normalize_audio

AGE_GROUPS = ["Neonate", "Infant", "Child", "Adolescent", "Young Adult"]
BANDS = [(0, 150), (150, 400), (400, 800), (800, 2000)]   # Hz


def demographics(subset="labeled"):
    """Uma linha por paciente: patient_id, age_<grupo> (one-hot, tudo 0 se faltar), female, pregnant, height, weight.

    Altura e peso ficam com NaN quando faltam (a imputação é feita no modelo, com a mediana do treino).
    """
    if subset == "bonus":
        rows = []
        for txt in sorted(BONUS_DIR.glob("*.txt")):
            lines = txt.read_text().splitlines()
            row = {"patient_id": int(lines[0].split()[0])}
            for line in lines:
                if line.startswith("#") and ":" in line:
                    key, value = line[1:].split(":", 1)
                    row[key.strip()] = value.strip()
            rows.append(row)
        df = pd.DataFrame(rows)
    else:
        df = load_patients()
    out = pd.DataFrame({"patient_id": df["patient_id"].astype(int)})
    age = df["Age"].astype(str)
    for g in AGE_GROUPS:
        out[f"age_{g.lower().replace(' ', '_')}"] = (age == g).astype(float)
    out["female"] = (df["Sex"].astype(str) == "Female").astype(float)
    out["pregnant"] = df["Pregnancy status"].astype(str).str.lower().eq("true").astype(float)
    out["height"] = pd.to_numeric(df["Height"], errors="coerce")
    out["weight"] = pd.to_numeric(df["Weight"], errors="coerce")
    return out


def recording_quality(signal, sr=SAMPLE_RATE):
    peak = np.abs(signal).max() + 1e-12
    x = normalize_audio(signal)
    S = np.abs(librosa.stft(x, n_fft=512, hop_length=128)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    total = S.sum() + 1e-12
    q = {
        "log_rms": np.log10(signal.std() + 1e-8),               # volume original (a normalização apaga-o)
        "clip_frac": np.mean(np.abs(signal) >= 0.99 * peak),     # fração de amostras no pico (saturação)
        "duration": len(signal) / sr,
        "zcr": librosa.feature.zero_crossing_rate(x).mean(),
        "centroid": librosa.feature.spectral_centroid(S=S, sr=sr).mean(),
        "bandwidth": librosa.feature.spectral_bandwidth(S=S, sr=sr).mean(),
        "flatness": librosa.feature.spectral_flatness(S=S).mean(),
        "crest": np.log10(peak / (signal.std() + 1e-8)),          # pico / RMS: batidas e ruídos impulsivos
    }
    for lo, hi in BANDS:
        q[f"energy_{lo}_{hi}"] = S[(freqs >= lo) & (freqs < hi)].sum() / total
    return q


def quality(subset="labeled"):
    """Uma linha por gravação: patient_id, recording (nome do .wav sem extensão), location e as medidas de qualidade."""
    path = CACHE_DIR / f"quality_{subset}.csv"
    if path.exists():
        return pd.read_csv(path)
    recs = load_unlabeled_recordings() if subset == "bonus" else load_recordings()
    rows = []
    for r in recs.itertuples():
        rows.append({"patient_id": r.patient_id, "recording": r.wav.stem, "location": r.location,
                     **recording_quality(load_audio(r.wav))})
    df = pd.DataFrame(rows)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    for s in ("labeled", "bonus"):
        q = quality(s)
        d = demographics(s)
        print(s, q.shape, d.shape)
        print(q.describe().T.round(3).to_string())
