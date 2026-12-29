"""Izdvajanje karakteristika iz zvuka: isti kod i iste postavke kao na Colabu."""
import librosa
import numpy as np
import soundfile as sf

SR, N_MFCC, FRAME, HOP = 16000, 20, 1024, 256
F0_KEYS = ["f0_mean", "f0_std", "f0_median", "f0_min", "f0_max", "f0_range",
           "f0_p10", "f0_p90", "f0_delta_mean", "f0_delta_std", "f0_std_st", "f0_range_st"]


def extract_all(y):
    """Svih 127 karakteristika, kao u features_all.csv."""
    f = {}

    # MFCC + delte
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    for i in range(N_MFCC):
        f[f"mfcc{i}_mean"], f[f"mfcc{i}_std"] = mfcc[i].mean(), mfcc[i].std()
        f[f"mfcc{i}_delta_mean"], f[f"mfcc{i}_delta_std"] = delta[i].mean(), delta[i].std()

    # visina glasa (pitch)
    f0, _, _ = librosa.pyin(y, fmin=65, fmax=500, sr=SR, frame_length=FRAME, hop_length=HOP)
    v = f0[~np.isnan(f0)]
    f["voiced_ratio"] = len(v) / len(f0)
    p = dict.fromkeys(F0_KEYS, np.nan)
    if len(v) > 1:
        st, d = 12 * np.log2(v / np.median(v)), np.abs(np.diff(v))
        p.update({"f0_mean": v.mean(), "f0_std": v.std(), "f0_median": np.median(v),
                  "f0_min": v.min(), "f0_max": v.max(), "f0_range": v.max() - v.min(),
                  "f0_p10": np.percentile(v, 10), "f0_p90": np.percentile(v, 90),
                  "f0_delta_mean": d.mean(), "f0_delta_std": d.std(), "f0_std_st": st.std(),
                  "f0_range_st": np.percentile(st, 90) - np.percentile(st, 10)})
    f.update(p)

    # energija
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    db, drms = 20 * np.log10(rms + 1e-8), np.diff(rms)
    f.update({"rms_mean": rms.mean(), "rms_std": rms.std(), "rms_max": rms.max(),
              "rms_min": rms.min(), "rms_range": rms.max() - rms.min(),
              "rms_db_mean": db.mean(), "rms_db_std": db.std(),
              "rms_delta_mean": np.abs(drms).mean(), "rms_delta_std": drms.std(),
              "silence_ratio": (rms < 0.1 * rms.max()).mean()})

    # spektralne karakteristike
    def add(name, x):
        f[f"{name}_mean"], f[f"{name}_std"] = x.mean(), x.std()

    kw = dict(n_fft=FRAME, hop_length=HOP)
    add("zcr", librosa.feature.zero_crossing_rate(y, frame_length=FRAME, hop_length=HOP)[0])
    add("centroid", librosa.feature.spectral_centroid(y=y, sr=SR, **kw)[0])
    add("bandwidth", librosa.feature.spectral_bandwidth(y=y, sr=SR, **kw)[0])
    add("rolloff", librosa.feature.spectral_rolloff(y=y, sr=SR, **kw)[0])
    add("flatness", librosa.feature.spectral_flatness(y=y, **kw)[0])
    for i, row in enumerate(librosa.feature.spectral_contrast(y=y, sr=SR, **kw)):
        add(f"contrast{i}", row)
    return f


def extract_features(path):
    y, _ = librosa.load(path, sr=SR)
    if sf.info(path).samplerate != SR:
        # Mikrofon i mp3 nisu na 16 kHz kao CREMA-D. Pretvaranje na 16 kHz izbrise sve
        # tik ispod 8 kHz, pa contrast6 ode daleko od treninga i model svaki put vrati isto.
        # Jedva cujan sum to popuni. Fajlovi na 16 kHz ostaju netaknuti.
        y = y + np.random.default_rng(0).normal(0, 0.0005, len(y)).astype(y.dtype)
    return extract_all(y)
