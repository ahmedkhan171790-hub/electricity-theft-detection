"""Live training pipeline for the electricity-theft CCP.

This is the same method as electricity_theft_ccp.ipynb, written as functions so that every step can
report its progress while it runs. Nothing here is pre-computed: run_pipeline() reads the CSV, trains
every model and returns the results that the dashboard shows.

    python live/pipeline.py            full run in the terminal, no browser
    python live/pipeline.py --fast     shorter run (no CNN, fewer resamples)
"""
import io, json, os, re, sys, time, warnings, zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
warnings.filterwarnings("ignore", category=FutureWarning)
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR, OUT_DIR = ROOT / "data", ROOT / "live" / "output"
SEED, C_FP, C_FN = 42, 1, 5
THRESHOLDS = np.linspace(0.01, 0.99, 197)


class Cancelled(Exception):
    pass


class DataError(ValueError):
    """A problem with the CSV that the user can fix; the message is shown as it is."""


# ----------------------------------------------------------------------------- data
def download_sgcc(emit=lambda **k: None):
    """Download the public SGCC dataset (3 zip parts, about 50 MB) and extract data.csv."""
    import urllib.request
    DATA_DIR.mkdir(exist_ok=True)
    base = "https://raw.githubusercontent.com/henryRDlab/ElectricityTheftDetection/master/"
    blob = b""
    for k, part in enumerate(["data.z01", "data.z02", "data.zip"]):      # order matters
        emit(type="log", text=f"Dataset not found, downloading part {k + 1} of 3 ...")
        blob += urllib.request.urlopen(base + part, timeout=120).read()
    z = zipfile.ZipFile(io.BytesIO(blob))
    info = z.infolist()[0]
    info.header_offset = blob.find(b"PK\x03\x04")                        # skip the split-archive marker
    tmp = DATA_DIR / "data.csv.part"
    with z.open(info) as src, open(tmp, "wb") as out:
        while chunk := src.read(1 << 20):
            out.write(chunk)
    tmp.replace(DATA_DIR / "data.csv")                                   # only a complete file gets the real name


def parse_columns(columns):
    """Find the customer ID, the label (if any) and the date columns of a wide meter table."""
    label = next((c for c in columns if str(c).strip().lower() in ("flag", "label", "theft", "is_theft")), None)
    dates = {}
    for c in columns:
        s = str(c).strip()
        if c != label and re.fullmatch(r"\d{4}[/-]\d{1,2}([/-]\d{1,2})?", s):
            parts = [int(v) for v in re.split(r"[/-]", s)] + [1]
            try:
                dates[c] = pd.Timestamp(parts[0], parts[1], parts[2])
            except ValueError:
                raise DataError(f"Column '{s}' looks like a date but is not a real one.")
    others = [c for c in columns if c != label and c not in dates]
    if not dates:
        raise DataError("No date columns found. Name each reading column by its date, for example 2024-01-31.")
    if not others:
        raise DataError("No customer ID column found.")
    named = [c for c in others if re.search(r"cons|meter|cust|account|ref|id", str(c), re.I)]
    return (named or others)[0], label, dates


def table_to_arrays(raw):
    """Wide table -> (ids, labels or None, readings in time order, dates)."""
    id_col, label, dates = parse_columns(list(raw.columns))
    cols = sorted(dates, key=dates.get)                 # the SGCC columns are sorted as text, not by time
    d = pd.DatetimeIndex([dates[c] for c in cols])
    if d.has_duplicates:
        raise DataError("Two columns have the same date.")
    X = raw[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    ids = raw[id_col].astype(str).to_numpy()
    y = None
    if label is not None:
        y = pd.to_numeric(raw[label], errors="coerce").to_numpy()
        if not np.isin(y, (0, 1)).all():
            raise DataError(f"Column '{label}' must contain only 1 (theft confirmed) or 0 (meter OK).")
        y = y.astype(int)
    return ids, y, X, d


# ----------------------------------------------------------------------------- features
def longest_run(mask_row):
    m = np.concatenate([[0], mask_row.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(m))
    return int((edges[1::2] - edges[::2]).max()) if len(edges) else 0


def monthly_means(X, dates):
    return pd.DataFrame(X, columns=dates).T.resample("MS").mean().T


def make_features(X, dates):
    """Row-local features: each customer's features use only that customer's own readings (no leakage)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cap = np.nanmean(X, axis=1, keepdims=True) + 3 * np.nanstd(X, axis=1, keepdims=True)
        X = np.where(X > cap, cap, X)
        X = np.where(X < 0, np.nan, X)
        mon = monthly_means(X, dates)
        mon.columns = [f"m_{d.year}_{d.month:02d}" for d in mon.columns]
        mv = mon.to_numpy()
        f = pd.DataFrame(index=range(len(X)))
        f["mean"], f["std"] = np.nanmean(X, axis=1), np.nanstd(X, axis=1)
        f["cv"] = f["std"] / (f["mean"] + 1e-3)
        f["max"] = np.nanmax(np.where(np.isnan(X), -np.inf, X), axis=1)
        f["median"] = np.nanmedian(X, axis=1)
        f["missing_ratio"] = np.isnan(X).mean(axis=1)
        f["zero_ratio"] = (X == 0).sum(axis=1) / np.maximum(np.isfinite(X).sum(axis=1), 1)
        f["max_zero_run"] = [longest_run(r == 0) for r in X]
        f["max_missing_run"] = [longest_run(np.isnan(r)) for r in X]
        t = np.arange(mv.shape[1])

        def slope(row):
            ok = np.isfinite(row)
            return np.polyfit(t[ok], row[ok], 1)[0] / (np.nanmean(row) + 1e-3) if ok.sum() >= 3 else np.nan
        f["trend"] = [slope(r) for r in mv]
        f["drop_ratio"] = np.nanmean(mv[:, -12:], axis=1) / (np.nanmean(mv[:, :12], axis=1) + 1e-3)
        f["min_month_ratio"] = np.nanmin(mv, axis=1) / (np.nanmean(mv, axis=1) + 1e-3)
        pct = np.abs(np.diff(mv, axis=1)) / (mv[:, :-1] + 1e-3)
        f["volatility"] = np.nanmean(np.clip(pct, 0, 10), axis=1)
        for c in ["mean", "std", "max", "median"]:
            f[c] = np.log1p(f[c].clip(lower=0))
        out = pd.concat([np.log1p(mon.clip(lower=0)).reset_index(drop=True), f], axis=1)
    return out.replace([np.inf, -np.inf], np.nan)


def make_sequence_input(X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cap = np.nanmean(X, axis=1, keepdims=True) + 3 * np.nanstd(X, axis=1, keepdims=True)
    X = np.where(X > cap, cap, X)
    X = np.where(X < 0, np.nan, X)
    return np.stack([np.log1p(np.nan_to_num(X, nan=0.0)).astype("float32"), np.isnan(X).astype("float32")], axis=-1)


PHRASES = {"std": "very irregular day-to-day usage", "cv": "usage swings a lot for its level",
           "max": "unusual peak readings", "mean": "overall consumption level", "median": "typical daily consumption level",
           "missing_ratio": "meter often did not report", "max_missing_run": "long gap with no meter readings",
           "zero_ratio": "many zero-consumption days", "max_zero_run": "long run of zero readings",
           "trend": "consumption trend over time", "drop_ratio": "large change between first and last year",
           "min_month_ratio": "a month far below the customer's normal", "volatility": "large month-to-month jumps"}


def phrase(f):
    if f.startswith("m_"):
        return "unusual consumption in " + pd.Timestamp(int(f[2:6]), int(f[7:9]), 1).strftime("%b %Y")
    return PHRASES.get(f, f)


def reason_codes(predict, X, names, top=3):
    """Set one feature at a time to the average customer and measure how much the risk falls."""
    n, d = X.shape
    base = predict(X)
    rep = np.repeat(X, d, axis=0)
    rep[np.arange(n * d), np.tile(np.arange(d), n)] = 0.0
    delta = base[:, None] - predict(rep).reshape(n, d)
    out = []
    for k in range(n):
        out.append([(names[j], phrase(names[j]), float(delta[k, j])) for j in np.argsort(-delta[k])[:top] if delta[k, j] > 0])
    return base, out


def weight_code(model):
    """The weights of a dense network as text for the 3D view: 0-9 positive, a-j negative, 9 / j = strongest in its layer."""
    out = []
    for w in model.get_weights()[::2]:                    # every second array is the biases
        level = np.minimum(np.abs(w) / np.percentile(np.abs(w), 99.5) * 9, 9).round().astype(np.uint8)
        out.append((level + np.where(w < 0, 97, 48)).astype(np.uint8).tobytes().decode("ascii"))
    return "".join(out)


# ----------------------------------------------------------------------------- evaluation
def cost_at(y, p, t, c_fn=C_FN):
    pred = p >= t
    return int(c_fn * np.sum(~pred & (y == 1)) + C_FP * np.sum(pred & (y == 0)))


def best_threshold(y, p):
    return float(THRESHOLDS[np.argmin([cost_at(y, p, t) for t in THRESHOLDS])])


def gains(y, p):
    return np.concatenate([[0], np.cumsum(y[np.argsort(-p)]) / y.sum()])


def fast_auc(y, p):
    """ROC-AUC from ranks (same value as sklearn, much faster inside the bootstrap)."""
    from scipy.stats import rankdata
    r, n1 = rankdata(p), y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


# ----------------------------------------------------------------------------- the run
def run_pipeline(emit, data_file="data.csv", fast=False):
    """Runs CCP Tasks 1-6 on data/<data_file>. emit(type=..., ...) is called at every step."""
    t_start = time.time()
    log = lambda text: emit(type="log", text=text)
    step = lambda n, frac, text="": emit(type="step", n=n, frac=frac, text=text)

    step(0, 0.02, "Loading Python libraries")
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_class_weight
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    # ---------------- Task 1: problem analysis and data understanding
    path = DATA_DIR / data_file
    if not path.exists():
        if data_file != "data.csv":
            raise DataError(f"data/{data_file} does not exist.")
        download_sgcc(emit)
    step(0, 0.2, f"Reading data/{data_file} ({path.stat().st_size / 1e6:.0f} MB)")
    ids, y, X_days, dates = table_to_arrays(pd.read_csv(path))
    if y is None:
        raise DataError("Training needs a FLAG column (1 = theft confirmed, 0 = meter OK). "
                        "This file has none, so use it in 'Score new meters' instead.")
    if y.sum() < 100 or (y == 0).sum() < 100:
        raise DataError(f"Training needs at least 100 confirmed thieves and 100 honest customers; "
                        f"this file has {int(y.sum())} and {int((y == 0).sum())}.")
    miss_ratio = np.isnan(X_days).mean(axis=1)
    readings = np.isfinite(X_days).sum()
    n_months = len(pd.period_range(dates[0], dates[-1], freq="M"))
    facts = [["Customers", f"{len(y):,}"], ["Days of readings", f"{len(dates):,}"],
             ["Confirmed thieves", f"{int(y.sum()):,} ({y.mean():.2%})"], ["Missing readings", f"{np.isnan(X_days).mean():.1%}"],
             ["Zero readings", f"{(X_days == 0).sum() / readings:.1%}"], ["Largest reading", f"{np.nanmax(X_days):,.0f} kWh"],
             ["'Everyone is honest' accuracy", f"{1 - y.mean():.1%}, catches 0 thieves"]]
    emit(type="facts", rows=facts)
    log(f"Period {dates[0].date()} to {dates[-1].date()}, {len(y):,} customers, {int(y.sum()):,} confirmed thieves")
    step(0, 1, "Data understood")

    # ---------------- Task 2: split first, then features, then scaling fitted on train only
    idx = np.arange(len(y))
    idx_train, idx_tmp = train_test_split(idx, test_size=0.30, stratify=y, shuffle=True, random_state=SEED)
    idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, stratify=y[idx_tmp], shuffle=True, random_state=SEED)
    y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
    emit(type="split", rows=[[n, int((v == 0).sum()), int(v.sum()), len(v)] for n, v in
                             [("Train", y_train), ("Validation", y_val), ("Test", y_test)]])
    log("Stratified 70 / 15 / 15 split done BEFORE any fitting")
    parts, size = [], 3000
    for a in range(0, len(y), size):
        parts.append(make_features(X_days[a:a + size], dates))
        step(1, 0.02 + 0.6 * min(1, (a + size) / len(y)), f"Building features: {min(a + size, len(y)):,} of {len(y):,} meters")
    F = pd.concat(parts, ignore_index=True)
    del parts
    names = list(F.columns)
    F_train, F_val, F_test = F.iloc[idx_train], F.iloc[idx_val], F.iloc[idx_test]
    prep = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())])
    X_train, X_val, X_test = prep.fit_transform(F_train), prep.transform(F_val), prep.transform(F_test)
    log(f"{len(names)} features per customer; imputer and scaler fitted on the training set only")

    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    log(f"Class weights: honest {cw[0]:.3f}, thief {cw[1]:.3f} (each thief counts {cw[1] / cw[0]:.1f} times)")
    P_val, P_test = {}, {}

    def report(name):
        p = P_test[name] >= 0.5
        emit(type="model", name=name, precision=precision_score(y_test, p, zero_division=0), recall=recall_score(y_test, p),
             f1=f1_score(y_test, p), auc=roc_auc_score(y_test, P_test[name]), prauc=average_precision_score(y_test, P_test[name]))

    step(1, 0.68, "Training logistic regression")
    lr = LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED).fit(X_train, y_train)
    P_val["Logistic Regression"], P_test["Logistic Regression"] = (lr.predict_proba(v)[:, 1] for v in (X_val, X_test))
    report("Logistic Regression")
    step(1, 0.74, "Training random forest (400 trees)")
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features="sqrt",
                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED).fit(X_train, y_train)
    P_val["Random Forest"], P_test["Random Forest"] = (rf.predict_proba(v)[:, 1] for v in (X_val, X_test))
    report("Random Forest")
    step(1, 1, "Baselines trained")

    # ---------------- Task 3: feed-forward neural network
    d_in = X_train.shape[1]

    def build_nn(dropout, l2):
        reg = regularizers.l2(l2) if l2 else None
        m = keras.Sequential([keras.Input(shape=(d_in,)),
                              layers.Dense(64, activation="relu", kernel_regularizer=reg, name="hidden_1"), layers.Dropout(dropout),
                              layers.Dense(32, activation="relu", kernel_regularizer=reg, name="hidden_2"), layers.Dropout(dropout),
                              layers.Dense(1, activation="sigmoid", name="output")])
        m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
        return m

    class Live(keras.callbacks.Callback):
        """Sends the loss of every epoch to the dashboard the moment the epoch ends."""
        def __init__(self, net, n, f0, f1, expected):
            super().__init__()
            self.a = (net, n, f0, f1, expected)

        def on_epoch_end(self, epoch, logs=None):
            net, n, f0, f1, expected = self.a
            emit(type="epoch", net=net, epoch=epoch + 1, loss=float(logs["loss"]), val_loss=float(logs["val_loss"]),
                 val_auc=float(logs["val_auc"]), weights=weight_code(self.model) if net != "cnn" else None)
            step(n, f0 + (f1 - f0) * min(1, (epoch + 1) / expected),
                 f"{ {'plain': 'Network without regularization', 'reg': 'Regularized network', 'cnn': '1-D CNN on raw days'}[net] }: epoch {epoch + 1}")

    sw = lambda v: np.where(v == 1, cw[1], cw[0])
    layers_tab = [["Dense 64, ReLU", f"{d_in} x 64 + 64", d_in * 64 + 64], ["Dense 32, ReLU", "64 x 32 + 32", 2080], ["Output, sigmoid", "32 x 1 + 1", 33]]
    emit(type="layers", rows=layers_tab, total=sum(r[2] for r in layers_tab))
    fit = dict(sample_weight=sw(y_train), validation_data=(X_val, y_val, sw(y_val)), batch_size=256, verbose=0)
    n_plain = 60 if fast else 150
    keras.utils.set_random_seed(SEED)
    h_plain = build_nn(0.0, 0.0).fit(X_train, y_train, epochs=n_plain, callbacks=[Live("plain", 2, 0, 0.4 if not fast else 0.5, n_plain)], **fit).history
    log(f"Without regularization: validation loss {min(h_plain['val_loss']):.3f} at its best, {h_plain['val_loss'][-1]:.3f} at the end (overfitting)")
    keras.utils.set_random_seed(SEED)
    nn = build_nn(0.3, 1e-4)
    assert nn.count_params() == sum(r[2] for r in layers_tab)             # hand calculation = Keras
    stop = lambda k: keras.callbacks.EarlyStopping(monitor="val_loss", patience=k, restore_best_weights=True)
    h_reg = nn.fit(X_train, y_train, epochs=300, callbacks=[stop(15), Live("reg", 2, 0.4 if not fast else 0.5, 0.6 if not fast else 0.98, 60)], **fit).history
    best_ep = int(np.argmin(h_reg["val_loss"])) + 1
    log(f"Dropout + L2 + early stopping: best epoch {best_ep}, validation loss {min(h_reg['val_loss']):.3f}")
    predict = lambda v: np.concatenate([nn(v[a:a + 8192].astype("float32"), training=False).numpy().ravel() for a in range(0, len(v), 8192)])
    P_val["Neural Network"], P_test["Neural Network"] = predict(X_val), predict(X_test)
    report("Neural Network")

    cnn_params = 0
    if not fast:
        S = make_sequence_input(X_days)
        s_mean, s_std = S[idx_train][..., 0].mean(), S[idx_train][..., 0].std()       # train statistics only
        S[..., 0] = (S[..., 0] - s_mean) / s_std
        keras.utils.set_random_seed(SEED)
        cnn = keras.Sequential([keras.Input(shape=(S.shape[1], 2)),
                                layers.Conv1D(16, 7, padding="same", activation="relu"), layers.MaxPooling1D(4),
                                layers.Conv1D(32, 7, padding="same", activation="relu"), layers.MaxPooling1D(4),
                                layers.Conv1D(32, 5, padding="same", activation="relu"), layers.GlobalAveragePooling1D(), layers.Dropout(0.3),
                                layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4)), layers.Dense(1, activation="sigmoid")])
        cnn.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
        cnn.fit(S[idx_train], y_train, sample_weight=sw(y_train), validation_data=(S[idx_val], y_val, sw(y_val)), epochs=40,
                batch_size=256, verbose=0, callbacks=[stop(6), Live("cnn", 2, 0.6, 0.98, 40)])
        P_val["1-D CNN (raw daily)"], P_test["1-D CNN (raw daily)"] = (cnn.predict(S[i], verbose=0, batch_size=1024).ravel() for i in (idx_val, idx_test))
        report("1-D CNN (raw daily)")
        cnn_params = int(cnn.count_params())
        del S
    step(2, 1, "Neural networks trained")

    # ---------------- Task 4: evaluation and cost-based threshold (chosen on validation, applied once to test)
    step(3, 0.1, "Combining models")
    rank = lambda p, ref: np.searchsorted(np.sort(ref), p, side="right") / len(ref)
    ens = {"Ensemble RF + NN": ["Random Forest", "Neural Network"]}
    if not fast:
        ens["Ensemble RF + NN + CNN"] = ["Random Forest", "Neural Network", "1-D CNN (raw daily)"]
    base_val = dict(P_val)
    for e, members in ens.items():
        P_val[e] = np.mean([rank(base_val[m], base_val[m]) for m in members], axis=0)
        P_test[e] = np.mean([rank(P_test[m], base_val[m]) for m in members], axis=0)
        report(e)
    step(3, 0.3, "Searching the lowest-cost threshold on validation")
    thr = {m: best_threshold(y_val, p) for m, p in P_val.items()}
    odds = cw[1] / cw[0] / C_FN
    t_nn = thr["Neural Network"]
    p_nn = P_test["Neural Network"]
    log(f"Cost rule 5 : 1. Theory for the weighted network says {odds / (1 + odds):.3f}, the search on validation found {t_nn:.3f}")
    B = 200 if fast else 1000
    rng, boot = np.random.default_rng(SEED), {m: ([], []) for m in P_test}
    for b in range(B):
        i = rng.integers(0, len(y_test), len(y_test))
        for m, p in P_test.items():
            boot[m][0].append(fast_auc(y_test[i], p[i]))
            boot[m][1].append(cost_at(y_test[i], p[i], thr[m]))
        if b % 50 == 0:
            step(3, 0.35 + 0.6 * b / B, f"Confidence intervals: resample {b} of {B}")
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    final = []
    for m, p in P_test.items():
        f = p >= thr[m]
        final.append({"name": m, "thr": thr[m], "cost": cost_at(y_test, p, thr[m]), "auc": float(roc_auc_score(y_test, p)),
                      "caught": int((f & (y_test == 1)).sum()), "visits": int(f.sum())})
    final.sort(key=lambda r: r["cost"])
    emit(type="final", rows=final, nobody=int(C_FN * y_test.sum()), thieves=int(y_test.sum()), n=len(y_test))
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    platt = LogisticRegression(C=1e6).fit(logit(P_val["Neural Network"]).reshape(-1, 1), y_val)
    step(3, 1, "Models compared")

    # ---------------- Task 5: explainability and fairness
    rng, base_auc, imp = np.random.default_rng(SEED), roc_auc_score(y_test, p_nn), []
    for j, name in enumerate(names):
        drops = []
        for _ in range(2 if fast else 5):
            Xp = X_test.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base_auc - fast_auc(y_test, predict(Xp)))
        imp.append((name, float(np.mean(drops))))
        if j % 4 == 0:
            step(4, 0.75 * (j + 1) / len(names), f"Permutation importance: feature {j + 1} of {len(names)}")
    imp.sort(key=lambda r: -r[1])
    emit(type="importance", rows=[[phrase(f), v] for f, v in imp[:6]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw_mean = np.nanmean(X_days, axis=1)
    low_cut = float(np.nanpercentile(raw_mean[idx_train], 25))
    low = (raw_mean[idx_test] <= low_cut) | np.isnan(raw_mean[idx_test])
    poor = miss_ratio[idx_test] > 0.30
    flagged = p_nn >= t_nn

    def rates(mask):
        m = lambda c: flagged[mask & (y_test == c)]
        return {"n": int(mask.sum()), "tpr": float(m(1).mean()) if len(m(1)) else None, "fpr": float(m(0).mean()) if len(m(0)) else None}
    fair = [["Lowest 25% of usage", rates(low)], ["Other households", rates(~low)],
            ["Poor meter data (over 30% missing)", rates(poor)], ["Good meter data", rates(~poor)]]
    emit(type="fairness", rows=fair)
    step(4, 1, "Explained and audited")

    # ---------------- Task 6: hand the results to the dashboard and the inspectors
    step(5, 0.2, "Writing reasons for each meter")
    pick = np.unique(np.concatenate([np.argsort(-p_nn)[:220], np.random.default_rng(SEED).choice(len(y_test), min(120, len(y_test)), replace=False)]))
    _, rc = reason_codes(predict, X_test[pick], names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monthly = monthly_means(X_days, dates)
    num = lambda v, k=2: None if not np.isfinite(v) else round(float(v), k)
    r4 = lambda a: [round(float(v), 4) for v in a]
    customers = [{"id": ids[idx_test[i]][:8].upper(), "t": int(i), "y": int(y_test[i]), "monthly": [num(v) for v in monthly.iloc[idx_test[i]]],
                  "missing": round(float(F_test.iloc[i].missing_ratio), 3), "reasons": [{"f": f, "text": t, "d": round(d, 3)} for f, t, d in r]}
                 for i, r in zip(pick, rc)]
    key = {"Logistic Regression": "lr", "Random Forest": "rf", "Neural Network": "nn", "1-D CNN (raw daily)": "cnn",
           "Ensemble RF + NN": "ens", "Ensemble RF + NN + CNN": "ens3"}

    def meter(mask, dist):
        c = np.where(mask)[0]
        return int(c[np.argmin(dist(p_nn[c]))]) if len(c) else None
    mr = miss_ratio[idx_test]
    real = [("Caught thief", meter((y_test == 1) & (mr < .1), lambda p: -p)),
            ("Missed thief", meter((y_test == 1) & (mr < .1) & ~flagged, lambda p: np.abs(p - 0.25))),
            ("Honest home", meter((y_test == 0) & (mr < .05) & ~flagged, lambda p: np.abs(p - 0.08))),
            ("False alarm", meter((y_test == 0) & (mr < .1) & flagged, lambda p: -p))]
    first = dates[0]
    payload = {
        "months": [d.strftime("%b %Y") for d in monthly.columns],
        "typical": [num(v) or 0 for v in monthly.iloc[idx_train][y_train == 0].median()],
        "cost": {"fp": C_FP, "fn": C_FN},
        "models": [{"key": key[m], "name": m, "thr": round(thr[m], 4), "auc": round(float(roc_auc_score(y_test, p)), 4),
                    "auc_ci": r4(ci(boot[m][0])), "cost": cost_at(y_test, p, thr[m]), "cost_ci": [round(v) for v in ci(boot[m][1])],
                    "gains": r4(gains(y_test, p)[::32])} for m, p in P_test.items()],
        "test": {"y": y_test.tolist(), "g_cons": low.astype(int).tolist(), "g_meter": poor.astype(int).tolist(), **{key[m]: r4(p) for m, p in P_test.items()}},
        "val": {"y": y_val.tolist(), **{key[m]: r4(p) for m, p in P_val.items()}},
        "customers": customers,
        "importance": [{"f": f, "text": phrase(f), "v": round(v, 4)} for f, v in imp[:12]],
        "curves": {"plain_train": r4(h_plain["loss"]), "plain_val": r4(h_plain["val_loss"]), "reg_train": r4(h_reg["loss"]), "reg_val": r4(h_reg["val_loss"])},
        "summary": {"customers": len(y), "thieves": int(y.sum()), "days": len(dates), "test_n": len(y_test), "test_thieves": int(y_test.sum()),
                    "params": int(nn.count_params()), "cnn_params": cnn_params},
        "model": {"features": names, "W": [np.round(w, 7).tolist() for w in nn.get_weights()],
                  "impute": np.round(prep["impute"].statistics_, 7).tolist(), "mean": np.round(prep["scale"].mean_, 7).tolist(),
                  "scale": np.round(prep["scale"].scale_, 7).tolist(), "platt": [round(float(platt.coef_[0, 0]), 6), round(float(platt.intercept_[0]), 6)],
                  "thr": round(t_nn, 4), "day_month": [int((d.year - first.year) * 12 + d.month - first.month) for d in dates]},
        "real_meters": [{"name": n, "id": ids[idx_test[i]][:8].upper(), "y": int(y_test[i]), "daily": [num(v) for v in X_days[idx_test[i]]]}
                        for n, i in real if i is not None],
        "dates": [str(d.date()) for d in dates],
        "run": {"file": data_file, "mode": "fast" if fast else "full", "finished": time.strftime("%d %b %Y, %H:%M"), "seconds": round(time.time() - t_start)},
    }
    step(5, 0.7, "Saving the trained model")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nn.save(OUT_DIR / "ffnn_theft.keras")
    # 300 test meters without their labels: a ready file for trying "Score new meters"
    demo = np.random.default_rng(1).choice(idx_test, min(300, len(idx_test)), replace=False)
    sample = pd.DataFrame(X_days[demo], columns=payload["dates"])
    sample.insert(0, "METER_ID", ids[demo])
    sample.to_csv(OUT_DIR / "sample_new_meters.csv", index=False)
    tmp = OUT_DIR / "dashboard_data.json.part"
    tmp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(OUT_DIR / "dashboard_data.json")
    payload["run"]["seconds"] = round(time.time() - t_start)
    nnr = next(r for r in final if r["name"] == "Neural Network")
    emit(type="done", seconds=payload["run"]["seconds"], best=final[0], nn=nnr, nobody=int(C_FN * y_test.sum()),
         thieves=int(y_test.sum()), n=len(y_test), base_rate=float(y_test.mean()))
    step(5, 1, "Finished")
    return payload


# ----------------------------------------------------------------------------- scoring new, unlabelled meters
def score_table(raw, payload):
    """Rank new meters with the network that was just trained. Returns (rows, warnings)."""
    ids, y, X, dates = table_to_arrays(raw)
    M, trained, notes = payload["model"], pd.DatetimeIndex(payload["dates"]), []
    if len(dates) != len(trained) or (dates != trained).any():
        # Different period: line the newest reading up with the newest training day and keep the same window length.
        shifted = dates + (trained[-1] - dates[-1])
        A = np.full((len(X), len(trained)), np.nan)
        pos = trained.get_indexer(shifted)
        A[:, pos[pos >= 0]] = X[:, pos >= 0]
        cover = (pos >= 0).sum() / len(trained)
        if cover < 0.5:
            raise DataError(f"These readings cover only {cover:.0%} of the {len(trained):,} reading dates that the model was trained on. "
                            "Upload a longer history with the same reading interval, or train the model on your own labelled file.")
        notes.append("The dates differ from the training period, so readings were lined up by position. "
                     "Treat these scores as a trial until the model is retrained on your own data.")
        X = A
    empty = ~np.isfinite(X).any(axis=1)
    F = make_features(X, trained)[M["features"]].to_numpy(dtype=float)
    F = np.where(np.isfinite(F), F, np.array(M["impute"]))
    Z = (F - np.array(M["mean"])) / np.array(M["scale"])
    W1, b1, W2, b2, W3, b3 = (np.array(w) for w in M["W"])

    def predict(v):
        h = np.maximum(np.maximum(v @ W1 + b1, 0) @ W2 + b2, 0) @ W3 + b3
        return 1 / (1 + np.exp(-np.clip(h.ravel(), -50, 50)))
    p = predict(Z)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    cal = 1 / (1 + np.exp(-(M["platt"][0] * np.log(q / (1 - q)) + M["platt"][1])))
    order = [i for i in np.argsort(-p, kind="stable") if not empty[i]]
    if empty.any():
        notes.append(f"{int(empty.sum())} meters have no readings at all and were not scored; check those meters by hand.")
    reasons = {}
    for a in range(0, min(len(order), 2000), 200):                    # reasons for the 2,000 riskiest meters
        part = order[a:a + 200]
        for i, r in zip(part, reason_codes(predict, Z[part], M["features"])[1]):
            reasons[i] = "; ".join(t for _, t, d in r if d > 0.005)
    rows = [{"rank": k + 1, "id": ids[i], "risk": round(float(p[i]), 4), "chance": round(float(cal[i]), 4),
             "visit": bool(p[i] >= M["thr"]), "reasons": reasons.get(i, "")} for k, i in enumerate(order)]
    return rows, notes


if __name__ == "__main__":
    def show(**e):
        if e["type"] == "log":
            print("  ", e["text"], flush=True)
        elif e["type"] == "epoch" and e["epoch"] % 10 == 0:
            print(f"   [{e['net']}] epoch {e['epoch']:3d}  loss {e['loss']:.3f}  val_loss {e['val_loss']:.3f}  val_auc {e['val_auc']:.3f}", flush=True)
        elif e["type"] == "final":
            for r in e["rows"]:
                print(f"   {r['name']:<24} threshold {r['thr']:.3f}  cost {r['cost']:>5}  AUC {r['auc']:.3f}  {r['caught']} thieves in {r['visits']} visits", flush=True)
        elif e["type"] == "done":
            print(f"Finished in {e['seconds']} s. Results: {OUT_DIR}", flush=True)
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    try:
        run_pipeline(show, args[0] if args else "data.csv", "--fast" in sys.argv)
    except DataError as err:
        sys.exit(f"Problem with the data: {err}")
