"""Browser demo: a local server that runs the real model on request.

    python -m src.demo            # or `make demo`; opens http://127.0.0.1:8441

Every day you pick is a fresh call to src/predict_today.py: the models are
refit on all history before that day, then applied to that morning's inputs.
The what-if sliders add a move to a group of markets and refit/predict again.
The test-set tab reads the committed tables in results/.
"""

import argparse
import contextlib
import io
import json
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pandas as pd
import sklearn

from . import config as C
from .predict_today import main as predict

WEB = C.ROOT / "demo"
FIRST_DAY = "2015-01-02"

NOTABLE = [  # (date, chip label, one-line context)
    ("2024-08-05", "Yen carry crash", "Yen carry-trade unwind; the Nikkei fell 12% overnight"),
    ("2023-03-13", "SVB failure", "First trading day after Silicon Valley Bank failed"),
    ("2025-04-07", "Tariff sell-off", "Third day of the April 2025 tariff sell-off"),
    ("2025-04-09", "Tariff pause", "Tariff pause announced at 1:18 p.m. ET, after the open"),
    ("2024-11-06", "Election morning", "Morning after the U.S. presidential election"),
    ("2025-01-27", "DeepSeek sell-off", "DeepSeek sell-off in U.S. chip stocks"),
    ("2020-03-16", "COVID crash", "Fed emergency rate cut on Sunday night"),
    ("2024-12-02", "Quiet Monday", "An ordinary Monday"),
]

# What-if sliders: one move added to every input of a market group.
SHIFTS = {
    "us_lag": ["spy_cc_lag", "spy_oc_lag", "spy_cc5_lag"],
    "asia": ["nikkei_ret", "nikkei_oc", "hangseng_ret", "hangseng_oc", "shanghai_ret", "shanghai_oc"],
    "europe_open": ["dax_gap", "cac_gap"],
    "europe_preopen": ["pre_dax", "pre_cac", "pre_ftse"],
}

LOCK = threading.Lock()  # redirect_stdout is process-wide


def run(q):
    date = q["date"]
    shift = {}
    for group, cols in SHIFTS.items():
        v = float(q.get(group, 0)) / 100
        if v:
            for c in cols:
                shift[c] = v
    buf, t0 = io.StringIO(), time.perf_counter()
    with LOCK, contextlib.redirect_stdout(buf):
        r = predict(date, refresh=False, shift=shift)
    r["elapsed_ms"] = round(1000 * (time.perf_counter() - t0))
    r["log"] = buf.getvalue().strip("\n")
    r["shifted"] = bool(shift)
    return r


def evidence():
    R = C.RESULTS_DIR
    tl = pd.read_csv(R / "timeline" / "curve.csv")
    tl = tl[tl["info"] == "International markets"]
    gy = pd.read_csv(R / "gap" / "walk_forward_by_year.csv")
    oy = pd.read_csv(R / "walk_forward_by_year.csv")
    oy = oy[oy.model == "LogReg"]
    gi = pd.read_csv(R / "gap" / "information_sets.csv")
    gi = gi[gi.model == "LogReg"].set_index("feature_set")
    ct = pd.read_csv(R / "classification_test.csv").set_index("model")
    pick = lambda key: gi[gi.index.str.contains(key, regex=False)].iloc[0]
    g4, g9 = pick("[MAIN]"), pick("09:25 ET")
    test = pd.read_parquet(C.PROCESSED).loc[C.TEST_START:C.SAMPLE_END]
    return {
        "test": {"start": str(test.index[0].date()), "end": str(test.index[-1].date()), "n": len(test)},
        "headline": {"gap_0400": {"auc": g4.auc, "acc": g4.accuracy}, "gap_0925": {"auc": g9.auc, "acc": g9.accuracy},
                     "gap_base": float((test["spy_gap"] > 0).mean()),
                     "oc": {"auc": ct.loc["LogReg", "auc"], "acc": ct.loc["LogReg", "accuracy"]},
                     "oc_base": ct.loc["Majority (always up)", "accuracy"]},
        "timeline": [{"t": r.time_et, "gap": r.gap_auc, "gap_lo": r.gap_auc_lo, "gap_hi": r.gap_auc_hi,
                      "oc": r.oc_auc, "oc_lo": r.oc_auc_lo, "oc_hi": r.oc_auc_hi, "n": int(r.n_features)}
                     for r in tl.itertuples()],
        "by_year": [{"year": int(g.year), "gap": g.auc, "oc": float(oy.loc[oy.year == g.year, "auc"].iloc[0])}
                    for g in gy.itertuples() if (oy.year == g.year).any()],
    }


def info(_):
    idx = pd.read_parquet(C.PROCESSED, columns=["spy_gap"]).loc[FIRST_DAY:].index
    return {"days": [t.strftime("%Y-%m-%d") for t in idx],
            "notable": [{"date": d, "short": s, "note": n} for d, s, n in NOTABLE],
            "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__},
            "evidence": evidence()}


ROUTES = {"/api/info": info, "/api/run": run}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(WEB), **k)

    def log_message(self, *a):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path not in ROUTES:
            return super().do_GET()
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            body, code = ROUTES[u.path](q), 200
        except (Exception, SystemExit) as e:
            body, code = {"error": str(e) or type(e).__name__}, 400
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8441)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"Demo running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
