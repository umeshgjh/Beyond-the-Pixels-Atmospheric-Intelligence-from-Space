"""Small helpers for CV comparison tables."""

import pandas as pd

from obscura.cv import CVResult
from obscura.data import TARGETS

METRIC_COLS = [f"rmse_{t}" for t in TARGETS] + ["mcrmse"]


def md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Minimal markdown table (avoids adding a tabulate dependency)."""
    def fmt(v):
        return format(v, floatfmt) if isinstance(v, float) else str(v)
    head = "| | " + " | ".join(map(str, df.columns)) + " |"
    sep = "|---" * (len(df.columns) + 1) + "|"
    body = ["| " + str(i) + " | " + " | ".join(fmt(v) for v in row) + " |"
            for i, row in zip(df.index, df.itertuples(index=False))]
    return "\n".join([head, sep, *body])


def paired_vs(res: CVResult, ref: CVResult, cols=METRIC_COLS) -> pd.DataFrame:
    """Fold-paired comparison (same seed+fold => same validation rows). Negative = res better."""
    m = res.fold_metrics.merge(ref.fold_metrics, on=["seed", "fold"], suffixes=("", "_ref"))
    rows = {}
    for c in cols:
        d = m[c] - m[f"{c}_ref"]
        rows[c] = {"mean_delta": d.mean(), "std_delta": d.std(ddof=1),
                   "folds_better": f"{int((d < 0).sum())}/{len(d)}",
                   "folds_worse": f"{int((d > 0).sum())}/{len(d)}"}
    return pd.DataFrame(rows).T


def within_between(oof: pd.DataFrame, train: pd.DataFrame, targets=TARGETS) -> pd.DataFrame:
    """Per target: OOF corr overall / between site means / within site (demeaned); seed mean."""
    import numpy as np

    from obscura.data import GROUP_COL, ID_COL

    o = oof.merge(train[[ID_COL, GROUP_COL, *targets]], on=ID_COL)
    rows = []
    for t in targets:
        acc = []
        for _, g in o[o[t].notna()].groupby("seed"):
            p, y = g[f"pred_{t}"], g[t]
            sm = g.groupby(GROUP_COL)[[f"pred_{t}", t]].mean()
            pc = p - g.groupby(GROUP_COL)[f"pred_{t}"].transform("mean")
            yc = y - g.groupby(GROUP_COL)[t].transform("mean")
            acc.append((np.corrcoef(p, y)[0, 1], np.corrcoef(sm.iloc[:, 0], sm.iloc[:, 1])[0, 1],
                        np.corrcoef(pc, yc)[0, 1] if pc.std() > 0 else np.nan))
        a = np.nanmean(np.array(acc), axis=0)
        rows.append({"target": t, "corr": a[0], "corr_between_site": a[1],
                     "corr_within_site": a[2]})
    return pd.DataFrame(rows).set_index("target")


def per_site_delta(a: pd.DataFrame, b: pd.DataFrame, train: pd.DataFrame,
                   targets=TARGETS) -> pd.DataFrame:
    """Per site and target: RMSE(a) - RMSE(b) and SSE(a) - SSE(b), all seeds pooled."""
    import numpy as np

    from obscura.data import GROUP_COL, ID_COL

    m = a.merge(b, on=[ID_COL, "seed", "fold"], suffixes=("_a", "_b")).merge(
        train[[ID_COL, GROUP_COL, *targets]], on=ID_COL)
    rows = []
    for site, g in m.groupby(GROUP_COL):
        r = {GROUP_COL: site}
        for t in targets:
            gg = g[g[t].notna()]
            if len(gg):
                ea, eb = (gg[t] - gg[f"pred_{t}_a"]) ** 2, (gg[t] - gg[f"pred_{t}_b"]) ** 2
                r[t] = np.sqrt(ea.mean()) - np.sqrt(eb.mean())
                r[f"sse_{t}"] = ea.sum() - eb.sum()
        rows.append(r)
    return pd.DataFrame(rows).set_index(GROUP_COL)
