"""Plotly charts for SHAP results (waterfall, summary and global importance) - same plotting library as the rest of the app."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.explainability.explainer import RowExplanation, ShapResult, global_importance


def fig_waterfall(exp: RowExplanation, kind: str = "risk", top_k: int = 8):
    """Waterfall of one prediction in log-odds: average model output -> each factor -> this prediction."""
    import plotly.graph_objects as go
    top = exp.factors[:top_k]
    rest = sum(f.impact for f in exp.factors[top_k:])
    labels = ["Average prediction"] + [f"{f.description}: {_v(f.value)}" for f in top]
    measures = ["absolute"] + ["relative"] * len(top)
    values = [exp.base_margin] + [f.impact for f in top]
    if abs(rest) > 1e-9:
        labels.append("All other factors"); measures.append("relative"); values.append(rest)
    labels.append("This prediction"); measures.append("total"); values.append(exp.margin)
    fig = go.Figure(go.Waterfall(orientation="h", y=labels, x=values, measure=measures,
                                 increasing={"marker": {"color": "#c9302c"}}, decreasing={"marker": {"color": "#2e9e6b"}},
                                 totals={"marker": {"color": "#1f3a5f"}}, connector={"line": {"color": "#999"}}))
    fig.update_layout(template="plotly_white", title=f"Why this {kind} prediction ({exp.probability:.0%}): red raises, green lowers the risk",
                      xaxis_title="Model output (log-odds)", yaxis={"autorange": "reversed"}, height=60 * len(labels) + 140)
    return fig


def _v(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)


def fig_importance(res: ShapResult, features: list[str], top_k: int = 12):
    import plotly.express as px
    imp = global_importance(res, features).head(top_k).iloc[::-1]
    return px.bar(imp, x="mean_abs_shap", y="feature", orientation="h", template="plotly_white",
                  title="Global importance: mean |SHAP| per feature", labels={"mean_abs_shap": "mean |SHAP| (log-odds)", "feature": ""})


def fig_summary(res: ShapResult, top_k: int = 12, max_points: int = 1500, seed: int = 0):
    """SHAP summary (beeswarm style): one dot per row; x = effect on the prediction, colour = feature value (low to high)."""
    import plotly.graph_objects as go
    imp = res.values.abs().mean().sort_values(ascending=False).head(top_k)
    cols = list(imp.index)
    rng = np.random.default_rng(seed)
    n = len(res.values)
    sel = rng.choice(n, size=min(n, max_points), replace=False) if n > max_points else np.arange(n)
    fig = go.Figure()
    for pos, c in enumerate(cols[::-1]):
        x = res.values[c].to_numpy()[sel]
        v = res.X[c].to_numpy()[sel]
        ok = ~np.isnan(v)
        lo, hi = (np.nanmin(v), np.nanmax(v)) if ok.any() else (0, 1)
        norm = np.where(ok, (v - lo) / (hi - lo) if hi > lo else 0.5, np.nan)
        y = pos + rng.uniform(-0.28, 0.28, len(x))
        fig.add_scatter(x=x[ok], y=y[ok], mode="markers", name=c, showlegend=False,
                        marker=dict(size=5, color=norm[ok], colorscale=[[0, "#2f6fd1"], [1, "#d6336c"]], cmin=0, cmax=1, opacity=0.7),
                        hovertemplate=f"{c}<br>SHAP %{{x:.3f}}<extra></extra>")
        if (~ok).any():
            fig.add_scatter(x=x[~ok], y=y[~ok], mode="markers", showlegend=False, marker=dict(size=5, color="#9aa0a6", opacity=0.6),
                            hovertemplate=f"{c} (missing)<br>SHAP %{{x:.3f}}<extra></extra>")
    fig.update_layout(template="plotly_white", height=60 * len(cols) + 160, title="SHAP summary: blue = low feature value, pink = high, grey = missing",
                      xaxis_title="Effect on the prediction (log-odds; right = higher risk)",
                      yaxis=dict(tickmode="array", tickvals=list(range(len(cols))), ticktext=cols[::-1]))
    fig.add_vline(x=0, line_color="#999")
    return fig
