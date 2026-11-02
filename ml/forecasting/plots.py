import pandas as pd
import plotly.graph_objects as go


def fig_forecast(history: pd.Series, fc: pd.DataFrame, title: str, history_days: int = 120, level: float = 0.90):
    """History + forecast line + shaded prediction interval."""
    h = history.iloc[-history_days:]
    f = go.Figure()
    f.add_scatter(x=h.index, y=h.values, name="Actual demand", mode="lines", line=dict(color="#1f77b4"))
    f.add_scatter(x=fc["date"], y=fc["upper"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    f.add_scatter(x=fc["date"], y=fc["lower"], mode="lines", line=dict(width=0), fill="tonexty",
                  fillcolor="rgba(255,127,14,0.2)", name=f"{int(level * 100)}% interval", hoverinfo="skip")
    f.add_scatter(x=fc["date"], y=fc["yhat"], name="Forecast", mode="lines", line=dict(color="#ff7f0e", dash="dash"))
    f.update_layout(title=title, template="plotly_white", yaxis_title="Units per day", xaxis_title=None,
                    legend=dict(orientation="h", y=-0.15))
    return f
