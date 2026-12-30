"""India AQI forecast application. Start it with:  streamlit run app.py"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aqi_core import HERE, level
from forecaster import Forecaster
from texts import COLORS, INK_ON, T
from update_data import update

st.set_page_config(page_title="India AQI forecast", layout="wide")
BLUE, ORANGE, GREY, MUTE, GRID = "#257de0", "#f47230", "#8c8c8c", "#666666", "#e4e4e4"
HI_MONTHS = ["जन", "फ़र", "मार्च", "अप्रैल", "मई", "जून", "जुल", "अग", "सित", "अक्टू", "नव", "दिस"]
st.markdown("""<style>
.block-container{padding-top:3.6rem;max-width:1180px}
.card{border:1px solid #e4e4e4;border-radius:10px;padding:14px 16px;min-height:132px}
.card small{color:#666;font-size:.86rem}.card b{font-size:2.3rem;font-weight:600;line-height:1.25;margin-right:.6rem}
.chip{display:inline-block;border-radius:6px;padding:2px 10px;font-size:.9rem;font-weight:600;white-space:nowrap;vertical-align:middle}
.adv{border-left:4px solid;padding:2px 0 2px 14px;margin:.3rem 0 1rem}
table.aqi{width:100%;border-collapse:collapse;font-size:.95rem}table.aqi th{color:#666;font-weight:500;text-align:left}
table.aqi td,table.aqi th{padding:7px 10px;border-bottom:1px solid #ececec}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def engine():
    return Forecaster()


@st.cache_data(show_spinner=False)
def all_cities(day, last):
    return engine().all_cities(day)


left, right = st.columns([3, 1])
lang = right.radio("Language / भाषा", list(T), horizontal=True)
w, fc = T[lang], engine()
fmt = lambda d: d.strftime("%d %b %Y") if lang == "English" else f"{d.day} {HI_MONTHS[d.month - 1]} {d.year}"
chip = lambda k: f'<span class="chip" style="background:{COLORS[k]};color:{INK_ON[k]}">{w["levels"][k]}</span>'
left.title(w["title"])
left.write(w["intro"].format(n=len(fc.cities), d=fmt(fc.last)))


def style(fig, height, legend=True):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=10, b=8), plot_bgcolor="white", hovermode="x unified", showlegend=legend,
                      font=dict(size=14, color="#191919"), legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=False, tickfont_color=MUTE, linecolor="#c9c9c9")
    fig.update_yaxes(gridcolor=GRID, tickfont_color=MUTE, zeroline=False)
    return fig


one, india, past, acc = st.tabs(w["tabs"])

# -------------------------------------------------------------------------------- one city
with one:
    a, b = st.columns([2, 1])
    city = a.selectbox(w["city"], fc.cities, index=fc.cities.index("Delhi"), key="city")
    first = pd.Timestamp(fc.cfg["periods"]["test"][0])
    date = b.date_input(w["date"], fc.last.date(), min_value=first.date(), max_value=fc.last.date(), help=w["date_help"], format="DD/MM/YYYY", key="date")
    try:
        f, h = fc.forecast(city, date), fc.history(city, date)
    except ValueError as err:
        st.warning(str(err))
    else:
        now, nxt, top = h.iloc[-1], f.iloc[0], f.loc[f.aqi.idxmax()]
        likely = lambda r: w["range"].format(a=int(r.low), b=int(r.high))
        for col, head, value, k, foot in zip(st.columns(3), (w["today"].format(d=fmt(now.date)), f'{w["tomorrow"]}, {fmt(nxt.date)}', f'{w["worst"]}, {fmt(top.date)}'),
                                             (now.aqi, nxt.aqi, top.aqi), (int(level(now.aqi)), int(nxt.level), int(top.level)), ("", likely(nxt), likely(top))):
            col.markdown(f'<div class="card"><small>{head}</small><br><b>{value:.0f}</b>{chip(k)}<br><small>{foot}</small></div>', unsafe_allow_html=True)
        st.write("")
        chart, side = st.columns([1.7, 1], gap="large")
        with chart:
            st.markdown(f'**{w["chart"]}**')
            x, x0 = list(f.date), [h.date.iloc[-1]] + list(f.date)
            fig = go.Figure()
            fig.add_scatter(x=x0 + x0[::-1], y=[now.aqi, *f.high] + [*f.low[::-1], now.aqi], fill="toself", fillcolor="rgba(37,125,224,.14)", mode="lines", line_width=0,
                            name=w["likely"], hoverinfo="skip")
            fig.add_scatter(x=h.date, y=h.aqi, line=dict(color=GREY, width=2), name=w["reported"], hovertemplate="%{y:.0f}")
            fig.add_scatter(x=x0, y=[now.aqi, *f.aqi], line=dict(color=BLUE, width=2.5), mode="lines+markers", marker_size=8, name=w["forecast"], hovertemplate="%{y:.0f}")
            if f.actual.notna().any():
                fig.add_scatter(x=x, y=f.actual, line=dict(color=ORANGE, width=2), mode="lines+markers", marker_size=7, name=w["happened"], hovertemplate="%{y:.0f}")
            peak = np.nanmax([h.aqi.max(), f.high.max(), f.actual.max()])
            for k, y in enumerate((100, 200, 300, 400)):
                if y < peak:
                    fig.add_hline(y=y, line=dict(color="#bdbdbd", width=1), layer="below")
                    fig.add_annotation(x=1.01, xref="paper", xanchor="left", y=y, text=f'{w["levels"][k + 2]} >{y}', showarrow=False, font=dict(size=12, color=MUTE))
            st.plotly_chart(style(fig.update_yaxes(range=[0, peak * 1.12]), 380).update_layout(margin_r=105), width="stretch", config=dict(displayModeBar=False))
        with side:
            k = int(nxt.level)
            st.markdown(f'**{w["advice"]}**')
            st.markdown(f'<div class="adv" style="border-color:{COLORS[k]}">{chip(k)}<br>{w["effect"]}: {w["effects"][k]}<br>{w["do"]}: {w["steps"][k]}</div>', unsafe_allow_html=True)
            st.markdown(f'**{w["why"]}**')
            why, base = fc.explain(city, date)
            names, v = [w["groups"][g] for g in why], list(why.values())
            fig = go.Figure(go.Bar(x=v, y=names, orientation="h", marker_color=[ORANGE if z > 0 else BLUE for z in v], width=.55, text=[f"{z:+.0f}" for z in v],
                                   textposition="outside", cliponaxis=False, hoverinfo="skip"))
            m = max(map(abs, v)) * 1.45 + 1
            fig.update_xaxes(range=[-m, m], showticklabels=False, zeroline=True, zerolinecolor="#bdbdbd")
            fig.update_yaxes(autorange="reversed", showgrid=False)
            st.plotly_chart(style(fig, 190, False).update_yaxes(gridcolor="white", tickfont_color="#191919"), width="stretch", config=dict(displayModeBar=False))
            st.caption(w["why_note"].format(b=base))
        st.markdown(f'**{w["table"]}**')
        rows = "".join(f"<tr><td>{fmt(r.date)}</td><td><b>{r.aqi:.0f}</b></td><td>{r.low:.0f} - {r.high:.0f}</td><td>{chip(int(r.level))}</td></tr>" for r in f.itertuples())
        st.markdown(f'<table class="aqi"><tr>{"".join(f"<th>{c}</th>" for c in w["cols"])}</tr>{rows}</table>', unsafe_allow_html=True)

# -------------------------------------------------------------------------------- all cities
with india:
    a, b = st.columns([1, 2])
    day = a.select_slider(w["days"], range(1, 8), 1, key="day")
    states = sorted(fc.info.state.unique())
    state = b.selectbox(w["state"], [w["all_states"], *states])
    table = all_cities(day, fc.last)
    table = table if state == w["all_states"] else table[table.state == state]
    st.markdown(f'**{w["india"]}: {fmt(fc.last + pd.Timedelta(days=day))}**')
    st.markdown(" &nbsp; ".join(f"{chip(k)} {int((table.level == k).sum())}" for k in range(6)), unsafe_allow_html=True)
    st.write("")
    a, b = st.columns([1.05, 1], gap="large")
    with a:
        fig = go.Figure()
        for k in range(6):
            z = table[table.level == k]
            fig.add_scatter(x=z.lon, y=z.lat, mode="markers", marker=dict(size=11, color=COLORS[k], line=dict(color="white", width=1.2)), name=w["levels"][k],
                            text=z.city + ", " + z.state, customdata=z.aqi, hovertemplate="%{text}: %{customdata:.0f}<extra></extra>")
        fig = style(fig, 560, False).update_layout(hovermode="closest")
        st.plotly_chart(fig.update_xaxes(visible=False).update_yaxes(visible=False, scaleanchor="x", scaleratio=1.08), width="stretch", config=dict(displayModeBar=False))
        st.caption(w["map"])
    with b:
        show = table[["city", "state", "today", "aqi", "level"]].copy()
        show["level"] = [w["levels"][k] for k in show.level]
        show.columns = w["india_cols"]
        st.dataframe(show, hide_index=True, width="stretch", height=530, column_config={c: st.column_config.NumberColumn(format="%d") for c in w["india_cols"][2:4]})
        st.download_button(w["download"], show.to_csv(index=False).encode("utf-8-sig"), "aqi_forecast.csv", "text/csv")

# -------------------------------------------------------------------------------- past years
with past:
    city2 = st.selectbox(w["city"], fc.cities, index=fc.cities.index(city), key="past_city")
    s = pd.Series(fc.m["aqi"][:, fc.cities.index(city2)], fc.m["days"]).dropna()
    g = s.groupby([s.index.year, s.index.month]).agg(["mean", "size"])
    z = g["mean"].where(g["size"] >= 10).unstack().reindex(columns=range(1, 13)).dropna(how="all")
    st.markdown(f'**{w["past"]}: {city2}**')
    names = HI_MONTHS if lang != "English" else ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    k = np.where(z.notna(), level(z.fillna(0)), np.nan)
    scale_ = [[(i + e) / 6, COLORS[i]] for i in range(6) for e in (0, 1)]
    fig = go.Figure(go.Heatmap(z=k, x=names, y=[str(y) for y in z.index], zmin=-.5, zmax=5.5, colorscale=scale_, showscale=False, xgap=3, ygap=3, hoverinfo="skip"))
    for i in range(len(z)):
        for j in range(12):
            if np.isfinite(k[i, j]):
                fig.add_annotation(x=j, y=i, text=f"{z.iloc[i, j]:.0f}", showarrow=False, font=dict(color=INK_ON[int(k[i, j])], size=14))
    st.plotly_chart(style(fig, 60 + 40 * len(z), False).update_yaxes(autorange="reversed", gridcolor="white", type="category"), width="stretch", config=dict(displayModeBar=False))
    st.markdown(" ".join(chip(k) for k in range(6)), unsafe_allow_html=True)
    st.caption(w["past_note"])

# -------------------------------------------------------------------------------- accuracy
with acc:
    sc = json.loads((HERE / "models" / "scores.json").read_text())
    st.write(w["acc"].format(n=sc["n"][0], a=fmt(pd.Timestamp(sc["first"])), b=fmt(pd.Timestamp(sc["last"]))))
    a, b = st.columns([1, 1.1], gap="large")
    with a:
        st.markdown(f'**{w["acc_chart"]}**')
        fig = go.Figure()
        for key, name, color in (("today", w["same"], GREY), ("mae", w["hybrid"], BLUE)):
            fig.add_scatter(x=list(range(1, 8)), y=sc[key], name=name, line=dict(color=color, width=2.5), mode="lines+markers", marker_size=8, hovertemplate="%{y:.1f}")
        fig.update_xaxes(title=w["days"], dtick=1)
        st.plotly_chart(style(fig, 340).update_yaxes(rangemode="tozero"), width="stretch", config=dict(displayModeBar=False))
    with b:
        rows = "".join(f"<tr><td>{i + 1}</td><td><b>{sc['mae'][i]:.1f}</b></td><td>{sc['today'][i]:.1f}</td><td>{sc['same'][i]:.0%}</td><td>{sc['near'][i]:.0%}</td></tr>" for i in range(7))
        st.markdown(f'<table class="aqi"><tr>{"".join(f"<th>{c}</th>" for c in w["acc_cols"])}</tr>{rows}</table>', unsafe_allow_html=True)
    st.info(w["acc_note"])

st.divider()
a, b = st.columns([3, 1])
a.caption(w["note"])
if b.button(w["update"], width="stretch"):
    try:
        with st.spinner(w["updating"]):
            newest = update()
        st.cache_resource.clear()
        st.cache_data.clear()
        st.session_state.pop("date", None)          # start again from the newest bulletin
        st.session_state.message = w["updated"].format(d=fmt(newest))
        st.rerun()
    except (OSError, ValueError) as err:
        st.error(w["failed"].format(e=err))
if "message" in st.session_state:
    st.success(st.session_state.pop("message"))
