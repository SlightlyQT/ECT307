"""ECT307 - Rectangular Waveguide Mode & Propagation Analyzer (Streamlit dashboard)

Reuses the functions from wg_analyzer.py (Mode, generate_modes, merge_sort,
lower_bound, upper_bound, degenerate_groups), so the dashboard and the report
use exactly the same code.

Run:  streamlit run app.py        (keep it in the same folder as wg_analyzer.py)
"""
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import wg_analyzer as wg

st.set_page_config(page_title="Waveguide Analyzer", page_icon="📡", layout="wide")

PRESETS = {
    "WR-90 (X-band)": (22.86, 10.16, 10.0, 3, 3),
    "Square 20 mm": (20.0, 20.0, 12.0, 2, 2),
    "Custom": (22.86, 10.16, 10.0, 3, 3),
}
BLUE, GREY, ORANGE = "#2f6db5", "#9aa5b1", "#e8702a"


# ------------------------------------------------------------------ analysis
def run_analysis(a_mm, b_mm, f_ghz, m_max, n_max):
    """Same pipeline as analyse() in wg_analyzer.py, without the printing."""
    f = f_ghz * 1e9
    modes = wg.generate_modes(a_mm * 1e-3, b_mm * 1e-3, m_max, n_max)
    for m in modes:
        m.analyse(f)
    srt = wg.merge_sort(modes)
    fcs = [m.fc for m in srt]
    return modes, srt, fcs


def to_df(modes):
    rows = []
    for i, m in enumerate(modes, 1):
        rows.append({
            "Rank": i, "Mode": m.name, "Type": m.kind, "m": m.m, "n": m.n,
            "fc (GHz)": round(m.fc / 1e9, 4), "Status": m.status,
            "beta (rad/m)": None if m.beta is None else round(m.beta, 2),
            "vp (1e8 m/s)": None if m.vp is None else round(m.vp / 1e8, 4),
            "vg (1e8 m/s)": None if m.vg is None else round(m.vg / 1e8, 4),
            "Z_TE (ohm)": None if m.z_te is None else round(m.z_te, 2),
            "Z_TM (ohm)": None if m.z_tm is None else round(m.z_tm, 2),
        })
    return pd.DataFrame(rows)


def names(lst):
    return ", ".join(m.name for m in lst) if lst else "none"


# ------------------------------------------------------------------ sidebar
st.sidebar.title("📡 Waveguide inputs")
preset = st.sidebar.selectbox("Preset", list(PRESETS))
a0, b0, f0, mm0, nm0 = PRESETS[preset]
k = preset  # changing preset resets the widgets below
a = st.sidebar.number_input("Broad dimension a (mm)", 0.1, 500.0, a0, 0.01, key=f"a{k}")
b = st.sidebar.number_input("Narrow dimension b (mm)", 0.1, 500.0, b0, 0.01, key=f"b{k}")
f_ghz = st.sidebar.number_input("Operating frequency f (GHz)", 0.1, 500.0, f0, 0.1, key=f"f{k}")
m_max = st.sidebar.number_input("m_max", 0, 9, mm0, 1, key=f"m{k}")
n_max = st.sidebar.number_input("n_max", 0, 9, nm0, 1, key=f"n{k}")
st.sidebar.caption("Air-filled, lossless, perfectly conducting walls. "
                   "Indices are limited to 9 because mode names are built from digits.")

st.title("Rectangular Waveguide Mode & Propagation Analyzer")
st.caption("ECT307 Microwave Engineering · IIIT Kota · modes sorted with Merge Sort, "
           "searches done with binary search")

# ------------------------------------------------------------------ validation
if b > a:
    st.error("Narrow dimension b must satisfy 0 < b ≤ a.")
    st.stop()
if m_max + n_max == 0:
    st.error("No valid modes: m_max + n_max must be greater than 0.")
    st.stop()

modes, srt, fcs = run_analysis(a, b, f_ghz, int(m_max), int(n_max))
prop = [m for m in srt if m.status == "Propagating"]
df_sorted = to_df(srt)

# next distinct cutoff above the dominant one -> single-mode band
nxt = next((m.fc for m in srt if not wg.near_equal(m.fc, srt[0].fc)), None)
band = f"{srt[0].fc / 1e9:.4f} – {nxt / 1e9:.4f} GHz" if nxt else "n/a"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Modes generated", len(srt))
c2.metric("Propagating at f", f"{len(prop)} of {len(srt)}")
c3.metric("Dominant mode", srt[0].name, f"fc = {srt[0].fc / 1e9:.4f} GHz", delta_color="off")
c4.metric("Single-mode band", band)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Modes & ranking", "Propagation", "Dispersion", "Search", "Algorithms"])

# ------------------------------------------------------------------ tab 1
with tab1:
    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("Sorted by cutoff frequency")
        st.dataframe(df_sorted[["Rank", "Mode", "fc (GHz)", "Status"]],
                     hide_index=True, height=420, width="stretch")
        st.download_button("Download full table (CSV)", df_sorted.to_csv(index=False),
                           "waveguide_modes.csv", "text/csv")
    with right:
        st.subheader("Cutoff frequencies vs operating frequency")
        chart_df = df_sorted.copy()
        bars = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("Mode:N", sort=list(chart_df["Mode"]), title=None),
            y=alt.Y("fc (GHz):Q"),
            color=alt.Color("Status:N", scale=alt.Scale(
                domain=["Propagating", "Evanescent"], range=[BLUE, GREY]), legend=alt.Legend(orient="top")),
            tooltip=["Mode", "fc (GHz)", "Status"])
        rule = alt.Chart(pd.DataFrame({"f": [f_ghz]})).mark_rule(
            color=ORANGE, strokeDash=[6, 4], size=2).encode(y="f:Q")
        label = alt.Chart(pd.DataFrame({"f": [f_ghz], "t": [f"f = {f_ghz:g} GHz"]})).mark_text(
            align="left", dx=4, dy=-6, color=ORANGE).encode(y="f:Q", text="t:N")
        st.altair_chart((bars + rule + label).properties(height=380), width="stretch")

    st.markdown(f"**First five modes:** {names(srt[:5])}")
    st.subheader("Degenerate / near-degenerate groups (relative tolerance 1e-6)")
    groups = wg.degenerate_groups(srt)
    if groups:
        st.dataframe(pd.DataFrame({
            "fc (GHz)": [round(g[0].fc / 1e9, 4) for g in groups],
            "Modes": [", ".join(m.name for m in g) for g in groups],
            "Size": [len(g) for g in groups]}), hide_index=True, width="stretch")
    else:
        st.info("No degenerate groups for this geometry.")

# ------------------------------------------------------------------ tab 2
with tab2:
    st.subheader(f"Propagation parameters at {f_ghz:g} GHz")
    if prop:
        d = to_df(prop).drop(columns=["Rank", "Status", "m", "n", "Type"])
        st.dataframe(d.apply(lambda c: c.map(lambda v: "N/A" if pd.isna(v) else str(v))),
                     hide_index=True, width="stretch")
        vmax = max(m.vp for m in prop)
        vmin = min(m.vg for m in prop)
        hv = [m for m in prop if math.isclose(m.vp, vmax, rel_tol=1e-9)]
        lv = [m for m in prop if math.isclose(m.vg, vmin, rel_tol=1e-9)]
        x1, x2 = st.columns(2)
        x1.metric("Highest phase velocity", names(hv), f"{vmax / 1e8:.4f} ×10⁸ m/s", delta_color="off")
        x2.metric("Lowest group velocity", names(lv), f"{vmin / 1e8:.4f} ×10⁸ m/s", delta_color="off")
    else:
        st.warning("No mode propagates at this frequency (f is at or below every cutoff).")
    ev = [m for m in srt if m.status == "Evanescent"]
    with st.expander(f"Evanescent modes ({len(ev)})"):
        st.write(names(ev))

# ------------------------------------------------------------------ tab 3
with tab3:
    st.subheader("Dispersion of a single mode")
    pick = st.selectbox("Mode", [m.name for m in srt], key="disp_mode")
    md = next(m for m in srt if m.name == pick)
    x = np.linspace(1.001, 4.0, 400)                       # f / fc
    R = np.sqrt(1 - 1 / x ** 2)
    dd = pd.DataFrame({"f/fc": x, "f (GHz)": x * md.fc / 1e9, "vp/c": 1 / R, "vg/c": R,
                       "beta (rad/m)": 2 * math.pi * x * md.fc / wg.C * R,
                       "Z/eta0": (1 / R) if md.kind == "TE" else R})
    zname = "Z_TE / eta0 = 1/R" if md.kind == "TE" else "Z_TM / eta0 = R"
    cc1, cc2 = st.columns(2)
    v = dd.melt("f/fc", ["vp/c", "vg/c"], "Quantity", "value")
    mark_x = f_ghz * 1e9 / md.fc
    # the curves only cover f/fc in [1.001, 4]; a marker left of 1 would stretch the shared x-axis,
    # so the operating-frequency line is drawn only when the mode propagates (f/fc > 1)
    def with_marker(chart):
        if mark_x <= 1:
            return chart
        ref = alt.Chart(pd.DataFrame({"x": [mark_x]})).mark_rule(color=ORANGE, strokeDash=[6, 4])
        return chart + ref.encode(x="x:Q")
    with cc1:
        st.caption("Phase and group velocity (normalised to c)")
        ch = alt.Chart(v).mark_line().encode(
            x="f/fc:Q", y=alt.Y("value:Q", scale=alt.Scale(domain=[0, 6]), title="v / c"),
            color="Quantity:N")
        st.altair_chart(with_marker(ch).properties(height=300), width="stretch")
    with cc2:
        st.caption(f"Wave impedance ({zname})")
        ch = alt.Chart(dd).mark_line(color=BLUE).encode(
            x="f/fc:Q", y=alt.Y("Z/eta0:Q", scale=alt.Scale(domain=[0, 6]), title="Z / η0"))
        st.altair_chart(with_marker(ch).properties(height=300), width="stretch")
    if mark_x > 1:
        st.caption(f"Dashed line = your operating frequency ({f_ghz:g} GHz = {mark_x:.3f} × fc of {pick}).")
    else:
        st.caption(f"Your operating frequency ({f_ghz:g} GHz) is at or below fc of {pick}, "
                   "so it is evanescent and lies left of this plot.")
    st.caption("Reminders: vp > c is allowed (no information travels at vp); vp·vg = c² for every mode.")

# ------------------------------------------------------------------ tab 4
with tab4:
    s1, s2, s3 = st.columns(3)
    with s1:
        st.subheader("Mode lookup")
        q = st.text_input("Mode name (e.g. TE10, tm11)", "TE10")
        idx = {m.name: m for m in modes}
        m = idx.get(q.strip().upper())
        if m is None:
            st.error(f"Mode '{q}' not found in generated set.")
        else:
            st.write(f"**{m.name}**: fc = {m.fc / 1e9:.4f} GHz, status = {m.status}")
            if m.status == "Propagating":
                z = m.z_te if m.kind == "TE" else m.z_tm
                st.write(f"β = {m.beta:.2f} rad/m  \nvp = {m.vp:.4e} m/s  \nvg = {m.vg:.4e} m/s  \n"
                         f"Z_{m.kind} = {z:.2f} Ω")
    with s2:
        st.subheader("Modes with fc < f")
        fq = st.number_input("f (GHz)", 0.0, 1000.0, float(f_ghz), 0.1, key="fq")
        kk = wg.lower_bound(fcs, fq * 1e9)
        st.write(f"**{kk}** mode(s): {names(srt[:kk])}")
        st.caption("lower_bound: first index with fc ≥ f")
    with s3:
        st.subheader("Modes with f_low ≤ fc ≤ f_high")
        lo = st.number_input("f_low (GHz)", 0.0, 1000.0, 10.0, 0.1, key="lo")
        hi = st.number_input("f_high (GHz)", 0.0, 1000.0, 20.0, 0.1, key="hi")
        if lo > hi:
            st.error("f_low must be ≤ f_high")
        else:
            i, j = wg.lower_bound(fcs, lo * 1e9), wg.upper_bound(fcs, hi * 1e9)
            st.write(f"**{j - i}** mode(s): {names(srt[i:j])}")
            st.caption("lower_bound(f_low) and upper_bound(f_high), then slice")

# ------------------------------------------------------------------ tab 5
with tab5:
    N = len(modes)
    st.subheader("Cost for the current input")
    cnt = [0]
    real = wg.near_equal

    def counting(x, y):
        cnt[0] += 1
        return real(x, y)

    wg.near_equal = counting
    try:
        wg.merge_sort(modes)
    finally:
        wg.near_equal = real
    # exact worst case for this merge sort: N·⌈log₂N⌉ − 2^⌈log₂N⌉ + 1 (equals N·log₂N − N + 1 only when N is a power of 2)
    worst = N * math.ceil(math.log2(N)) - 2 ** math.ceil(math.log2(N)) + 1 if N > 1 else 0
    y1, y2, y3 = st.columns(3)
    y1.metric("N (modes)", N)
    y2.metric("Merge Sort comparisons", cnt[0], f"worst case = {worst}", delta_color="off")
    y3.metric("Binary search probes", f"≤ {math.ceil(math.log2(N + 1))}")
    st.markdown(
        "- **Merge Sort**: Θ(N log N) in best, average and worst case, O(N) extra space, stable.\n"
        "- **Binary search** (`lower_bound` / `upper_bound`): O(log N); a range query is O(log N + K) "
        "for K returned modes. It works only because the list is sorted first.\n"
        "- **Dictionary lookup** by name: O(1) average.\n"
        "- **Relative tolerance 1e-6** is used to compare computed cutoffs, because floating-point "
        "rounding can make mathematically equal cutoffs differ in the last bits.")
