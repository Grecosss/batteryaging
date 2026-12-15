"""Battery Aging Digital Twin - Streamlit εφαρμογή.

Εκτέλεση:  streamlit run batteryagingapp.py
"""

import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import model
from data import load_data

st.set_page_config(page_title="Battery Aging Digital Twin", page_icon="🔋", layout="wide")

BLUE, ORANGE, RED, GREEN, AMBER, TEAL = "#257de0", "#f47230", "#dc3c3d", "#0aac23", "#f5a623", "#00b894"
GRAY = "rgba(128,128,128,0.25)"   # ημιδιαφανές γκρι: φαίνεται σωστά και σε φωτεινό και σε σκούρο θέμα
DATA_FILE = Path(__file__).parent / "metadata.csv"
LEVEL_COLOR = {"OK": GREEN, "WARNING": AMBER, "CRITICAL": RED}

# Στυλ για τις κάρτες και το banner. Χρησιμοποιούμε ημιδιαφανή χρώματα και το χρώμα κειμένου
# του θέματος, ώστε να δουλεύει αυτόματα σε φωτεινό/σκούρο.
st.markdown("""
<style>
.banner { border-left: 6px solid var(--c); background: color-mix(in srgb, var(--c) 12%, transparent);
          border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; }
.banner .lvl { font-size: 0.8rem; font-weight: 700; }
.banner .ttl { font-size: 1.2rem; font-weight: 700; }
.banner .det { opacity: 0.75; }
.card { display: flex; flex-direction: column; justify-content: center; height: var(--h, 200px); }
.card .lab { opacity: 0.7; font-size: 0.9rem; }
.card .val { font-size: 2.1rem; font-weight: 700; line-height: 1.2; }
.card .val small { font-size: 1rem; font-weight: 500; opacity: 0.7; }
.card .note { opacity: 0.7; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- δεδομένα (με cache)
@st.cache_data(show_spinner="Φόρτωση δεδομένων...")
def get_data():
    return load_data(DATA_FILE)


@st.cache_data(show_spinner="Έλεγχος του μοντέλου σε όλες τις μπαταρίες...")
def get_backtest():
    cycles, report, _ = get_data()
    res = model.backtest(cycles, report)
    return res, model.error_table(res), model.interval_width(res)


@st.cache_data(show_spinner="Έλεγχος της πρόβλεψης RUL...")
def get_rul_backtest(eol_pct):
    cycles, report, _ = get_data()
    return model.rul_backtest(cycles, report, eol_pct, get_backtest()[2])


@st.cache_resource
def get_forest(battery):
    cycles, report, _ = get_data()
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    return model.fit_forest(cycles, initial, exclude=battery)


if not DATA_FILE.exists():
    st.error(f"Δεν βρέθηκε το αρχείο δεδομένων: {DATA_FILE}. Βάλτε το metadata.csv στον ίδιο φάκελο με την εφαρμογή.")
    st.stop()

cycles, report, impedance = get_data()
usable = report.index[report["usable"]].tolist()


# ---------------------------------------------------------------- βοηθητικές συναρτήσεις
def banner(level, title, details):
    color = LEVEL_COLOR[level]
    more = "<br>".join(details)
    st.markdown(f'<div class="banner" style="--c:{color}"><div class="lvl" style="color:{color}">● {level}</div>'
                f'<div class="ttl">{title}</div><div class="det">{more}</div></div>', unsafe_allow_html=True)


def card(label, value, unit="", note="", height=200):
    st.markdown(f'<div class="card" style="--h:{height - 50}px"><div class="lab">{label}</div>'
                f'<div class="val">{value}<small> {unit}</small></div><div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def donut(percent, color, label, center=None):
    """Κυκλικό γράφημα (donut) με το ποσοστό στο κέντρο."""
    percent = float(np.clip(percent, 0, 100))
    fig = go.Figure(go.Pie(values=[percent, 100 - percent], hole=0.75, sort=False, direction="clockwise",
                           marker=dict(colors=[color, GRAY]), textinfo="none", hoverinfo="skip", showlegend=False))
    fig.add_annotation(text=f"<b>{center or f'{percent:.0f}%'}</b>", showarrow=False, font=dict(size=28))
    fig.update_layout(height=170, margin=dict(l=0, r=0, t=5, b=5))
    st.markdown(f"**{label}**")
    st.plotly_chart(fig, width="stretch")


def charging_advice(level, temp, nominal_ah):
    """Προτεινόμενος ρυθμός φόρτισης (C-rate) για το BMS.

    Απλοί κανόνες: όσο χειρότερη η κατάσταση της μπαταρίας, τόσο πιο αργή η φόρτιση.
    Σε πολύ χαμηλή ή υψηλή θερμοκρασία μειώνουμε επιπλέον. Δεν προκύπτει από εκπαιδευμένο μοντέλο.
    """
    rate = {"OK": 1.0, "WARNING": 0.5, "CRITICAL": 0.25}[level]
    why = {"OK": "κανονική κατάσταση", "WARNING": "αυξημένη φθορά", "CRITICAL": "κρίσιμη κατάσταση"}[level]
    if temp >= 40:
        rate, why = rate / 2, why + ", υψηλή θερμοκρασία"
    elif temp <= 10:
        rate, why = rate / 2, why + ", χαμηλή θερμοκρασία"
    return rate, rate * nominal_ah, why


def trend_chart(x, y, color, label, unit):
    """Μετρήσεις ως τελείες και καμπύλη τάσης (κινητή διάμεσος)."""
    import pandas as pd
    trend = pd.Series(y).rolling(31, center=True, min_periods=7).median().rolling(9, center=True, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Μετρήσεις", marker=dict(color=color, size=5, opacity=0.35)))
    fig.add_trace(go.Scatter(x=x, y=trend, mode="lines", name="Τάση", line=dict(color=color, width=2.5)))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος",
                      yaxis_title=f"{label} ({unit})", legend=dict(orientation="h", y=1.1))
    return fig


# ---------------------------------------------------------------- πλαϊνή μπάρα
st.sidebar.header("Ρυθμίσεις")
battery = st.sidebar.selectbox("Μπαταρία", usable)
eol_pct = st.sidebar.select_slider("Όριο τέλους ζωής (% της αρχικής χωρητικότητας)",
                                   options=[90, 85, 80, 75, 70], value=80)

df = cycles[cycles["battery_id"] == battery].reset_index(drop=True)
imp_b = impedance[impedance["battery_id"] == battery].sort_values("Cycle")
last_cycle = int(df["Cycle"].max())
initial = float(report.loc[battery, "αρχική_χωρητικότητα"])
threshold = initial * eol_pct / 100

st.sidebar.subheader("Προσομοίωση")
start = st.sidebar.slider("Κύκλος", 15, last_cycle, 40)
speed = st.sidebar.select_slider("Ταχύτητα", options=["αργά", "κανονικά", "γρήγορα"], value="κανονικά")
delay = {"αργά": 0.5, "κανονικά": 0.2, "γρήγορα": 0.05}[speed]
play = st.sidebar.button("▶ Έναρξη προσομοίωσης", type="primary", width="stretch")
show_actual = st.sidebar.toggle("Εμφάνιση των πραγματικών τιμών", value=False,
                                help="Δείχνει τι έγινε τελικά, για να κρίνουμε την πρόβλεψη.")
# st.sidebar.caption("Θέμα (φωτεινό/σκούρο): μενού ⋮ πάνω δεξιά → Settings.")


# ---------------------------------------------------------------- επισκόπηση
def draw(cycle):
    """Σχεδιάζει όλη την επισκόπηση για τον κύκλο `cycle`."""
    live = df[df["Cycle"] <= cycle]
    capacity = live["Capacity"].values
    temp = float(live["ambient_temperature"].iloc[-1])
    soh = capacity[-1] / initial * 100

    future = np.arange(cycle + 1, cycle + 1 + model.HORIZON)
    curve = model.forecast(live["Cycle"].values, capacity, temp, initial, get_forest(battery), future)["hybrid"]
    width = get_backtest()[2]
    lower, upper = curve - width, curve + width

    # RUL: στην καμπύλη πρόβλεψης, και το εύρος 80% από το διάστημα εμπιστοσύνης
    rul = model.first_crossing(curve, threshold)
    rul_min, rul_max = model.first_crossing(lower, threshold), model.first_crossing(upper, threshold)
    fade = abs(np.polyfit(live["Cycle"].tail(10), live["Capacity"].tail(10), 1)[0] * 1000)

    # ειδοποιήσεις (ακριβώς όπως στον πίνακα της εργασίας)
    drop, drop_ah = model.sudden_drop(capacity)
    alerts = []
    if soh <= eol_pct:
        alerts.append(("CRITICAL", "Τέλος ζωής – προγραμματισμός αντικατάστασης.",
                       f"Η χωρητικότητα ({capacity[-1]:.3f} Ah) είναι κάτω από το όριο EOL ({threshold:.3f} Ah)."))
    if drop:
        alerts.append(("CRITICAL", "Εντοπίστηκε πιθανή βλάβη κυψέλης.",
                       f"Απότομη πτώση χωρητικότητας κατά {drop_ah * 1000:.0f} mAh σε έναν κύκλο."))
    if soh > eol_pct and rul is not None and rul <= 15:
        alerts.append(("CRITICAL", "Επικείμενο τέλος ζωής της μπαταρίας.", f"RUL ≈ {rul} κύκλοι (όριο: 15)."))
    elif soh > eol_pct and rul is not None and rul <= 35:
        alerts.append(("WARNING", "Αυξημένη φθορά – απαιτείται παρακολούθηση.", f"RUL ≈ {rul} κύκλοι (όριο: 35)."))
    alerts.sort(key=lambda a: ["CRITICAL", "WARNING"].index(a[0]))
    if alerts:
        level = alerts[0][0]
        banner(level, alerts[0][1], [a[2] for a in alerts])
    else:
        level = "OK"
        banner("OK", "Η μπαταρία λειτουργεί φυσιολογικά.", ["Δεν υπάρχει ενεργή ειδοποίηση."])

    # πρώτη σειρά: SoH, χωρητικότητα, RUL, στρατηγική φόρτισης
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(soh, LEVEL_COLOR[level], "Υγεία μπαταρίας (SoH)", f"{soh:.1f}%")
    with c2, st.container(border=True, height=250):
        card("Χωρητικότητα", f"{capacity[-1]:.3f}", "Ah", f"Αρχικά {initial:.3f} Ah ({capacity[-1] - initial:+.3f} Ah)")
    with c3, st.container(border=True, height=250):
        if soh <= eol_pct:
            card("Υπολειπόμενη ζωή (RUL)", "0", "κύκλοι", "Το όριο EOL έχει ήδη επιτευχθεί")
        elif rul is None:
            card("Υπολειπόμενη ζωή (RUL)", f">{model.HORIZON}", "κύκλοι", "Πέρα από την πρόβλεψή μας")
        else:
            card("Υπολειπόμενη ζωή (RUL)", f"~{rul}", "κύκλοι",
                 f"Εύρος 80%: {rul_min or '<1'} έως {rul_max or '>' + str(model.HORIZON)} κύκλοι")
    with c4, st.container(border=True, height=250):
        rate, amps, why = charging_advice(level, temp, initial)
        card("Προτεινόμενη φόρτιση (BMS)", f"{rate:.2f}C", "", f"≈ {amps:.1f} A · {why}")

    # δεύτερη σειρά: αντίσταση, θερμοκρασία, ρυθμός πτώσης
    recent = imp_b[imp_b["Cycle"] <= cycle].tail(5)
    re_txt = f"{recent['Re'].mean():.0f}" if len(recent) else "-"
    rct_txt = f"{recent['Rct'].mean():.0f}" if len(recent) else "-"
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=150):
        card("Εσωτερική αντίσταση (Re)", re_txt, "mΩ", "Μέσος όρος 5 τελευταίων μετρήσεων", height=150)
    with c2, st.container(border=True, height=150):
        card("Εσωτερική αντίσταση (Rct)", rct_txt, "mΩ", "Μέσος όρος 5 τελευταίων μετρήσεων", height=150)
    with c3, st.container(border=True, height=150):
        card("Θερμοκρασία περιβάλλοντος", f"{temp:.0f}", "°C", "Στον τρέχοντα κύκλο", height=150)
    with c4, st.container(border=True, height=150):
        card("Ρυθμός πτώσης", f"{fade:.1f}", "mAh/κύκλο", f"Κύκλος {cycle} από {last_cycle}", height=150)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[future, future[::-1]], y=np.r_[upper, lower[::-1]], fill="toself",
                             fillcolor="rgba(244,114,48,0.18)", line=dict(width=0),
                             name="Διάστημα εμπιστοσύνης 80%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=live["Cycle"], y=capacity, mode="lines", name="Μετρημένη χωρητικότητα",
                             line=dict(color=BLUE, width=2)))
    if show_actual:
        later = df[(df["Cycle"] > cycle) & (df["Cycle"] <= cycle + model.HORIZON)]
        fig.add_trace(go.Scatter(x=later["Cycle"], y=later["Capacity"], mode="lines", name="Πραγματικές τιμές",
                                 line=dict(color="gray", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=future, y=curve, mode="lines", name="Πρόβλεψη",
                             line=dict(color=ORANGE, width=2, dash="dash")))
    fig.add_hline(y=threshold, line_color=RED, line_dash="dot",
                  annotation_text=f"Τέλος ζωής ({eol_pct}%)", annotation_position="bottom left")
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)", legend=dict(orientation="h", y=1.1))
    with st.container(border=True):
        st.markdown("**Χωρητικότητα και πρόβλεψη φθοράς**")
        st.plotly_chart(fig, width="stretch", key=f"chart_{cycle}")


tab1, tab2, tab3, tab4 = st.tabs(["Επισκόπηση", "Αντίσταση και θερμοκρασία", "Ακρίβεια μοντέλου", "Όλες οι μπαταρίες"])

with tab1:
    st.title("🔋 Battery Aging Digital Twin")
    st.caption(f"Μπαταρία {battery} · επανάληψη ιστορικών δεδομένων της NASA")
    place = st.empty()
    if play:
        for c in range(start, last_cycle + 1):
            with place.container():
                draw(c)
            time.sleep(delay)
        st.toast("Η προσομοίωση ολοκληρώθηκε.")
    else:
        with place.container():
            draw(start)

with tab2:
    st.write(f"Μετρήσεις της μπαταρίας {battery} σε όλη τη διάρκεια της ζωής της.")
    if imp_b.empty:
        st.info("Αυτή η μπαταρία δεν έχει έγκυρες μετρήσεις αντίστασης.")
    else:
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("**Αντίσταση ηλεκτρολύτη (Re)**")
            st.plotly_chart(trend_chart(imp_b["Cycle"], imp_b["Re"].values, BLUE, "Re", "mΩ"), width="stretch")
        with c2, st.container(border=True):
            st.markdown("**Αντίσταση μεταφοράς φορτίου (Rct)**")
            st.plotly_chart(trend_chart(imp_b["Cycle"], imp_b["Rct"].values, "#6a4ce2", "Rct", "mΩ"), width="stretch")
        st.caption("Η εσωτερική αντίσταση αυξάνεται όσο γερνά η μπαταρία. Εμφανίζεται για παρακολούθηση, "
                   "δεν χρησιμοποιείται από το μοντέλο πρόβλεψης.")
    with st.container(border=True):
        st.markdown("**Θερμοκρασία περιβάλλοντος**")
        fig = go.Figure(go.Scatter(x=df["Cycle"], y=df["ambient_temperature"], mode="lines", line=dict(color=ORANGE, width=2)))
        fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος", yaxis_title="°C")
        fig.update_yaxes(range=[df["ambient_temperature"].min() - 10, df["ambient_temperature"].max() + 10])
        st.plotly_chart(fig, width="stretch")

with tab3:
    res, errors, _ = get_backtest()
    mean = errors.mean()
    improvement = (1 - mean["hybrid"] / mean["const"]) * 100
    rul_bt = get_rul_backtest(eol_pct)
    st.write("Για κάθε μπαταρία εκπαιδεύουμε το μοντέλο **μόνο στις υπόλοιπες** και του ζητάμε να προβλέψει "
             "από πολλά σημεία της ζωής της. Έπειτα συγκρίνουμε με τις πραγματικές μετρήσεις.")

    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(improvement, GREEN, "Βελτίωση έναντι σταθερής")
    with c2, st.container(border=True, height=250):
        card("Σφάλμα χωρητικότητας", f"{mean['hybrid']:.3f}", "Ah", f"Αν μένει σταθερή: {mean['const']:.3f} Ah")
    if len(rul_bt):
        rul_err = (rul_bt["pred"] - rul_bt["true"]).abs().mean()
        coverage = ((rul_bt["true"] >= rul_bt["early"]) & (rul_bt["true"] <= rul_bt["late"])).mean() * 100
        with c3, st.container(border=True, height=250):
            card("Σφάλμα RUL", f"{rul_err:.0f}", "κύκλοι", f"{rul_bt['battery_id'].nunique()} μπαταρίες φτάνουν στο {eol_pct}%")
        with c4, st.container(border=True, height=250):
            donut(coverage, BLUE, "Το πραγματικό RUL μέσα στο εύρος 80%")
    else:
        with c3, st.container(border=True, height=250):
            card("Σφάλμα RUL", "-", "", f"Καμία μπαταρία δεν φτάνει στο {eol_pct}%")

    names = {"hybrid": "Συνδυασμός (το μοντέλο μας)", "forest": "Μόνο Random Forest", "const": "Σταθερή χωρητικότητα"}
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Μέσο σφάλμα χωρητικότητας ανά μοντέλο**")
        fig = go.Figure(go.Bar(y=[names[k] for k in names], x=[mean[k] for k in names], orientation="h",
                               marker_color=[ORANGE, TEAL, "gray"], text=[f"{mean[k]:.3f} Ah" for k in names],
                               textposition="outside", cliponaxis=False))
        fig.update_layout(height=300, margin=dict(l=0, r=30, t=10, b=0), xaxis_title="Ah")
        fig.update_xaxes(range=[0, mean.max() * 1.3])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with right, st.container(border=True):
        st.markdown("**RUL: πρόβλεψη σε σχέση με την πραγματικότητα**")
        if len(rul_bt):
            top = max(rul_bt["true"].max(), rul_bt["pred"].max()) * 1.05
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Τέλεια πρόβλεψη",
                                     line=dict(color="gray", dash="dash")))
            fig.add_trace(go.Scatter(x=rul_bt["true"], y=rul_bt["pred"], mode="markers", name="Προβλέψεις",
                                     marker=dict(color=ORANGE, size=7, opacity=0.8),
                                     text=rul_bt["battery_id"], hovertemplate="%{text}: πραγματικό %{x}, πρόβλεψη %{y}<extra></extra>"))
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Πραγματικό RUL (κύκλοι)",
                              yaxis_title="Προβλεπόμενο RUL (κύκλοι)", legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Διαλέξτε υψηλότερο όριο EOL στην πλαϊνή μπάρα.")
    if len(rul_bt) and rul_bt["battery_id"].nunique() < 4:
        st.warning(f"Μόνο {rul_bt['battery_id'].nunique()} μπαταρία(ες) φτάνουν στο όριο {eol_pct}%, "
                   "άρα η ακρίβεια του RUL εδώ δεν είναι αξιόπιστη. Δοκιμάστε όριο 80%.")
    st.caption("Ο συνδυασμός είναι μόνο ελάχιστα καλύτερος από το Random Forest μόνο του. "
               "Τα σφάλματα είναι μέσος όρος πάνω σε 16 μπαταρίες, άρα με μικρό δείγμα.")
    table = errors.rename(columns=names).round(3)
    table.index.name = "Μπαταρία"
    st.dataframe(table, width="stretch")

with tab4:
    c1, c2 = st.columns([1, 3])
    with c1, st.container(border=True, height=250):
        donut(len(usable) / len(report) * 100, BLUE, "Χρήσιμες μπαταρίες", f"{len(usable)}/{len(report)}")
    with c2:
        st.write("Η επιλεγμένη μπαταρία (μπλε) σε σύγκριση με όλες τις υπόλοιπες που χρησιμοποιήθηκαν. "
                 "Οι υπόλοιπες έχουν πολύ λίγους κύκλους ή διαφορετικό πρωτόκολλο δοκιμής.")
        with st.expander("Ποιες μπαταρίες αφαιρέθηκαν και γιατί"):
            bad = report[~report["usable"]][["κύκλοι_αρχικά", "κύκλοι_έγκυροι", "λόγος"]]
            bad.index.name = "Μπαταρία"
            st.dataframe(bad, width="stretch")

    fig = go.Figure()
    for name in usable:
        g = cycles[cycles["battery_id"] == name]
        fig.add_trace(go.Scatter(
            x=g["Cycle"], y=g["Capacity"] / report.loc[name, "αρχική_χωρητικότητα"] * 100, name=name,
            mode="lines", line=dict(color=BLUE if name == battery else "rgba(150,150,150,0.5)",
                                    width=3 if name == battery else 1),
            showlegend=name == battery))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), hovermode="closest",
                      xaxis_title="Κύκλος", yaxis_title="SoH (%)")
    st.plotly_chart(fig, width="stretch")
