import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Battery Digital Twin", page_icon="🔋", layout="wide")


# ----------------------------------------------------------------------
# Σταθερές & παραδοχές
# ----------------------------------------------------------------------
NOMINAL_AH = 2.0        # ονομαστική χωρητικότητα των 18650 του NASA dataset
HORIZON = 120           # πόσους κύκλους μπροστά κοιτάει το twin
MIN_POINTS_FIT = 12     # κάτω από αυτό δεν εμπιστευόμαστε το τοπικό fit
DECISION_EVERY = 5      # το BMS ξανασκέφτεται πολιτική φόρτισης ανά 5 κύκλους
FAULT_DROP = 0.12       # απότομη πτώση χωρητικότητας όταν "χαλάει" μια κυψέλη
FAULT_R_BUMP = 1.30     # και η αντίσταση ανεβαίνει ~30%

# ΠΑΡΑΔΟΧΗ: πόσο επιβραδύνεται η φθορά όταν φορτίζουμε πιο αργά.
# Δεν βγαίνουν από το NASA dataset (έχει σταθερό C-rate). Είναι λογικές τιμές
# που ακολουθούν την τάση της βιβλιογραφίας και μπορούν να αλλάξουν εδώ.
FADE_MULT = {1.0: 1.00, 0.6: 0.80, 0.4: 0.65, 0.2: 0.45}

# υστέρηση: ξαναανεβαίνουμε σε πιο γρήγορη φόρτιση μόνο όταν το RUL έχει καθαρά βελτιωθεί
RELEASE_RUL = {0.4: 25, 0.6: 45}

# Και οι επόμενες τιμές είναι παραδοχές (δεν μετρήθηκαν στο NASA dataset):
COOL_MULT = 0.90                    # η ενεργή ψύξη μειώνει τη φθορά κατά ~10%
SOC_MULT = {100: 1.00, 90: 0.92, 80: 0.85}   # χαμηλότερο ανώτατο SoC = λιγότερη φθορά
HEAT_C2 = 8.0                       # °C πάνω από το περιβάλλον στο 1C, αυξάνεται με το τετράγωνο του C-rate
COOL_HEAT = 0.6                     # η ψύξη κόβει τη θέρμανση στο 60%
FAULT_HEAT = 10.0                   # επιπλέον θέρμανση όταν υπάρχει βλάβη κυψέλης
TEMP_HIGH, TEMP_OK = 45.0, 42.0     # όρια θερμοκρασίας κυψέλης για ενεργοποίηση / απενεργοποίηση ψύξης

# Επικοινωνία twin ↔ φυσικό σύστημα
COMMAND_DELAY = 1       # μια εντολή που στέλνεται στον κύκλο t εφαρμόζεται στον t+1
SYNC_LAG = 5            # ελέγχουμε τι είχε προβλέψει το twin πριν από 5 κύκλους
SYNC_TOL = 0.05         # Ah, πάνω από αυτό θεωρούμε ότι το twin έχασε τον συγχρονισμό

ACT_NAMES = {"c_rate": "C-rate φόρτισης", "cooling": "Ψύξη", "soc": "Όριο SoC"}


# ----------------------------------------------------------------------
# Δεδομένα
# ----------------------------------------------------------------------
def _to_float(x):
    """Κάποια αρχεία έχουν τα Re/Rct ως μιγαδικά strings, π.χ. '(0.05+0j)'."""
    try:
        return float(x)
    except (TypeError, ValueError):
        try:
            return complex(str(x).replace(" ", "")).real
        except ValueError:
            return np.nan


@st.cache_data
def load_data(path="metadata.csv"):
    raw = pd.read_csv(path)
    raw["type"] = raw["type"].astype(str).str.strip().str.lower()

    have_imp = "Re" in raw.columns and "Rct" in raw.columns
    if have_imp:
        raw["Re"] = raw["Re"].map(_to_float)
        raw["Rct"] = raw["Rct"].map(_to_float)

    frames = []
    for bat_id, g in raw.groupby("battery_id"):
        g = g.reset_index(drop=True)          # η σειρά του αρχείου = χρονική σειρά
        g["cap"] = pd.to_numeric(g["Capacity"], errors="coerce")
        is_dis = (g["type"] == "discharge") & g["cap"].notna()
        g["n_dis"] = is_dis.cumsum()          # πόσες εκφορτίσεις έχουν γίνει μέχρι εδώ

        dis = g[is_dis].reset_index(drop=True).copy()
        if dis.empty:
            continue
        dis["cycle"] = np.arange(1, len(dis) + 1)
        dis["Capacity"] = dis["cap"]
        dis["soh"] = dis["Capacity"] / NOMINAL_AH * 100

        # Αντίσταση: αν έχουμε πραγματικές μετρήσεις impedance, τις χρησιμοποιούμε
        r_measured = False
        if have_imp:
            imp = g[(g["type"] == "impedance") & g["Re"].notna() & g["Rct"].notna()]
            if len(imp) >= 2:
                key = imp["n_dis"].clip(lower=1)
                r_by_cycle = ((imp["Re"] + imp["Rct"]) * 1000).groupby(key).mean()
                dis["r_mohm"] = np.interp(dis["cycle"], r_by_cycle.index.values, r_by_cycle.values)
                r_measured = True
        if not r_measured:
            # εφεδρική εκτίμηση, δεν είναι μέτρηση
            dis["r_mohm"] = 50.0 + (100.0 - dis["soh"]) * 2.4
        dis["r_measured"] = r_measured

        temp = pd.to_numeric(dis["ambient_temperature"], errors="coerce")
        dis["ambient_temperature"] = temp.fillna(temp.median() if temp.notna().any() else 24.0)

        frames.append(dis[["battery_id", "cycle", "Capacity", "ambient_temperature",
                           "soh", "r_mohm", "r_measured"]])

    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------
# Μοντέλα: fleet (Random Forest) + τοπικό παραμετρικό fit
# ----------------------------------------------------------------------
@st.cache_resource
def train_fleet_model(data, active_battery):
    """Μαθαίνει από τις ΥΠΟΛΟΙΠΕΣ μπαταρίες, ώστε να μη βλέπει την ενεργή."""
    fleet = data[(data["battery_id"] != active_battery) & (data["cycle"] <= 200)]
    if len(fleet) < 50:
        fleet = data
    X = fleet[["cycle", "ambient_temperature"]].values
    y = fleet["Capacity"].values
    model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X, y)
    return model


def fleet_values(rf, cycles, temp):
    X = np.column_stack([cycles, np.full(len(cycles), temp)])
    return rf.predict(X)


def _dexp(k, a, b, c, d):
    return a * np.exp(b * k) + c * np.exp(d * k)


def fit_capacity_curve(k, y):
    """Διπλό εκθετικό fit στην ιστορία. Αν δεν συγκλίνει, πέφτουμε σε ευθεία."""
    k = np.asarray(k, float)
    y = np.asarray(y, float)
    if len(k) >= MIN_POINTS_FIT:
        p0 = [0.3 * y[0], -0.03, 0.7 * y[0], -0.0005]
        bounds = ([0, -0.2, 0, -0.02], [3, 0, 3, 0])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, _ = curve_fit(_dexp, k, y, p0=p0, bounds=bounds, maxfev=3000)
            return lambda x, p=p: _dexp(np.asarray(x, float), *p)
        except (RuntimeError, ValueError):
            pass
    last = slice(-30, None)
    slope, icpt = np.polyfit(k[last], y[last], 1) if len(k) >= 2 else (0.0, y[-1])
    slope = min(slope, 0.0)
    return lambda x: icpt + slope * np.asarray(x, float)


def rul_from_curve(curve, eol):
    idx = np.where(curve <= eol)[0]
    return int(idx[0] + 1) if len(idx) else np.inf


def _quantile(sorted_vals, q):
    return sorted_vals[int(round(q * (len(sorted_vals) - 1)))]


def blend_weight(k, y, rf, temp):
    """Πόσο εμπιστευόμαστε το τοπικό μοντέλο έναντι του fleet; Το κρίνουμε με
    ένα μικρό backtest στους τελευταίους κύκλους της ιστορίας."""
    hold = min(10, len(y) // 4)
    if hold < 3 or len(y) - hold < MIN_POINTS_FIT:
        return 0.6
    f = fit_capacity_curve(k[:-hold], y[:-hold])
    local_err = np.mean(np.abs(f(k[-hold:]) - y[-hold:]))

    cut = k[-hold - 1]
    fl = fleet_values(rf, np.concatenate([[cut], k[-hold:]]), temp)
    fleet_pred = f(np.array([cut]))[0] + (fl[1:] - fl[0])
    fleet_err = np.mean(np.abs(fleet_pred - y[-hold:]))

    a, b = 1 / (local_err + 1e-3), 1 / (fleet_err + 1e-3)
    return float(np.clip(a / (a + b), 0.2, 0.9))


def forecast_future(k, y, temp, rf, horizon=HORIZON, eol=1.4, n_boot=15, seed=7):
    """Πρόβλεψη χωρητικότητας + RUL με διάστημα αβεβαιότητας (bootstrap υπολοίπων)."""
    k = np.asarray(k, float)
    y = np.asarray(y, float)
    cur = k[-1]
    future = cur + np.arange(1, horizon + 1)
    grid = np.concatenate([[cur], future])

    fleet_all = fleet_values(rf, grid, temp)
    fleet_shape = fleet_all[1:] - fleet_all[0]     # πόσο πέφτει το fleet από τώρα και μετά

    # Λίγα δεδομένα (π.χ. μόλις έγινε επαναβαθμονόμηση): μόνο fleet, αγκυρωμένο στην τελευταία μέτρηση
    if len(y) < MIN_POINTS_FIT:
        X = np.column_stack([grid, np.full(len(grid), temp)])
        trees = np.array([t.predict(X) for t in rf.estimators_])
        rel = trees[:, 1:] - trees[:, [0]]
        spread = rel.std(axis=0)
        mid = y[-1] + fleet_shape
        lo, hi = mid - 1.28 * spread, mid + 1.28 * spread
        return dict(cycles=future, mid=mid, lo=lo, hi=hi,
                    rul_p10=rul_from_curve(lo, eol), rul_p50=rul_from_curve(mid, eol),
                    rul_p90=rul_from_curve(hi, eol), w_local=0.0, mode="fleet")

    fit = fit_capacity_curve(k, y)
    w = blend_weight(k, y, rf, temp)
    mid = w * fit(future) + (1 - w) * (fit(np.array([cur]))[0] + fleet_shape)

    curves = [mid]
    if n_boot > 0:
        base = fit(k)
        resid = y - base
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            fb = fit_capacity_curve(k, base + rng.choice(resid, size=len(resid)))
            curves.append(w * fb(future) + (1 - w) * (fb(np.array([cur]))[0] + fleet_shape))

    stack = np.vstack(curves)
    ruls = sorted(rul_from_curve(c, eol) for c in curves)
    return dict(cycles=future, mid=mid,
                lo=np.percentile(stack, 10, axis=0), hi=np.percentile(stack, 90, axis=0),
                rul_p10=_quantile(ruls, 0.1), rul_p50=rul_from_curve(mid, eol),
                rul_p90=_quantile(ruls, 0.9), w_local=w, mode="hybrid")


# ----------------------------------------------------------------------
# Ανίχνευση ανωμαλίας & αποφάσεις του twin
# ----------------------------------------------------------------------
def drop_zscore(q_hist):
    """Πόσο "παράξενη" είναι η τελευταία μεταβολή χωρητικότητας σε σχέση με τις προηγούμενες."""
    d = np.diff(q_hist)
    if len(d) < 8:
        return 0.0, 0.0
    base = d[-16:-1]
    med = np.median(base)
    sigma = max(1.4826 * np.median(np.abs(base - med)), 0.01)
    return (d[-1] - med) / sigma, d[-1]


def pick_c_rate(current, rul, fault_seen):
    if fault_seen:
        return 0.2                      # limp mode, μένει κλειδωμένο
    if rul <= 15:
        wanted = 0.4
    elif rul <= 35:
        wanted = 0.6
    else:
        wanted = 1.0
    if wanted > current and current in RELEASE_RUL and rul < RELEASE_RUL[current]:
        return current                  # υστέρηση, μην αλλάζεις πολιτική σε κάθε κύκλο
    return wanted


def pick_cooling(current, rul, t_cell):
    """Η ψύξη ανάβει από το RUL ή από την πραγματική θερμοκρασία που στέλνει η μπαταρία."""
    if current:
        return not (rul > 45 and t_cell < TEMP_OK)
    return bool(rul <= 35 or t_cell > TEMP_HIGH)


def pick_soc(current, rul):
    if rul <= 15:
        return 80
    if current < 100 and rul <= 25:
        return current
    return 100


def twin_window(cyc, fault_cycle, last_change):
    """Από ποιον κύκλο και μετά μαθαίνει το twin. Μετά από βλάβη ή αλλαγή λειτουργίας του
    BMS η φθορά αλλάζει ρυθμό, οπότε ξεκινάμε ξανά από εκεί, αν υπάρχουν αρκετά σημεία."""
    start = 0
    if fault_cycle is not None and fault_cycle <= cyc:
        start = fault_cycle - 1
    if last_change is not None and last_change <= cyc:
        s2 = last_change - 1
        if cyc - s2 >= MIN_POINTS_FIT:
            start = max(start, s2)
    return start


def _fmt_value(actuator, v):
    if actuator == "cooling":
        return "ON" if v else "OFF"
    if actuator == "soc":
        return f"{v}%"
    return f"{v:.1f}C"


@st.cache_data(show_spinner=False)
def simulate_plant(bat_id, _bat_df, _rf, stress, auto, fault_cycle, eol, op_cmds=()):
    """Το "φυσικό" σύστημα, με αμφίδρομο κανάλι προς το twin.

    Πάνω: κάθε κύκλο βγάζει πακέτο τηλεμετρίας (χωρητικότητα, αντίσταση, θερμοκρασία κυψέλης
    και την κατάσταση των ενεργοποιητών που ΠΡΑΓΜΑΤΙΚΑ εφαρμόστηκαν).
    Κάτω: δέχεται εντολές από το twin ή από τον χειριστή. Κάθε εντολή έχει καθυστέρηση,
    επιβεβαιώνεται (ACK) ή απορρίπτεται από τη διασύνδεση ασφαλείας (REJECTED).
    Οι αποφάσεις σε κάθε κύκλο βασίζονται μόνο σε όσα έχει δει μέχρι τότε το twin."""
    caps = _bat_df["Capacity"].values
    cycles = _bat_df["cycle"].values
    r_base = _bat_df["r_mohm"].values
    amb = float(_bat_df["ambient_temperature"].iloc[0])
    n = len(caps)

    q = np.zeros(n)
    q[0] = caps[0]
    r = r_base.copy()
    t_cell = np.zeros(n)
    c_hist = np.ones(n)
    cool_hist = np.zeros(n, dtype=bool)
    soc_hist = np.full(n, 100)

    act = {"c_rate": 1.0, "cooling": False, "soc": 100}      # τι ισχύει στο φυσικό σύστημα
    target = dict(act)                                        # τι έχει ζητηθεί (μπορεί να είναι σε αναμονή)
    overrides = {}                                            # ενεργοποιητές υπό έλεγχο χειριστή
    pending, commands, events, change_cycles = [], [], [], []
    fault_idx = fault_cycle - 1 if fault_cycle else None
    fault_seen, fault_detected_cycle, eol_cycle = False, None, None

    ops_by_cycle = {}
    for c, a, v in op_cmds:
        ops_by_cycle.setdefault(c, []).append((a, v))

    def send(cyc, source, actuator, value, reason):
        cmd = dict(id=len(commands) + 1, sent=cyc, source=source, actuator=actuator,
                   value=value, reason=reason, status="PENDING", ack_cycle=None)
        commands.append(cmd)
        pending.append(cmd)
        target[actuator] = value

    for i in range(n):
        cyc = i + 1

        # 1. το φυσικό σύστημα παραλαμβάνει εντολές που έφτασαν
        for cmd in [c for c in pending if c["sent"] + COMMAND_DELAY <= cyc]:
            pending.remove(cmd)
            a, v = cmd["actuator"], cmd["value"]
            locked = auto and fault_seen and ((a == "c_rate" and v > 0.2) or
                                              (a == "cooling" and not v) or (a == "soc" and v > 80))
            if locked and cmd["source"] == "operator":
                cmd["status"], cmd["ack_cycle"] = "REJECTED", cyc
                target[a] = act[a]
            else:
                if act[a] != v:
                    change_cycles.append(cyc)
                act[a] = v
                cmd["status"], cmd["ack_cycle"] = "ACK", cyc

        # 2. εντολές χειριστή που στέλνονται αυτόν τον κύκλο
        for a, v in ops_by_cycle.get(cyc, []):
            if v is None:
                overrides.pop(a, None)          # επιστροφή στον αυτόματο έλεγχο
            else:
                overrides[a] = v
                send(cyc, "operator", a, v, "χειροκίνητη εντολή")

        # 3. φυσική: φθορά ανάλογα με την κατάσταση των ενεργοποιητών
        if i > 0:
            dq = caps[i] - caps[i - 1]
            if dq < 0:
                fade = FADE_MULT[act["c_rate"]] * (COOL_MULT if act["cooling"] else 1.0) * SOC_MULT[act["soc"]]
                dq *= stress * fade             # το capacity regeneration (dq>0) μένει ως έχει
            q[i] = q[i - 1] + dq

        faulty = fault_idx is not None and i >= fault_idx
        if faulty:
            r[i] = r_base[i] * FAULT_R_BUMP
        if fault_idx is not None and i == fault_idx:
            q[i] -= FAULT_DROP * q[i]

        heat = HEAT_C2 * act["c_rate"] ** 2 * (COOL_HEAT if act["cooling"] else 1.0)
        t_cell[i] = amb + heat + (FAULT_HEAT if faulty else 0.0)
        c_hist[i], cool_hist[i], soc_hist[i] = act["c_rate"], act["cooling"], act["soc"]

        # 4. το twin εντοπίζει βλάβη από την τηλεμετρία (όχι από flag)
        z, last_drop = drop_zscore(q[: i + 1])
        if not fault_seen and z < -6 and last_drop < -0.08:
            fault_seen, fault_detected_cycle = True, cyc
            if auto:
                for a, v in (("c_rate", 0.2), ("cooling", True), ("soc", 80)):
                    if target[a] != v:
                        send(cyc, "twin", a, v, "βλάβη κυψέλης")
                act_txt = "Εστάλησαν εντολές limp mode: 0.2C, ψύξη ON, όριο SoC 80%."
            else:
                act_txt = "Auto-BMS κλειστό, δεν στάλθηκε καμία εντολή."
            events.append(dict(cycle=cyc, level="CRITICAL", action=act_txt,
                               text=f"Εντοπίστηκε απότομη πτώση χωρητικότητας ({last_drop*1000:.0f} mAh)."))

        # 5. περιοδική απόφαση του twin για όλους τους ενεργοποιητές
        if auto and not fault_seen and cyc >= 20 and cyc % DECISION_EVERY == 0:
            start = twin_window(cyc, None, change_cycles[-1] if change_cycles else None)
            fc = forecast_future(cycles[start:cyc], q[start:cyc], amb, _rf, eol=eol, n_boot=0)
            rul = fc["rul_p50"]
            rul_txt = "άνω των 120" if np.isinf(rul) else str(rul)
            wanted = {"c_rate": pick_c_rate(target["c_rate"], rul, False),
                      "cooling": pick_cooling(target["cooling"], rul, t_cell[i]),
                      "soc": pick_soc(target["soc"], rul)}
            for a, w in wanted.items():
                if a not in overrides and w != target[a]:
                    why = f"RUL ≈ {rul_txt} κύκλοι, T κυψέλης {t_cell[i]:.0f}°C"
                    send(cyc, "twin", a, w, why)

        if eol_cycle is None and q[i] <= eol:
            eol_cycle = cyc
            events.append(dict(cycle=cyc, level="CRITICAL",
                               text=f"Η χωρητικότητα ({q[i]:.3f} Ah) έπεσε κάτω από το όριο EOL.",
                               action="Προγραμματισμός αντικατάστασης μπαταρίας."))

    return dict(q=q, r=r, t_cell=t_cell, c_hist=c_hist, cool_hist=cool_hist, soc_hist=soc_hist,
                commands=commands, events=events, change_cycles=change_cycles,
                eol_cycle=eol_cycle, fault_detected_cycle=fault_detected_cycle)


def run_twin(plant, cycles, temp, cyc, rf, eol, n_boot):
    changes = [c for c in plant["change_cycles"] if c <= cyc]
    start = twin_window(cyc, plant["fault_detected_cycle"], changes[-1] if changes else None)
    fc = forecast_future(cycles[start:cyc], plant["q"][start:cyc], temp, rf, eol=eol, n_boot=n_boot)
    fc["window_start"] = start + 1
    return fc


def sync_error(plant, cycles, temp, cyc, rf, eol):
    """Τι προέβλεπε το twin πριν από SYNC_LAG κύκλους για τον τωρινό κύκλο, και τι μετρήθηκε τελικά."""
    if cyc - SYNC_LAG < 15:
        return None
    f = run_twin(plant, cycles, temp, cyc - SYNC_LAG, rf, eol, n_boot=0)
    return float(plant["q"][cyc - 1] - f["mid"][SYNC_LAG - 1])


def diagnose(cap, eol, rul, fault_active, auto, state):
    c_rate, cooling, soc = state
    if not auto:
        action = "Το auto-BMS είναι κλειστό: το twin παρακολουθεί αλλά δεν στέλνει δικές του εντολές."
    elif c_rate <= 0.2:
        action = "Το BMS είναι σε limp mode (0.2C)."
    elif c_rate < 1.0 or cooling or soc < 100:
        action = (f"Προστασία ενεργή: φόρτιση {c_rate:.1f}C, ψύξη {'ON' if cooling else 'OFF'}, όριο SoC {soc}%.")
    else:
        action = "Το BMS λειτουργεί κανονικά, φόρτιση 1.0C."

    if fault_active:
        return "CRITICAL", "Εντοπίστηκε βλάβη κυψέλης: απότομη πτώση χωρητικότητας και άνοδος αντίστασης.", action
    if cap <= eol:
        return "CRITICAL", f"Τέλος ζωής: η χωρητικότητα ({cap:.3f} Ah) είναι κάτω από το όριο ({eol:.3f} Ah).", action
    if rul <= 15:
        return "CRITICAL", f"Επικείμενη αστοχία: το twin υπολογίζει περίπου {rul} κύκλους ζωής.", action
    if rul <= 35:
        return "WARNING", f"Αυξημένη φθορά: απομένουν περίπου {rul} κύκλοι μέχρι το EOL.", action
    return "OK", "Όλα καλά: οι μετρήσεις και το μοντέλο συμφωνούν.", action


def fmt_rul(fc, cap, eol):
    if cap <= eol:
        return "0", "έχει ήδη περάσει το EOL"
    p10, p50, p90 = fc["rul_p10"], fc["rul_p50"], fc["rul_p90"]
    if np.isinf(p50):
        return f">{HORIZON}", "πέρα από τον ορίζοντα πρόβλεψης"
    hi = f"{p90}" if np.isfinite(p90) else f">{HORIZON}"
    return f"{p50}", f"80% διάστημα: {p10}–{hi}"


def command_table(plant, cyc, last=6):
    rows = []
    for c in plant["commands"]:
        if c["sent"] > cyc:
            continue
        if c["ack_cycle"] is not None and c["ack_cycle"] <= cyc:
            status = f"ACK (κύκλος {c['ack_cycle']})" if c["status"] == "ACK" else f"ΑΠΟΡΡΙΦΘΗΚΕ (κύκλος {c['ack_cycle']})"
        else:
            status = "σε αναμονή"
        rows.append({"Κύκλος": c["sent"], "Πηγή": "twin" if c["source"] == "twin" else "χειριστής",
                     "Ενεργοποιητής": ACT_NAMES[c["actuator"]],
                     "Τιμή": _fmt_value(c["actuator"], c["value"]), "Αιτία": c["reason"], "Κατάσταση": status})
    return pd.DataFrame(rows[::-1][:last])
# ----------------------------------------------------------------------
# Φόρτωση & sidebar
# ----------------------------------------------------------------------
st.title("🔋 Battery Digital Twin με αμφίδρομη επικοινωνία")
st.caption("NASA Li-ion dataset · τηλεμετρία προς το twin · εντολές από το twin (ή τον χειριστή) πίσω στο BMS")

with st.sidebar.expander("Δεδομένα"):
    uploaded = st.file_uploader("Άλλο metadata.csv (προαιρετικό)", type="csv",
                                help="Αν δεν ανεβάσεις κάτι, χρησιμοποιείται το metadata.csv του φακέλου.")

try:
    all_data = load_data(uploaded if uploaded is not None else "metadata.csv")
except FileNotFoundError:
    st.error("Δεν βρήκα το αρχείο `metadata.csv` στον φάκελο της εφαρμογής.")
    st.stop()
except (KeyError, ValueError):
    st.error("Το αρχείο δεν έχει τη μορφή του NASA metadata (χρειάζονται οι στήλες type, battery_id, Capacity, ambient_temperature).")
    st.stop()

valid_batteries = sorted(b for b in all_data["battery_id"].unique()
                         if (all_data["battery_id"] == b).sum() >= 30)
if not valid_batteries:
    st.error("Καμία μπαταρία δεν έχει αρκετούς κύκλους εκφόρτισης (χρειάζονται τουλάχιστον 30).")
    st.stop()

st.sidebar.header("Μπαταρία & όρια")
default_idx = valid_batteries.index("B0005") if "B0005" in valid_batteries else 0
selected_bat = st.sidebar.selectbox("Μπαταρία (Asset ID)", valid_batteries, index=default_idx)

bat_df = all_data[all_data["battery_id"] == selected_bat].reset_index(drop=True)
total_cycles = int(bat_df["cycle"].max())
bat_cycles = bat_df["cycle"].values
bat_temp = float(bat_df["ambient_temperature"].iloc[0])

if st.session_state.get("active_bat") != selected_bat:
    st.session_state.update(active_bat=selected_bat, current_cycle=15, live_mode=False,
                            fault_cycle=None, op_cmds=[])

first_cap = float(bat_df["Capacity"].iloc[0])
eol_mode = st.sidebar.radio("Ορισμός τέλους ζωής (EOL)", ["Ποσοστό της αρχικής χωρητικότητας", "Απόλυτη τιμή (Ah)"],
                            help="Το ποσοστό είναι πιο δίκαιο ανάμεσα σε μπαταρίες που ξεκινούν από διαφορετική χωρητικότητα (π.χ. στους 4 °C).")
if eol_mode.startswith("Ποσοστό"):
    eol_pct = st.sidebar.slider("EOL όταν η χωρητικότητα πέσει στο (%)", 60, 85, 70, 1)
    eol_limit = round(first_cap * eol_pct / 100, 3)
    ref_cap = first_cap          # SoH ως προς την πρώτη μέτρηση
    st.sidebar.caption(f"Όριο για αυτή τη μπαταρία: {eol_limit:.3f} Ah")
else:
    eol_limit = st.sidebar.slider("Όριο EOL (Ah)", 1.00, 1.70, 1.40, 0.05)
    ref_cap = NOMINAL_AH         # SoH ως προς την ονομαστική χωρητικότητα

stress_factor = st.sidebar.slider("Καταπόνηση (οδήγηση / ταχυφόρτιση)", 1.0, 1.5, 1.0, 0.05,
                                  help="Στο 1.0 βλέπουμε τα πραγματικά δεδομένα του NASA. Πάνω από 1.0 η φθορά επιταχύνεται.")

st.sidebar.markdown("---")
st.sidebar.subheader("Έλεγχος BMS")
auto_mitigation = st.sidebar.toggle(
    "Αυτόματος έλεγχος από το twin", value=True,
    help="Το twin αποφασίζει C-rate, ψύξη και όριο SoC και στέλνει εντολές στο BMS. Οι εντολές αλλάζουν τις επόμενες μετρήσεις.")

st.sidebar.markdown("**Εντολή χειριστή → BMS**")
ACTS = {"C-rate φόρτισης": ("c_rate", ["Αυτόματο", 1.0, 0.6, 0.4, 0.2]),
        "Ψύξη": ("cooling", ["Αυτόματο", "Ανοιχτή", "Κλειστή"]),
        "Όριο φόρτισης (SoC %)": ("soc", ["Αυτόματο", 100, 90, 80])}
act_label = st.sidebar.selectbox("Ενεργοποιητής", list(ACTS))
act_key, act_opts = ACTS[act_label]
act_val = st.sidebar.selectbox("Τιμή", act_opts)
o1, o2 = st.sidebar.columns(2)
if o1.button("Αποστολή"):
    value = {"Αυτόματο": None, "Ανοιχτή": True, "Κλειστή": False}.get(act_val, act_val)
    st.session_state.op_cmds.append((st.session_state.current_cycle, act_key, value))
if o2.button("Καθαρισμός"):
    st.session_state.op_cmds = []
if st.session_state.op_cmds:
    st.sidebar.caption("Εντολές χειριστή: " + " · ".join(
        f"κ.{c} {ACT_NAMES[a]} → " + ("αυτόματο" if v is None else _fmt_value(a, v))
        for c, a, v in st.session_state.op_cmds[-4:]))

st.sidebar.markdown("---")
st.sidebar.subheader("Ζωντανή ροή")

c1, c2 = st.sidebar.columns(2)
if c1.button("▶ Έναρξη"):
    st.session_state.live_mode = True
if c2.button("⏸ Παύση"):
    st.session_state.live_mode = False

c3, c4 = st.sidebar.columns(2)
if c3.button("↺ Επαναφορά"):
    st.session_state.update(live_mode=False, current_cycle=15, fault_cycle=None, op_cmds=[])
if c4.button("⚡ Βλάβη"):
    st.session_state.fault_cycle = None if st.session_state.fault_cycle else st.session_state.current_cycle

refresh_s = st.sidebar.selectbox("Ρυθμός ανανέωσης", [0.5, 1.0, 2.0], index=1,
                                 format_func=lambda x: f"κάθε {x} δευτ.")

if not st.session_state.live_mode:
    st.session_state.current_cycle = st.sidebar.slider("Χειροκίνητη επιλογή κύκλου", 10, total_cycles,
                                                       min(st.session_state.current_cycle, total_cycles))

show_truth = st.sidebar.checkbox("Εμφάνιση πραγματικού μέλλοντος", value=True,
                                 help="Για αξιολόγηση: δείχνει τι θα συνέβαινε στην πραγματικότητα, ώστε να συγκρίνουμε με την πρόβλεψη.")

rf_model = train_fleet_model(all_data, selected_bat)


def get_plant(auto):
    return simulate_plant(selected_bat, bat_df, rf_model, stress_factor, auto,
                          st.session_state.fault_cycle, eol_limit, tuple(st.session_state.op_cmds))


tab_live, tab_whatif, tab_fleet, tab_arch = st.tabs(
    ["📡 Live twin", "🧪 Σενάρια & επαλήθευση", "🚗 Στόλος", "🏗️ Αρχιτεκτονική"])

# ----------------------------------------------------------------------
# Tab 1: live
# ----------------------------------------------------------------------
with tab_live:
    @st.fragment(run_every=refresh_s if st.session_state.live_mode else None)
    def live_panel():
        ss = st.session_state
        if ss.live_mode:
            if ss.current_cycle < total_cycles:
                ss.current_cycle += 1
            else:
                ss.live_mode = False
                st.rerun()

        cyc = ss.current_cycle
        plant = get_plant(auto_mitigation)
        q, r, c_hist = plant["q"], plant["r"], plant["c_hist"]
        cap = float(q[cyc - 1])
        soh = cap / ref_cap * 100
        state = (float(c_hist[cyc - 1]), bool(plant["cool_hist"][cyc - 1]), int(plant["soc_hist"][cyc - 1]))
        t_now = float(plant["t_cell"][cyc - 1])
        fault_active = plant["fault_detected_cycle"] is not None and plant["fault_detected_cycle"] <= cyc

        fc = run_twin(plant, bat_cycles, bat_temp, cyc, rf_model, eol_limit, n_boot=15)
        sync = sync_error(plant, bat_cycles, bat_temp, cyc, rf_model, eol_limit)

        # πόσο καλά τα πήγε το twin: σύγκριση με αυτό που πράγματι έγινε μετά
        mae10, rul_err = None, None
        if cyc + 10 <= len(q):
            mae10 = float(np.mean(np.abs(fc["mid"][:10] - q[cyc:cyc + 10])))
        if plant["eol_cycle"] is not None and np.isfinite(fc["rul_p50"]) and cap > eol_limit:
            rul_err = int(fc["rul_p50"] - max(plant["eol_cycle"] - cyc, 0))

        rul_txt, rul_sub = fmt_rul(fc, cap, eol_limit)
        status, msg, action = diagnose(cap, eol_limit, fc["rul_p50"], fault_active, auto_mitigation, state)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Κύκλος", f"{cyc} / {total_cycles}", "ζωντανή ροή" if ss.live_mode else "σε παύση",
                  delta_color="off")
        k2.metric("State of Health", f"{soh:.1f}%", f"{cap:.3f} Ah", delta_color="off",
                  help="Ως προς την πρώτη μέτρηση ή την ονομαστική χωρητικότητα, ανάλογα με τον ορισμό του EOL.")
        k3.metric("RUL (κύκλοι)", rul_txt, rul_sub, delta_color="off")
        r_label = "Re+Rct" if bat_df["r_measured"].iloc[0] else "εκτίμηση"
        k4.metric("Αντίσταση", f"{r[cyc - 1]:.0f} mΩ", f"{r_label} · T κυψέλης {t_now:.0f}°C", delta_color="off")
        k5.metric("Σφάλμα πρόβλεψης (10 κύκλοι)", f"{mae10:.3f} Ah" if mae10 is not None else "—",
                  f"σφάλμα RUL: {rul_err:+d} κύκλοι" if rul_err is not None else "σφάλμα RUL: —",
                  delta_color="off")

        if fc["mode"] == "fleet":
            st.caption("Το twin επαναβαθμονομήθηκε και προς το παρόν στηρίζεται στη γνώση του στόλου.")
        elif fc["window_start"] > 1:
            st.caption(f"Το twin ξαναμαθαίνει από τον κύκλο {fc['window_start']}, γιατί η λειτουργία του BMS άλλαξε "
                       f"και η φθορά έχει νέο ρυθμό. Βάρη: {fc['w_local']*100:.0f}% τοπικό fit, {(1-fc['w_local'])*100:.0f}% στόλος.")
        else:
            st.caption(f"Υβριδικό μοντέλο: {fc['w_local']*100:.0f}% τοπικό fit, {(1-fc['w_local'])*100:.0f}% στόλος "
                       f"(τα βάρη προσαρμόζονται από backtest στους τελευταίους κύκλους).")

        col_a, col_b = st.columns([1.4, 1])
        with col_a:
            {"CRITICAL": st.error, "WARNING": st.warning, "OK": st.success}[status](msg)
        with col_b:
            st.info(f"**BMS:** {action}")

        # γράφημα χωρητικότητας
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bat_cycles[:cyc], y=q[:cyc], mode="lines+markers",
                                 name="Μετρήσεις (τηλεμετρία)", line=dict(color="#00CC96", width=3),
                                 marker=dict(size=4)))
        if show_truth and cyc < len(q):
            fig.add_trace(go.Scatter(x=bat_cycles[cyc - 1:], y=q[cyc - 1:], mode="lines",
                                     name="Πραγματικό μέλλον", line=dict(color="rgba(200,200,200,0.45)", width=2)))
        fig.add_trace(go.Scatter(x=np.concatenate([fc["cycles"], fc["cycles"][::-1]]),
                                 y=np.concatenate([fc["hi"], fc["lo"][::-1]]),
                                 fill="toself", fillcolor="rgba(0,180,216,0.18)",
                                 line=dict(width=0), name="Αβεβαιότητα 80%", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fc["cycles"], y=fc["mid"], mode="lines", name="Πρόβλεψη twin",
                                 line=dict(color="#00B4D8", width=3)))
        for src, color, symbol, label in (("twin", "#FFA15A", "diamond", "Εντολή twin"),
                                          ("operator", "#B388FF", "star", "Εντολή χειριστή")):
            sent = sorted({c["sent"] for c in plant["commands"] if c["source"] == src and c["sent"] <= cyc})
            if sent:
                fig.add_trace(go.Scatter(x=sent, y=[q[c - 1] for c in sent], mode="markers", name=label,
                                         marker=dict(color=color, size=11, symbol=symbol)))
        if ss.fault_cycle and cyc >= ss.fault_cycle:
            fig.add_trace(go.Scatter(x=[ss.fault_cycle], y=[q[ss.fault_cycle - 1]], mode="markers",
                                     name="Βλάβη", marker=dict(color="red", size=14, symbol="x")))
        fig.add_hline(y=eol_limit, line_dash="dot", line_color="#FF4B4B",
                      annotation_text=f"EOL {eol_limit:.2f} Ah")
        fig.update_layout(title=f"Μπαταρία {selected_bat}: μετρήσεις και πρόβλεψη του twin",
                          xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)",
                          yaxis=dict(range=[min(1.0, float(q.min()) - 0.05), 2.1]),
                          template="plotly_dark", height=430, margin=dict(l=20, r=20, t=50, b=20),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig)

        # αμφίδρομο κανάλι
        st.subheader("Αμφίδρομο κανάλι twin ⇄ φυσικό σύστημα")
        up, down = st.columns(2)
        with up:
            st.markdown("**↑ Τηλεμετρία (φυσικό → twin)**")
            packet = pd.DataFrame([{
                "Κύκλος": cyc, "Χωρητικότητα (Ah)": round(cap, 3), "R (mΩ)": round(float(r[cyc - 1])),
                "T κυψέλης (°C)": round(t_now, 1), "C-rate (ACK)": f"{state[0]:.1f}C",
                "Ψύξη (ACK)": "ON" if state[1] else "OFF", "SoC όριο (ACK)": f"{state[2]}%"}])
            st.dataframe(packet, hide_index=True)
            if sync is None:
                st.caption("Συγχρονισμός: χρειάζονται περισσότεροι κύκλοι για έλεγχο.")
            elif abs(sync) <= SYNC_TOL:
                st.success(f"Συγχρονισμός OK: το twin είχε προβλέψει τον τωρινό κύκλο με απόκλιση {sync:+.3f} Ah.")
            else:
                st.warning(f"Αποσυγχρονισμός: απόκλιση {sync:+.3f} Ah. Το twin επαναβαθμονομείται με τα νέα δεδομένα.")
        with down:
            st.markdown("**↓ Εντολές (twin / χειριστής → φυσικό)**")
            cmds = command_table(plant, cyc)
            if len(cmds):
                st.dataframe(cmds, hide_index=True)
            else:
                st.info("Δεν έχουν σταλεί εντολές ακόμα.")

        # δεύτερο γράφημα: ενεργοποιητές & θερμοκρασία
        fig_b = go.Figure()
        fig_b.add_trace(go.Scatter(x=bat_cycles[:cyc], y=c_hist[:cyc], mode="lines", name="C-rate",
                                   line=dict(shape="hv", color="#FFA15A", width=3)))
        fig_b.add_trace(go.Scatter(x=bat_cycles[:cyc], y=plant["t_cell"][:cyc], mode="lines",
                                   name="T κυψέλης (°C)", yaxis="y2", line=dict(color="#EF553B", width=2)))
        fig_b.update_layout(template="plotly_dark", height=230, margin=dict(l=20, r=20, t=20, b=20),
                            yaxis=dict(title="C-rate", range=[0, 1.1]),
                            yaxis2=dict(title="°C", overlaying="y", side="right"),
                            xaxis_title="Κύκλος", legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(fig_b)

        c_log, c_data = st.columns([1.3, 1])
        with c_log:
            st.subheader("Συμβάντα")
            past = [e for e in plant["events"] if e["cycle"] <= cyc][::-1][:8]
            if past:
                for e in past:
                    st.text(f"Κύκλος {e['cycle']:>3} | {e['text']} → {e['action']}")
            else:
                st.info("Κανένα συμβάν ακόμα, το twin παρακολουθεί τη ροή.")
        with c_data:
            st.subheader("Τελευταίες μετρήσεις")
            lo_i = max(cyc - 5, 0)
            recent = pd.DataFrame({
                "Κύκλος": bat_cycles[lo_i:cyc],
                "Χωρητικότητα (Ah)": q[lo_i:cyc].round(3),
                "SoH (%)": (q[lo_i:cyc] / ref_cap * 100).round(1),
                "R (mΩ)": r[lo_i:cyc].round(0),
                "T (°C)": plant["t_cell"][lo_i:cyc].round(1),
                "C-rate": c_hist[lo_i:cyc],
            })
            st.dataframe(recent, hide_index=True)

    live_panel()

# ----------------------------------------------------------------------
# Tab 2: σενάρια και επαλήθευση
# ----------------------------------------------------------------------
with tab_whatif:
    st.subheader("Τι κερδίζουμε από τον έλεγχο του twin;")
    st.caption("Ίδια μπαταρία, ίδιες παράμετροι, δύο σενάρια. Στο σενάριο με twin οι εντολές βασίζονται μόνο σε όσα έχει δει μέχρι κάθε κύκλο. "
               "Οι εντολές χειριστή εφαρμόζονται και στα δύο σενάρια.")

    on = get_plant(True)
    off = get_plant(False)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=bat_cycles, y=off["q"], name="Χωρίς έλεγχο twin", line=dict(color="#EF553B", dash="dash")))
    fig2.add_trace(go.Scatter(x=bat_cycles, y=on["q"], name="Με έλεγχο twin", line=dict(color="#00CC96", width=3)))
    fig2.add_hline(y=eol_limit, line_dash="dot", line_color="#FF4B4B", annotation_text="EOL")
    fig2.update_layout(template="plotly_dark", height=380, xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)",
                       margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig2)

    e_on, e_off = on["eol_cycle"], off["eol_cycle"]
    m1, m2, m3 = st.columns(3)
    m1.metric("EOL χωρίς twin", f"κύκλος {e_off}" if e_off else "δεν φτάνει στο dataset")
    m2.metric("EOL με twin", f"κύκλος {e_on}" if e_on else "δεν φτάνει στο dataset")
    if e_off and e_on:
        m3.metric("Κέρδος", f"{e_on - e_off:+d} κύκλοι")
    elif e_off and not e_on:
        m3.metric("Κέρδος", f"> {total_cycles - e_off} κύκλοι")
    else:
        m3.metric("Κέρδος", "—")
    st.caption("Προσοχή: το κέρδος εξαρτάται από τους πολλαπλασιαστές `FADE_MULT`, `COOL_MULT`, `SOC_MULT` στην αρχή του κώδικα. "
               "Είναι παραδοχές και όχι κάτι που μετρήθηκε στο NASA dataset.")

    st.markdown("---")
    st.subheader("Πόσο σωστά προβλέπει το twin το RUL;")
    st.caption("Σε διάφορους κύκλους κρύβουμε το μέλλον, ζητάμε πρόβλεψη και συγκρίνουμε με το τι έγινε πραγματικά.")

    if st.button("Τρέξε την επαλήθευση"):
        plant = get_plant(auto_mitigation)
        if plant["eol_cycle"] is None:
            st.info("Σε αυτές τις ρυθμίσεις η μπαταρία δεν φτάνει στο EOL μέσα στο dataset, άρα δεν υπάρχει πραγματικό RUL για σύγκριση.")
        else:
            rows = []
            with st.spinner("Υπολογίζω..."):
                for cp in range(30, plant["eol_cycle"], 15):
                    f = run_twin(plant, bat_cycles, bat_temp, cp, rf_model, eol_limit, n_boot=15)
                    true_rul = plant["eol_cycle"] - cp
                    p50 = f["rul_p50"]
                    inside = f["rul_p10"] <= true_rul <= f["rul_p90"]
                    rows.append({"Κύκλος": cp, "Πραγματικό RUL": true_rul,
                                 "Πρόβλεψη RUL": int(p50) if np.isfinite(p50) else f">{HORIZON}",
                                 "Σφάλμα": int(p50 - true_rul) if np.isfinite(p50) else None,
                                 "Εντός 80% διαστήματος": "ναι" if inside else "όχι"})
            res = pd.DataFrame(rows)
            st.dataframe(res, hide_index=True)
            errs = res["Σφάλμα"].dropna().abs()
            if len(errs):
                st.metric("Μέσο απόλυτο σφάλμα RUL", f"{errs.mean():.1f} κύκλοι")

    st.markdown("---")
    st.subheader("Εξαγωγή αποτελεσμάτων")
    cur = get_plant(auto_mitigation)
    telemetry = pd.DataFrame({
        "cycle": bat_cycles,
        "capacity_ah": cur["q"].round(4),
        "soh_pct": (cur["q"] / ref_cap * 100).round(2),
        "resistance_mohm": cur["r"].round(1),
        "cell_temp_c": cur["t_cell"].round(1),
        "c_rate": cur["c_hist"],
        "cooling": cur["cool_hist"],
        "soc_limit_pct": cur["soc_hist"],
    })
    cmd_df = pd.DataFrame(cur["commands"]) if cur["commands"] else pd.DataFrame(
        columns=["id", "sent", "source", "actuator", "value", "reason", "status", "ack_cycle"])
    events_df = pd.DataFrame(cur["events"], columns=["cycle", "level", "text", "action"])
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Τηλεμετρία (CSV)", telemetry.to_csv(index=False).encode("utf-8"),
                       file_name=f"{selected_bat}_telemetry.csv", mime="text/csv")
    d2.download_button("⬇ Εντολές & ACK (CSV)", cmd_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{selected_bat}_commands.csv", mime="text/csv")
    d3.download_button("⬇ Συμβάντα (CSV)", events_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{selected_bat}_events.csv", mime="text/csv")

# ----------------------------------------------------------------------
# Tab 3: στόλος
# ----------------------------------------------------------------------
with tab_fleet:
    st.subheader("Σύγκριση όλων των μπαταριών του dataset")
    st.caption("Πραγματικά δεδομένα (χωρίς προσομοίωση). Το EOL ακολουθεί τη ρύθμιση του sidebar.")

    rows, fig3 = [], go.Figure()
    for bid in valid_batteries:
        b = all_data[all_data["battery_id"] == bid].reset_index(drop=True)
        cap0 = float(b["Capacity"].iloc[0])
        limit = round(cap0 * eol_pct / 100, 3) if eol_mode.startswith("Ποσοστό") else eol_limit
        hit = np.where(b["Capacity"].values <= limit)[0]
        rows.append({
            "Μπαταρία": bid,
            "Θερμοκρασία (°C)": float(b["ambient_temperature"].iloc[0]),
            "Κύκλοι": len(b),
            "Αρχική (Ah)": round(cap0, 3),
            "Τελική (Ah)": round(float(b["Capacity"].iloc[-1]), 3),
            "Κύκλος EOL": int(hit[0] + 1) if len(hit) else "δεν φτάνει",
            "Αύξηση αντίστασης (%)": round((b["r_mohm"].iloc[-1] / b["r_mohm"].iloc[0] - 1) * 100, 1),
        })
        fig3.add_trace(go.Scatter(x=b["cycle"], y=b["Capacity"] / cap0 * 100, mode="lines", name=bid,
                                  line=dict(width=4 if bid == selected_bat else 1.5)))
    fig3.update_layout(template="plotly_dark", height=380, xaxis_title="Κύκλος",
                       yaxis_title="Χωρητικότητα ως % της αρχικής",
                       margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig3)
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Η επιλεγμένη μπαταρία φαίνεται με την πιο χοντρή γραμμή. Οι μπαταρίες σε χαμηλή θερμοκρασία "
               "γερνούν πολύ πιο γρήγορα, γι' αυτό το Random Forest παίρνει ως είσοδο και τη θερμοκρασία.")

# ----------------------------------------------------------------------
# Tab 4: αρχιτεκτονική
# ----------------------------------------------------------------------
with tab_arch:
    st.subheader("Πώς δουλεύει το twin")
    st.markdown("""
**1. Φυσικό σύστημα (`simulate_plant`).** Ξεκινάει από τις πραγματικές μετρήσεις χωρητικότητας του NASA dataset.
Η φθορά του επηρεάζεται από την καταπόνηση και από την κατάσταση τριών ενεργοποιητών: C-rate φόρτισης, ψύξη και όριο SoC.

**2. Κανάλι προς τα πάνω (φυσικό → twin).** Κάθε κύκλο φτάνει πακέτο τηλεμετρίας: χωρητικότητα, αντίσταση (Re+Rct από impedance),
θερμοκρασία κυψέλης και η κατάσταση των ενεργοποιητών *όπως επιβεβαιώθηκε από το σύστημα* (ACK). Το twin δεν υποθέτει ότι μια εντολή εφαρμόστηκε, το διαβάζει πίσω.

**3. Υβριδικό ψηφιακό μοντέλο (`forecast_future`).**
- Τοπικό διπλό εκθετικό fit στην ιστορία της μπαταρίας και Random Forest εκπαιδευμένο στις *άλλες* μπαταρίες.
- Τα βάρη τους προκύπτουν από backtest στους τελευταίους κύκλους.
- Η αβεβαιότητα βγαίνει με bootstrap των υπολοίπων και δίνει διάστημα 80% για χωρητικότητα και RUL.
- Μετά από βλάβη ή αλλαγή λειτουργίας του BMS η φθορά αλλάζει ρυθμό, οπότε το twin ξαναμαθαίνει από εκείνο το σημείο (`twin_window`).

**4. Συγχρονισμός (`sync_error`).** Το twin συγκρίνει τι είχε προβλέψει πριν από 5 κύκλους με αυτό που μετρήθηκε τώρα. Αν η απόκλιση ξεπεράσει το όριο, εμφανίζεται αποσυγχρονισμός.

**5. Κανάλι προς τα κάτω (twin / χειριστής → φυσικό).** Κάθε εντολή έχει id, πηγή, αιτία και καθυστέρηση ενός κύκλου, και καταλήγει σε ACK ή REJECTED.
Το twin αποφασίζει με υστέρηση κάθε 5 κύκλους, με βάση το RUL και την πραγματική θερμοκρασία κυψέλης. Ο χειριστής μπορεί να υπερισχύσει σε έναν ενεργοποιητή και να τον επιστρέψει στον αυτόματο έλεγχο.
Μετά από βλάβη, η διασύνδεση ασφαλείας απορρίπτει εντολές που θα ανέβαζαν ξανά ρεύμα ή SoC.

**Επαλήθευση.** Η καρτέλα "Σενάρια & επαλήθευση" συγκρίνει με/χωρίς έλεγχο και μετράει πόσο κοντά ήταν η πρόβλεψη RUL στο πραγματικό.

**Περιορισμοί (να τους αναφέρεις στην εργασία).**
- Οι επιδράσεις του C-rate, της ψύξης και του SoC στη φθορά (`FADE_MULT`, `COOL_MULT`, `SOC_MULT`) και το θερμικό μοντέλο είναι παραδοχές, γιατί το NASA dataset έχει σταθερό ρεύμα φόρτισης και δεν περιέχει τέτοιες εντολές.
- Η βλάβη κυψέλης είναι συνθετική: απότομη πτώση 12%, άνοδος αντίστασης 30% και +10 °C.
- Η αντίσταση είναι Re+Rct από impedance (EIS), δεν είναι η DC εσωτερική αντίσταση του BMS.
""")
