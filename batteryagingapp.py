import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import datetime

# --- ΡΥΘΜΙΣΗ ΣΕΛΙΔΑΣ ---
st.set_page_config(
    page_title="EV Battery Digital Twin",
    page_icon="🔋",
    layout="wide"
)

# --- 1. ΦΟΡΤΩΣΗ & ΠΡΟΕΠΕΞΕΡΓΑΣΙΑ ΔΕΔΟΜΕΝΩΝ NASA ---
@st.cache_data
def load_nasa_data(file_path="metadata.csv"):
    df = pd.read_csv(file_path)
    
    # Κρατάμε τους κύκλους αποφόρτισης (discharge) όπου μετριέται η χωρητικότητα
    discharge_df = df[df["type"].astype(str).str.lower() == "discharge"].copy()
    discharge_df["Capacity"] = pd.to_numeric(discharge_df["Capacity"], errors="coerce")
    discharge_df = discharge_df.dropna(subset=["Capacity"])
    
    clean_list = []
    for bat_id, group in discharge_df.groupby("battery_id"):
        temp = group.reset_index(drop=True).copy()
        temp["cycle"] = np.arange(1, len(temp) + 1)
        
        # Υπολογισμός State of Health (SoH %) και ρυθμού πτώσης χωρητικότητας
        initial_cap = max(temp["Capacity"].iloc[0], 2.0)
        temp["soh"] = (temp["Capacity"] / initial_cap) * 100
        temp["drop_rate"] = temp["Capacity"].diff().fillna(0)
        
        # Φυσική εκτίμηση αύξησης εσωτερικής αντίστασης (mOhm)
        temp["est_resistance_mohm"] = 50.0 + (100.0 - temp["soh"]) * 2.4
        clean_list.append(temp)
        
    return pd.concat(clean_list, ignore_index=True)


# --- 2. ΕΚΠΑΙΔΕΥΣΗ ΜΟΝΤΕΛΟΥ MACHINE LEARNING (FLEET LEARNING) ---
@st.cache_resource
def train_ml_model(data, active_battery):
    # Εκπαίδευση Random Forest στις υπόλοιπες μπαταρίες του στόλου της NASA
    other_batteries = data[(data["battery_id"] != active_battery) & (data["cycle"] <= 200)]
    if len(other_batteries) < 50:
        other_batteries = data.copy()
        
    features = other_batteries[["cycle", "ambient_temperature"]].fillna(24)
    target = other_batteries["Capacity"]
    
    model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(features, target)
    return model


# --- 3. ΥΠΟΛΟΓΙΣΜΟΣ ΠΡΟΒΛΕΨΕΩΝ RUL & CLOSED-LOOP ---
def predict_degradation(history_df, rf_model, max_cycles, stress_factor=1.0, fault_injected=False, auto_bms_control=True):
    current_cycle = int(history_df["cycle"].iloc[-1])
    last_cap = float(history_df["Capacity"].iloc[-1])
    amb_temp = float(history_df["ambient_temperature"].iloc[-1]) if "ambient_temperature" in history_df.columns else 24.0
    
    if fault_injected:
        last_cap = last_cap * 0.88

    future_cycles = np.arange(current_cycle + 1, max_cycles + 60)
    
    # Online προσαρμογή στην τρέχουσα μπαταρία (Ridge Regression)
    local_reg = Ridge(alpha=1.0)
    local_reg.fit(history_df[["cycle"]].values, history_df["Capacity"].values)
    local_pred = local_reg.predict(future_cycles.reshape(-1, 1))
    
    # Σφάλμα επικύρωσης πάνω στα μέχρι τώρα δεδομένα (RMSE & MAE)
    train_pred = local_reg.predict(history_df[["cycle"]].values)
    rmse = np.sqrt(mean_squared_error(history_df["Capacity"].values, train_pred))
    mae = mean_absolute_error(history_df["Capacity"].values, train_pred)
    
    # Πρόβλεψη από το Fleet Random Forest
    future_X = pd.DataFrame({"cycle": future_cycles, "ambient_temperature": amb_temp})
    fleet_pred = rf_model.predict(future_X)
    
    # Υβριδική πρόβλεψη (65% τοπική προσαρμογή + 35% γνώση στόλου)
    combined_pred = 0.65 * local_pred + 0.35 * fleet_pred
    aligned_pred = combined_pred + (last_cap - combined_pred[0])
    uncontrolled_pred = last_cap - (last_cap - aligned_pred) * stress_factor
    
    # Closed-Loop προστασία BMS: μείωση ρυθμού φθοράς κατά 25% όταν ενεργοποιείται
    if auto_bms_control:
        controlled_pred = last_cap - (last_cap - uncontrolled_pred) * 0.75
    else:
        controlled_pred = uncontrolled_pred
        
    return future_cycles, uncontrolled_pred, controlled_pred, last_cap, rmse, mae


# --- 4. ΔΙΑΓΝΩΣΤΙΚΑ ΒΛΑΒΩΝ & ΕΙΔΟΠΟΙΗΣΕΙΣ (ALERTS) ---
def check_alerts(current_cap, eol_limit, rul, drop_rate, fault_injected, auto_mitigation):
    if fault_injected:
        action = "BMS ACTUATION: Απομόνωση συστοιχίας & περιορισμός ισχύος (Limp Mode)." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "CRITICAL", "🛑 CRITICAL FAULT: Ανιχνεύθηκε απότομη πτώση τάσης / βλάβη κυψέλης!", action
        
    if current_cap <= eol_limit:
        action = "BMS ACTUATION: Κλείδωμα ταχυφόρτισης DC & ειδοποίηση αντικατάστασης." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "CRITICAL", f"🛑 END OF LIFE (EOL): Η χωρητικότητα ({current_cap:.3f} Ah) έπεσε κάτω από το όριο ({eol_limit} Ah).", action
        
    if isinstance(rul, int) and rul <= 15:
        action = "BMS ACTUATION: Μείωση ρεύματος φόρτισης από 1.0C σε 0.4C." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "CRITICAL", f"🚨 IMMINENT FAILURE: Το ML μοντέλο προβλέπει αστοχία σε {rul} κύκλους.", action
        
    if isinstance(rul, int) and rul <= 35:
        action = "BMS ACTUATION: Ενεργοποίηση Eco-Charging (0.6C) & ενίσχυση ψύξης." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "WARNING", f"⚠️ DEGRADATION ALERT: Αυξημένη γήρανση — απομένουν {rul} κύκλοι μέχρι το EOL.", action
        
    if drop_rate < -0.015:
        action = "BMS ACTUATION: Ενεργοποίηση Active Cell Balancing." if auto_mitigation else "MANUAL MODE: Καμία αυτόματη επέμβαση."
        return "WARNING", f"⚠️ ANOMALY DETECTED: Απότομη απώλεια χωρητικότητας ({drop_rate*1000:.1f} mAh στον τελευταίο κύκλο).", action
        
    return "OK", "✅ SYSTEM NOMINAL: Η μπαταρία λειτουργεί εντός φυσιολογικών ορίων.", "BMS STANDBY: Κανονική φόρτιση (1.0C)."


# --- ΚΥΡΙΩΣ ΔΙΕΠΑΦΗ (UI) ---
st.title("🔋 EV Battery Data-Driven Digital Twin")
st.caption("Real-time προσομοίωση γήρανσης μπαταριών Li-ion, πρόβλεψη SoH/RUL με Machine Learning & ειδοποιήσεις βλαβών (NASA Dataset)")

try:
    all_data = load_nasa_data("metadata.csv")
except FileNotFoundError:
    st.error("Δεν βρέθηκε το αρχείο `metadata.csv` στο repository.")
    st.stop()

valid_batteries = sorted([b for b in all_data["battery_id"].unique() if len(all_data[all_data["battery_id"] == b]) >= 30])

# --- SIDEBAR: ΕΛΕΓΧΟΣ ΠΡΟΣΟΜΟΙΩΣΗΣ ---
st.sidebar.header("⚙️ Ρυθμίσεις Μπαταρίας EV")
default_idx = valid_batteries.index("B0005") if "B0005" in valid_batteries else 0
selected_bat = st.sidebar.selectbox("Επιλογή Μπαταρίας (Asset ID)", valid_batteries, index=default_idx)

bat_df = all_data[all_data["battery_id"] == selected_bat].reset_index(drop=True)
total_cycles = int(bat_df["cycle"].max())

eol_limit = st.sidebar.slider("Όριο End-of-Life / EOL (Ah)", 1.20, 1.60, 1.40, 0.05)
stress_factor = st.sidebar.slider("EV Fast-Charging Stress", 1.0, 1.5, 1.0, 0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("🔄 Closed-Loop Control")
auto_mitigation = st.sidebar.toggle("Αυτόματη Προστασία BMS", value=True,
                                    help="Περιορίζει αυτόματα το ρεύμα φόρτισης όταν ανιχνευθεί κίνδυνος γήρανσης.")

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Real-Time Data Replay")

if "current_cycle" not in st.session_state or st.session_state.get("active_bat") != selected_bat:
    st.session_state.current_cycle = 15
    st.session_state.active_bat = selected_bat
    st.session_state.live_mode = False
    st.session_state.fault_injected = False
    st.session_state.event_log = []

c1, c2 = st.sidebar.columns(2)
if c1.button("▶️ Start Live", use_container_width=True):
    st.session_state.live_mode = True
if c2.button("⏸️ Pause", use_container_width=True):
    st.session_state.live_mode = False

c3, c4 = st.sidebar.columns(2)
if c3.button("🔄 Reset", use_container_width=True):
    st.session_state.live_mode = False
    st.session_state.current_cycle = 15
    st.session_state.fault_injected = False
    st.session_state.event_log = []

if c4.button("⚡ Test Βλάβης", use_container_width=True):
    st.session_state.fault_injected = not st.session_state.fault_injected

refresh_rate = st.sidebar.selectbox("Ταχύτητα Replay", [0.5, 1.0, 2.0], index=0, format_func=lambda x: f"Κάθε {x} δευτ.")

if not st.session_state.live_mode:
    st.session_state.current_cycle = st.sidebar.slider("Χειροκίνητος Κύκλος", 10, total_cycles, st.session_state.current_cycle)

rf_model = train_ml_model(all_data, selected_bat)

# --- LIVE PANEL (ΑΝΑΝΕΩΝΕΤΑΙ ΣΕ ΠΡΑΓΜΑΤΙΚΟ ΧΡΟΝΟ) ---
run_interval = refresh_rate if st.session_state.live_mode else None

@st.fragment(run_every=run_interval)
def live_dashboard():
    if st.session_state.live_mode:
        if st.session_state.current_cycle < total_cycles:
            st.session_state.current_cycle += 1
        else:
            st.session_state.live_mode = False

    cyc = st.session_state.current_cycle
    history_df = bat_df[bat_df["cycle"] <= cyc]
    
    future_cycles, pred_uncontrolled, pred_controlled, actual_cap, rmse, mae = predict_degradation(
        history_df, rf_model, total_cycles, stress_factor, st.session_state.fault_injected, auto_mitigation
    )
    
    initial_cap = max(bat_df["Capacity"].iloc[0], 2.0)
    soh = (actual_cap / initial_cap) * 100
    est_range_km = int(420 * (soh / 100))
    est_resistance = 50.0 + (100.0 - soh) * 2.4
    drop_rate = float(history_df["drop_rate"].iloc[-1])
    
    eol_uncontrolled = np.where(pred_uncontrolled <= eol_limit)[0]
    rul_base = 0 if actual_cap <= eol_limit else (int(eol_uncontrolled[0] + 1) if len(eol_uncontrolled) > 0 else "> 60")
    
    eol_controlled = np.where(pred_controlled <= eol_limit)[0]
    rul_saved = 0 if actual_cap <= eol_limit else (int(eol_controlled[0] + 1) if len(eol_controlled) > 0 else "> 60")

    status, alert_msg, bms_action = check_alerts(
        actual_cap, eol_limit, rul_base, drop_rate, st.session_state.fault_injected, auto_mitigation
    )

    if status in ["WARNING", "CRITICAL"]:
        ts = datetime.now().strftime("%H:%M:%S")
        entry = f"[{ts}] Κύκλος {cyc}: {alert_msg}"
        if not st.session_state.event_log or st.session_state.event_log[0] != entry:
            st.session_state.event_log.insert(0, entry)
            st.session_state.event_log = st.session_state.event_log[:8]

    # --- LIVE METRICS (KPIs) ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Τρέχων Κύκλος", f"{cyc} / {total_cycles}", "🟢 LIVE" if st.session_state.live_mode else "⏸️ PAUSED")
    k2.metric("State of Health (SoH)", f"{soh:.1f}%", f"{actual_cap:.3f} Ah")
    
    rul_display = rul_saved if (auto_mitigation and status != "OK") else rul_base
    rul_delta = f"+{rul_saved - rul_base} κύκλοι με BMS" if (isinstance(rul_base, int) and isinstance(rul_saved, int) and auto_mitigation and status != "OK") else f"Όριο: {eol_limit} Ah"
    k3.metric("Εκτιμώμενο RUL", f"{rul_display} κύκλοι", rul_delta)
    
    k4.metric("Εσωτ. Αντίσταση (R_int)", f"{est_resistance:.1f} mΩ", f"Αυτονομία: {est_range_km} km")
    k5.metric("Σφάλμα ML (RMSE)", f"{rmse:.4f} Ah", f"MAE: {mae:.4f} Ah")

    # --- ALERTS & BMS FEEDBACK ---
    col_alert, col_act = st.columns([1.4, 1])
    with col_alert:
        if status == "CRITICAL":
            st.error(alert_msg)
        elif status == "WARNING":
            st.warning(alert_msg)
        else:
            st.success(alert_msg)
            
    with col_act:
        st.info(f"🔄 **BMS Feedback:** {bms_action}")

    # --- ΓΡΑΦΗΜΑ ΠΡΑΓΜΑΤΙΚΗΣ VS ΠΡΟΒΛΕΠΟΜΕΝΗΣ ΧΩΡΗΤΙΚΟΤΗΤΑΣ ---
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=history_df["cycle"], y=history_df["Capacity"],
        mode="lines+markers", name="Πραγματική Χωρητικότητα (Live Telemetry)",
        line=dict(color="#00CC96", width=3), marker=dict(size=5)
    ))

    if st.session_state.fault_injected:
        fig.add_trace(go.Scatter(
            x=[cyc], y=[actual_cap], mode="markers", name="Σημείο Βλάβης",
            marker=dict(color="red", size=14, symbol="x")
        ))

    fig.add_trace(go.Scatter(
        x=future_cycles, y=pred_uncontrolled,
        mode="lines", name="Πρόβλεψη ML (Baseline)",
        line=dict(color="#EF553B", width=2.5, dash="dash")
    ))

    if auto_mitigation and status != "OK":
        fig.add_trace(go.Scatter(
            x=future_cycles, y=pred_controlled,
            mode="lines", name="Πρόβλεψη με Προστασία BMS",
            line=dict(color="#00B4D8", width=3)
        ))

    fig.add_hline(y=eol_limit, line_dash="dot", line_color="#FF4B4B",
                  annotation_text=f"Όριο End-of-Life ({eol_limit} Ah)")

    fig.update_layout(
        title=f"Ψηφιακό Δίδυμο Μπαταρίας {selected_bat} — Πραγματική vs Προβλεπόμενη Χωρητικότητα",
        xaxis_title="Κύκλοι Λειτουργίας",
        yaxis_title="Χωρητικότητα (Ah)",
        yaxis=dict(range=[1.0, 2.1]),
        template="plotly_dark",
        height=430,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    # --- EVENT LOG & DATA TABLE ---
    c_log, c_data = st.columns([1.3, 1])
    with c_log:
        st.subheader("📋 Ιστορικό Ειδοποιήσεων (Event Log)")
        if st.session_state.event_log:
            for item in st.session_state.event_log:
                st.text(item)
        else:
            st.info("Δεν έχουν καταγραφεί προειδοποιήσεις ή βλάβες.")

    with c_data:
        st.subheader("📊 Τελευταίες Μετρήσεις Τηλεμετρίας")
        recent = history_df[["cycle", "Capacity", "soh", "est_resistance_mohm"]].tail(5).copy()
        recent.columns = ["Κύκλος", "Χωρητικότητα (Ah)", "SoH (%)", "R_int (mΩ)"]
        st.dataframe(recent, use_container_width=True, hide_index=True)

live_dashboard()
