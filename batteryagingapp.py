import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from datetime import datetime

# --- ΡΥΘΜΙΣΗ ΣΕΛΙΔΑΣ ---
st.set_page_config(
    page_title="EV Battery Digital Twin",
    page_icon="🔋",
    layout="wide"
)

# --- 1. ΦΟΡΤΩΣΗ & ΚΑΘΑΡΙΣΜΟΣ ΔΕΔΟΜΕΝΩΝ NASA ---
@st.cache_data
def load_data(file_path="metadata.csv"):
    df = pd.read_csv(file_path)
    
    # Κρατάμε μόνο τους κύκλους αποφόρτισης (εκεί μετριέται η πραγματική χωρητικότητα)
    discharge_df = df[df["type"].astype(str).str.lower() == "discharge"].copy()
    discharge_df["Capacity"] = pd.to_numeric(discharge_df["Capacity"], errors="coerce")
    discharge_df = discharge_df.dropna(subset=["Capacity"])
    
    # Φτιάχνουμε αρίθμηση κύκλων και υπολογίζουμε το SoH ανά μπαταρία
    clean_list = []
    for bat_id, group in discharge_df.groupby("battery_id"):
        temp = group.reset_index(drop=True).copy()
        temp["cycle"] = np.arange(1, len(temp) + 1)
        
        # Αρχική ονομαστική χωρητικότητα (περίπου 2.0 Ah για τις μπαταρίες 18650 της NASA)
        initial_cap = max(temp["Capacity"].iloc[0], 2.0)
        temp["soh"] = (temp["Capacity"] / initial_cap) * 100
        temp["drop_rate"] = temp["Capacity"].diff().fillna(0)
        clean_list.append(temp)
        
    return pd.concat(clean_list, ignore_index=True)


# --- 2. ΕΚΠΑΙΔΕΥΣΗ ΜΟΝΤΕΛΟΥ MACHINE LEARNING ---
@st.cache_resource
def train_ml_model(data, active_battery):
    # Εκπαιδεύουμε ένα Random Forest σε όλες τις ΑΛΛΕΣ μπαταρίες του dataset
    other_batteries = data[(data["battery_id"] != active_battery) & (data["cycle"] <= 200)]
    if len(other_batteries) < 50:
        other_batteries = data.copy()
        
    features = other_batteries[["cycle", "ambient_temperature"]].fillna(24)
    target = other_batteries["Capacity"]
    
    model = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(features, target)
    return model


# --- 3. ΠΡΟΒΛΕΨΗ ΖΩΗΣ ΜΠΑΤΑΡΙΑΣ (RUL) ---
def predict_battery_life(history_df, rf_model, max_cycles, stress_factor=1.0, fault_injected=False):
    current_cycle = int(history_df["cycle"].iloc[-1])
    last_cap = float(history_df["Capacity"].iloc[-1])
    amb_temp = float(history_df["ambient_temperature"].iloc[-1]) if "ambient_temperature" in history_df.columns else 24.0
    
    # Αν προκαλέσαμε τεχνητή βλάβη (stress spike), ρίχνουμε απότομα την τρέχουσα χωρητικότητα
    if fault_injected:
        last_cap = last_cap * 0.88

    # Προβλέπουμε τους επόμενους 60 κύκλους
    future_cycles = np.arange(current_cycle + 1, max_cycles + 60)
    
    # Τοπική γραμμική προσαρμογή στην πορεία της συγκεκριμένης μπαταρίας
    local_reg = Ridge(alpha=1.0)
    local_reg.fit(history_df[["cycle"]].values, history_df["Capacity"].values)
    local_pred = local_reg.predict(future_cycles.reshape(-1, 1))
    
    # Γενική πρόβλεψη από το Random Forest του στόλου
    future_X = pd.DataFrame({"cycle": future_cycles, "ambient_temperature": amb_temp})
    fleet_pred = rf_model.predict(future_X)
    
    # Συνδυασμός των δύο (υβριδική πρόβλεψη)
    combined_pred = 0.65 * local_pred + 0.35 * fleet_pred
    
    # Ευθυγράμμιση με το τελευταίο σημείο τηλεμετρίας και εφαρμογή του stress factor
    aligned_pred = combined_pred + (last_cap - combined_pred[0])
    final_pred = last_cap - (last_cap - aligned_pred) * stress_factor
    
    return future_cycles, final_pred, last_cap


# --- 4. ΕΛΕΓΧΟΣ ΥΓΕΙΑΣ & ΕΝΤΟΠΙΣΜΟΣ ΒΛΑΒΩΝ ---
def check_battery_health(current_cap, eol_limit, rul, drop_rate, fault_injected):
    if fault_injected:
        return "CRITICAL", "🛑 ΑΝΙΧΝΕΥΘΗΚΕ ΑΠΟΤΟΜΗ ΒΛΑΒΗ ΚΥΨΕΛΗΣ! Εσωτερικό βραχυκύκλωμα / πτώση τάσης. Ακινητοποιήστε το όχημα."
    if current_cap <= eol_limit:
        return "CRITICAL", f"🛑 END OF LIFE (EOL): Η χωρητικότητα ({current_cap:.3f} Ah) έπεσε κάτω από το όριο ασφαλείας ({eol_limit} Ah). Απαιτείται αντικατάσταση μπαταρίας!"
    if isinstance(rul, int) and rul <= 15:
        return "CRITICAL", f"🚨 ΕΠΙΚΕΙΜΕΝΗ ΑΣΤΟΧΙΑ: Το ML μοντέλο προβλέπει βλάβη σε μόλις {rul} κύκλους. Προγραμματίστε άμεσα service."
    if isinstance(rul, int) and rul <= 35:
        return "WARNING", f"⚠️ ΑΥΞΗΜΕΝΗ ΦΘΟΡΑ: Απομένουν περίπου {rul} κύκλοι ζωής. Περιορίστε την ταχυφόρτιση (DC Fast Charging)."
    if drop_rate < -0.015:
        return "WARNING", f"⚠️ ΑΝΩΜΑΛΙΑ ΡΥΘΜΟΥ ΠΤΩΣΗΣ: Απότομη απώλεια χωρητικότητας ({drop_rate*1000:.1f} mAh στον τελευταίο κύκλο)."
    
    return "OK", "✅ ΚΑΤΑΣΤΑΣΗ ΦΥΣΙΟΛΟΓΙΚΗ: Όλες οι παράμετροι του BMS λειτουργούν εντός ορίων."


# --- ΚΥΡΙΩΣ ΕΦΑΡΜΟΓΗ ---
st.title("🔋 EV Battery Live Digital Twin")
st.caption("Real-time προσομοίωση τηλεμετρίας μπαταρίας ηλεκτρικού οχήματος & πρόβλεψη βλαβών (NASA Dataset)")

try:
    all_data = load_data("metadata.csv")
except FileNotFoundError:
    st.error("Δεν βρέθηκε το αρχείο `metadata.csv`. Βεβαιώσου ότι υπάρχει στον ίδιο φάκελο με τον κώδικα.")
    st.stop()

# Κρατάμε μπαταρίες που έχουν αρκετούς κύκλους για ωραία προσομοίωση
valid_batteries = sorted([b for b in all_data["battery_id"].unique() if len(all_data[all_data["battery_id"] == b]) >= 30])

# --- ΠΛΑΪΝΟ ΜΕΝΟΥ ΕΛΕΓΧΟΥ (SIDEBAR) ---
st.sidebar.header("⚙️ Ρυθμίσεις Οχήματος (EV)")
default_idx = valid_batteries.index("B0005") if "B0005" in valid_batteries else 0
selected_bat = st.sidebar.selectbox("Μπαταρία EV (Asset ID)", valid_batteries, index=default_idx)

bat_df = all_data[all_data["battery_id"] == selected_bat].reset_index(drop=True)
total_cycles = int(bat_df["cycle"].max())

eol_limit = st.sidebar.slider("Όριο Αντικατάστασης EOL (Ah)", 1.20, 1.60, 1.40, 0.05)
stress_factor = st.sidebar.slider("Καταπόνηση Ταχυφόρτισης (Stress)", 1.0, 1.5, 1.0, 0.05)

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Έλεγχος Live Ροής")

# Αρχικοποίηση μνήμης (Session State)
if "current_cycle" not in st.session_state or st.session_state.get("active_bat") != selected_bat:
    st.session_state.current_cycle = 15
    st.session_state.active_bat = selected_bat
    st.session_state.live_mode = False
    st.session_state.fault_injected = False
    st.session_state.event_log = []

col1, col2 = st.sidebar.columns(2)
if col1.button("▶️ Start Live", use_container_width=True):
    st.session_state.live_mode = True
if col2.button("⏸️ Pause", use_container_width=True):
    st.session_state.live_mode = False

col3, col4 = st.sidebar.columns(2)
if col3.button("🔄 Reset", use_container_width=True):
    st.session_state.live_mode = False
    st.session_state.current_cycle = 15
    st.session_state.fault_injected = False
    st.session_state.event_log = []

if col4.button("⚡ Test Βλάβης", use_container_width=True, help="Προκαλεί τεχνητή βλάβη για δοκιμή των alerts"):
    st.session_state.fault_injected = not st.session_state.fault_injected

refresh_rate = st.sidebar.selectbox("Ταχύτητα Ανανέωσης", [0.5, 1.0, 2.0], index=0, format_func=lambda x: f"Κάθε {x} δευτ.")

if not st.session_state.live_mode:
    st.session_state.current_cycle = st.sidebar.slider("Χειροκίνητος Κύκλος", 10, total_cycles, st.session_state.current_cycle)

# Εκπαίδευση του ML μοντέλου μία φορά στο παρασκήνιο
rf_model = train_ml_model(all_data, selected_bat)

# --- LIVE ΤΜΗΜΑ ΤΟΥ DASHBOARD (ΑΝΑΝΕΩΝΕΤΑΙ ΧΩΡΙΣ ΝΑ ΤΡΕΜΟΠΑΙΖΕΙ Η ΣΕΛΙΔΑ) ---
run_interval = refresh_rate if st.session_state.live_mode else None

@st.fragment(run_every=run_interval)
def live_digital_twin_panel():
    # Αν είμαστε σε Live Mode, προχωράμε στον επόμενο κύκλο
    if st.session_state.live_mode:
        if st.session_state.current_cycle < total_cycles:
            st.session_state.current_cycle += 1
        else:
            st.session_state.live_mode = False

    cyc = st.session_state.current_cycle
    history_df = bat_df[bat_df["cycle"] <= cyc]
    
    # Τρέχουμε την πρόβλεψη ML
    future_cycles, pred_cap, actual_cap = predict_battery_life(
        history_df, rf_model, total_cycles, stress_factor, st.session_state.fault_injected
    )
    
    # Υπολογισμός δεικτών
    initial_cap = max(bat_df["Capacity"].iloc[0], 2.0)
    soh = (actual_cap / initial_cap) * 100
    est_range_km = int(420 * (soh / 100))  # Υποθετική αυτονομία 420 km καινούργιου EV
    drop_rate = float(history_df["drop_rate"].iloc[-1])
    amb_temp = float(history_df["ambient_temperature"].iloc[-1]) if "ambient_temperature" in history_df.columns else 24.0
    
    # Πότε πέφτει κάτω από το όριο EOL;
    below_eol = np.where(pred_cap <= eol_limit)[0]
    if actual_cap <= eol_limit:
        rul = 0
    elif len(below_eol) > 0:
        rul = int(below_eol[0] + 1)
    else:
        rul = "> 60"

    # Έλεγχος για ειδοποιήσεις
    status, alert_msg = check_battery_health(actual_cap, eol_limit, rul, drop_rate, st.session_state.fault_injected)

    # Καταγραφή στο Live Event Log αν υπάρχει προειδοποίηση ή βλάβη
    if status in ["WARNING", "CRITICAL"]:
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] Κύκλος {cyc}: {alert_msg}"
        if not st.session_state.event_log or st.session_state.event_log[0] != log_entry:
            st.session_state.event_log.insert(0, log_entry)
            st.session_state.event_log = st.session_state.event_log[:8]  # Κρατάμε τα 8 πιο πρόσφατα

    # --- ΕΜΦΑΝΙΣΗ KPIs ---
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Κύκλος Λειτουργίας", f"{cyc} / {total_cycles}", "🟢 LIVE" if st.session_state.live_mode else "⏸️ PAUSED")
    m2.metric("State of Health (SoH)", f"{soh:.1f}%", f"{actual_cap:.3f} Ah")
    m3.metric("Υπολειπόμενη Ζωή (RUL)", f"{rul} κύκλοι", f"Όριο: {eol_limit} Ah")
    m4.metric("Εκτιμώμενη Αυτονομία", f"{est_range_km} km", f"{est_range_km - 420} km από αρχική")
    m5.metric("Θερμοκρασία Περιβ.", f"{amb_temp:.1f} °C", f"{drop_rate*1000:.1f} mAh/κύκλο")

    # --- BANNER ΕΙΔΟΠΟΙΗΣΗΣ ---
    if status == "CRITICAL":
        st.error(alert_msg)
    elif status == "WARNING":
        st.warning(alert_msg)
    else:
        st.success(alert_msg)

    # --- ΓΡΑΦΗΜΑ DIGITAL TWIN ---
    fig = go.Figure()

    # Πραγματική καμπύλη μέχρι τώρα
    fig.add_trace(go.Scatter(
        x=history_df["cycle"],
        y=history_df["Capacity"],
        mode="lines+markers",
        name="Live Τηλεμετρία (Πραγματική)",
        line=dict(color="#00CC96", width=3),
        marker=dict(size=5)
    ))

    # Αν προκλήθηκε τεχνητή βλάβη, δείχνουμε το σημείο πτώσης
    if st.session_state.fault_injected:
        fig.add_trace(go.Scatter(
            x=[cyc], y=[actual_cap],
            mode="markers", name="Σημείο Βλάβης (Fault)",
            marker=dict(color="red", size=14, symbol="x")
        ))

    # Πρόβλεψη ML
    fig.add_trace(go.Scatter(
        x=future_cycles,
        y=pred_cap,
        mode="lines",
        name="Πρόβλεψη ML (RUL)",
        line=dict(color="#EF553B", width=3, dash="dash")
    ))

    # Γραμμή ορίου EOL
    fig.add_hline(
        y=eol_limit,
        line_dash="dot",
        line_color="#FF4B4B",
        annotation_text=f"Όριο Βλάβης EOL ({eol_limit} Ah)"
    )

    fig.update_layout(
        title=f"Ψηφιακό Δίδυμο Μπαταρίας {selected_bat} — Live Παρακολούθηση & Πρόβλεψη",
        xaxis_title="Κύκλοι Φόρτισης / Αποφόρτισης",
        yaxis_title="Χωρητικότητα (Ah)",
        yaxis=dict(range=[1.0, 2.1]),
        template="plotly_dark",
        height=430,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    # --- ΚΑΤΩ ΜΕΡΟΣ: EVENT LOG & ΤΕΛΕΥΤΑΙΕΣ ΜΕΤΡΗΣΕΙΣ ---
    col_left, col_right = st.columns([1.2, 1])
    
    with col_left:
        st.subheader("📋 Live BMS Event Log (Ιστορικό Ειδοποιήσεων)")
        if st.session_state.event_log:
            for item in st.session_state.event_log:
                st.text(item)
        else:
            st.info("Δεν έχουν καταγραφεί προειδοποιήσεις ή βλάβες μέχρι στιγμής.")

    with col_right:
        st.subheader("📊 Τελευταία Πακέτα Τηλεμετρίας")
        recent_table = history_df[["cycle", "Capacity", "soh", "ambient_temperature"]].tail(5).copy()
        recent_table.columns = ["Κύκλος", "Χωρητικότητα (Ah)", "SoH (%)", "Θερμ. (°C)"]
        st.dataframe(recent_table, use_container_width=True, hide_index=True)

# Εκτέλεση του Live Panel
live_digital_twin_panel()
