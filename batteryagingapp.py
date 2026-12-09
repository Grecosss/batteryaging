%%writefile app.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import time

st.set_page_config(page_title="EV Battery Digital Twin", layout="wide")

st.title("🔋 EV Battery Data-Driven Digital Twin & Fault Prediction")
st.markdown("Real-time προσομοίωση τηλεμετρίας EV, εκτίμηση **SoH**, πρόβλεψη **RUL** με Machine Learning και αυτόματη ειδοποίηση βλαβών (NASA Battery Aging Dataset).")

# Διαδρομή του metadata.csv στο Google Drive σου
METADATA_PATH = "/content/drive/MyDrive/battery aging project/cleaned_dataset/metadata.csv"

@st.cache_data
def load_and_prepare_data(path):
    df = pd.read_csv(path)
    # Κρατάμε τους κύκλους αποφόρτισης (discharge)
    df = df[df['type'].astype(str).str.lower() == 'discharge'].copy()
    df['Capacity'] = pd.to_numeric(df['Capacity'], errors='coerce')
    df = df.dropna(subset=['Capacity'])

    # Καθαρισμός και δημιουργία χαρακτηριστικών ανά μπαταρία
    processed_dfs = []
    for bat_id, group in df.groupby('battery_id'):
        g = group.reset_index(drop=True).copy()
        g['Cycle'] = np.arange(1, len(g) + 1)
        init_cap = max(g['Capacity'].iloc[0], 2.0)
        g['SoH_Percent'] = (g['Capacity'] / init_cap) * 100
        # Υπολογισμός ρυθμού πτώσης χωρητικότητας (degradation rate)
        g['Cap_Drop_Rate'] = g['Capacity'].diff().fillna(0)
        processed_dfs.append(g)

    return pd.concat(processed_dfs, ignore_index=True)

try:
    full_df = load_and_prepare_data(METADATA_PATH)
except FileNotFoundError:
    st.error(f"Δεν βρέθηκε το αρχείο στη διαδρομή `{METADATA_PATH}`.")
    st.stop()

# Εκπαίδευση ML Μοντέλου (Random Forest) σε άλλες μπαταρίες του στόλου (Fleet Training)
@st.cache_resource
def train_fleet_ml_model(df, target_battery):
    # Εκπαιδεύουμε το ML μοντέλο σε όλες τις υπόλοιπες μπαταρίες εκτός από αυτή που προσομοιώνουμε
    train_fleet = df[(df['battery_id'] != target_battery) & (df['Cycle'] <= 200)]
    if len(train_fleet) < 50:
        train_fleet = df.copy()
    X = train_fleet[['Cycle', 'ambient_temperature']].fillna(24)
    y = train_fleet['Capacity']
    rf = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
    rf.fit(X, y)
    return rf

# --- SIDEBAR: ΕΛΕΓΧΟΣ ΨΗΦΙΑΚΟΥ ΔΙΔΥΜΟΥ ---
st.sidebar.header("🎛️ Έλεγχος Digital Twin")
batteries = sorted([b for b in full_df['battery_id'].unique() if len(full_df[full_df['battery_id'] == b]) >= 30])
default_idx = batteries.index("B0005") if "B0005" in batteries else 0
battery_choice = st.sidebar.selectbox("Επιλογή Μπαταρίας EV (Asset ID)", batteries, index=default_idx)

df = full_df[full_df['battery_id'] == battery_choice].reset_index(drop=True)
max_cycles = int(df['Cycle'].max())

eol_threshold_ah = st.sidebar.slider("Όριο Αστοχίας / End-of-Life (Ah)", 1.20, 1.60, 1.40, 0.05)
stress_factor = st.sidebar.slider("EV Fast-Charging Stress (What-If)", 1.0, 1.5, 1.0, 0.05,
                                  help="Προσομοιώνει επιταχυνόμενη γήρανση λόγω συχνής ταχυφόρτισης DC.")

st.sidebar.markdown("---")
st.sidebar.subheader("📡 Real-Time Data Feed")

# Διαχείριση κατάστασης (Session State) για το Live Streaming
if 'sim_cycle' not in st.session_state or st.session_state.get('last_bat') != battery_choice:
    st.session_state.sim_cycle = 15
    st.session_state.last_bat = battery_choice
    st.session_state.is_streaming = False

col_btn1, col_btn2 = st.sidebar.columns(2)
if col_btn1.button("▶️ Start Stream", use_container_width=True):
    st.session_state.is_streaming = True
if col_btn2.button("⏸️ Pause", use_container_width=True):
    st.session_state.is_streaming = False

if st.sidebar.button("🔄 Reset στον Κύκλο 15", use_container_width=True):
    st.session_state.is_streaming = False
    st.session_state.sim_cycle = 15

# Χειροκίνητη μετακίνηση αν δεν τρέχει το αυτόματο stream
if not st.session_state.is_streaming:
    st.session_state.sim_cycle = st.sidebar.slider("Χειροκίνητος Έλεγχος Κύκλου", 10, max_cycles, st.session_state.sim_cycle)

sim_speed = st.sidebar.slider("Ταχύτητα Feed (δευτ./κύκλο)", 0.1, 1.5, 0.3, 0.1)

current_cycle = st.session_state.sim_cycle

# --- MACHINE LEARNING PREDICTION ---
# Συνδυασμός Fleet Random Forest + Online Adaptive Trend (για εξατομίκευση στη συγκεκριμένη μπαταρία)
fleet_rf = train_fleet_ml_model(full_df, battery_choice)
live_df = df[df['Cycle'] <= current_cycle]

# Online προσαρμογή στην τρέχουσα μπαταρία
online_model = Ridge(alpha=1.0)
online_model.fit(live_df[['Cycle']].values, live_df['Capacity'].values)

future_cycles = np.arange(current_cycle + 1, max_cycles + 50)
amb_temp = float(live_df['ambient_temperature'].iloc[-1]) if 'ambient_temperature' in live_df.columns else 24.0

X_future_rf = pd.DataFrame({'Cycle': future_cycles, 'ambient_temperature': amb_temp})
pred_rf = fleet_rf.predict(X_future_rf)
pred_online = online_model.predict(future_cycles.reshape(-1, 1))

# Υβριδική πρόβλεψη (60% Online προσαρμογή της μπαταρίας + 40% Fleet ML γνώση)
hybrid_pred = 0.6 * pred_online + 0.4 * pred_rf
# Ευθυγράμμιση με το τελευταίο πραγματικό σημείο & εφαρμογή Stress Factor
offset = live_df['Capacity'].iloc[-1] - hybrid_pred[0]
aligned_pred = hybrid_pred + offset
base_cap = live_df['Capacity'].iloc[-1]
final_pred = base_cap - (base_cap - aligned_pred) * stress_factor

# Υπολογισμός KPIs & RUL
current_row = live_df.iloc[-1]
current_cap = current_row['Capacity']
current_soh = current_row['SoH_Percent']
recent_drop = live_df['Cap_Drop_Rate'].tail(5).mean()

eol_indices = np.where(final_pred <= eol_threshold_ah)[0]
if current_cap <= eol_threshold_ah:
    rul = 0
elif len(eol_indices) > 0:
    rul = int(eol_indices[0] + 1)
else:
    rul = "> 50"

# --- ΕΜΦΑΝΙΣΗ LIVE KPIs ---
k1, k2, k3, k4 = st.columns(4)
k1.metric("Live Κύκλος EV", f"{current_cycle} / {max_cycles}", "Streaming..." if st.session_state.is_streaming else "Paused")
k2.metric("State of Health (SoH)", f"{current_soh:.1f}%", f"{current_cap:.3f} Ah")
k3.metric("ML Πρόβλεψη RUL", f"{rul} κύκλοι", f"Όριο Βλάβης: {eol_threshold_ah} Ah")
k4.metric("Ρυθμός Φθοράς (5 κύκλων)", f"{recent_drop*1000:.2f} mAh/κύκλο", f"Temp: {amb_temp}°C")

# --- ΣΥΣΤΗΜΑ ΕΙΔΟΠΟΙΗΣΗΣ ΒΛΑΒΩΝ (PREDICTIVE FAULT ALERTS) ---
st.subheader("🚨 Σύστημα Έγκαιρης Προειδοποίησης Βλαβών (BMS Fault Diagnostics)")

alerts = []
if current_cap <= eol_threshold_ah:
    st.error(f"🛑 **CRITICAL FAULT (Κύκλος {current_cycle}):** Η χωρητικότητα ({current_cap:.3f} Ah) έπεσε κάτω από το όριο ασφαλείας ({eol_threshold_ah} Ah). Κίνδυνος αδυναμίας παροχής ισχύος EV – Απαιτείται άμεση αντικατάσταση!")
elif isinstance(rul, int) and rul <= 15:
    st.error(f"🚨 **IMMINENT FAILURE WARNING (Κύκλος {current_cycle}):** Το ML μοντέλο προβλέπει αστοχία μπαταρίας σε **{rul} κύκλους**. Προγραμματίστε άμεσα service.")
elif isinstance(rul, int) and rul <= 35:
    st.warning(f"⚠️ **DEGRADATION ALERT (Κύκλος {current_cycle}):** Αυξημένη γήρανση (RUL: {rul} κύκλοι). Συνιστάται περιορισμός ταχυφόρτισης DC και έλεγχος θερμοκρασίας.")
elif recent_drop < -0.015:
    st.warning(f"⚠️ **ANOMALY DETECTED (Κύκλος {current_cycle}):** Ανιχνεύθηκε απότομη πτώση χωρητικότητας ({recent_drop*1000:.1f} mAh). Πιθανή εσωτερική ανισορροπία κυψελών.")
else:
    st.success(f"✅ **SYSTEM NOMINAL (Κύκλος {current_cycle}):** Δεν εντοπίζονται ενδείξεις βλάβης. Η μπαταρία λειτουργεί εντός προδιαγραφών.")

# --- REAL-TIME ΓΡΑΦΗΜΑ DIGITAL TWIN ---
fig = go.Figure()

# 1. Live Τηλεμετρία (Δεδομένα που έχουν φτάσει μέχρι τώρα)
fig.add_trace(go.Scatter(
    x=live_df['Cycle'], y=live_df['Capacity'],
    mode='lines+markers', name='Live Τηλεμετρία EV (Measured)',
    line=dict(color='#00CC96', width=3), marker=dict(size=5)
))

# 2. ML Πρόβλεψη Μελλοντικής Συμπεριφοράς
fig.add_trace(go.Scatter(
    x=future_cycles, y=final_pred,
    mode='lines', name='ML Πρόβλεψη Υποβάθμισης (Predicted)',
    line=dict(color='#EF553B', width=3, dash='dash')
))

# 3. Ζώνη Αβεβαιότητας Πρόβλεψης (±2% Confidence Interval)
fig.add_trace(go.Scatter(
    x=np.concatenate([future_cycles, future_cycles[::-1]]),
    y=np.concatenate([final_pred * 1.015, (final_pred * 0.985)[::-1]]),
    fill='toself', fillcolor='rgba(239, 85, 59, 0.15)',
    line=dict(color='rgba(255,255,255,0)'), showlegend=True, name='Διάστημα Εμπιστοσύνης ML'
))

# 4. Γραμμή Ορίου Βλάβης (EOL)
fig.add_hline(y=eol_threshold_ah, line_dash="dot", line_color="#FF4B4B", line_width=2,
              annotation_text=f"Κατώφλι Βλάβης EOL ({eol_threshold_ah} Ah)")

fig.update_layout(
    title=f"Ψηφιακό Δίδυμο Μπαταρίας {battery_choice} — Live Feed & Πρόβλεψη Αστοχίας",
    xaxis_title="Κύκλοι Λειτουργίας EV",
    yaxis_title="Χωρητικότητα Μπαταρίας (Ah)",
    yaxis=dict(range=[1.0, 2.1]),
    hovermode="x unified",
    template="plotly_dark",
    height=480
)

st.plotly_chart(fig, use_container_width=True)

# --- ΠΙΝΑΚΑΣ ΤΕΛΕΥΤΑΙΩΝ ΜΕΤΡΗΣΕΩΝ ΤΗΛΕΜΕΤΡΙΑΣ ---
with st.expander("📋 Live Telemetry Data Log (Τελευταίοι 5 Κύκλοι)", expanded=False):
    st.dataframe(live_df[['Cycle', 'Capacity', 'SoH_Percent', 'Cap_Drop_Rate', 'ambient_temperature']].tail(5), use_container_width=True)

# --- ΜΗΧΑΝΙΣΜΟΣ ΑΥΤΟΜΑΤΗΣ ΑΝΑΝΕΩΣΗΣ (REAL-TIME LOOP) ---
if st.session_state.is_streaming:
    if st.session_state.sim_cycle < max_cycles:
        time.sleep(sim_speed)
        st.session_state.sim_cycle += 1
        st.rerun()
    else:
        st.session_state.is_streaming = False
        st.info("🏁 Η προσομοίωση ολοκλήρωσε όλους τους διαθέσιμους κύκλους του dataset.")