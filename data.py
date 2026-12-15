"""Φόρτωση και καθαρισμός των δεδομένων του NASA Battery Aging Dataset."""

import numpy as np
import pandas as pd

MIN_CAPACITY = 0.3          # Ah - κάτω από αυτό η μέτρηση θεωρείται διακοπή δοκιμής
MIN_CYCLES = 30             # ελάχιστοι έγκυροι κύκλοι για να χρησιμοποιηθεί μια μπαταρία
INITIAL_RANGE = (1.5, 2.1)  # επιτρεπτή αρχική χωρητικότητα (Ah)
RE_MAX, RCT_MAX = 0.5, 1.0  # Ω - μεγαλύτερες τιμές είναι σφάλματα μέτρησης (υπάρχουν τιμές ~1e12)


def load_data(path):
    """Επιστρέφει (cycles, report, impedance).

    cycles:    ένας έγκυρος κύκλος εκφόρτισης ανά γραμμή
    report:    μία γραμμή ανά μπαταρία (αν χρησιμοποιείται και γιατί)
    impedance: μετρήσεις εσωτερικής αντίστασης Re και Rct (σε mΩ) αντιστοιχισμένες σε κύκλο
    """
    df = pd.read_csv(path)
    df["type"] = df["type"].astype(str).str.lower()
    for col in ("Capacity", "Re", "Rct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    discharge = df[df["type"] == "discharge"]
    imp_all = df[df["type"] == "impedance"].dropna(subset=["Re", "Rct"])
    imp_all = imp_all[(imp_all["Re"] > 0) & (imp_all["Re"] < RE_MAX) & (imp_all["Rct"] > 0) & (imp_all["Rct"] < RCT_MAX)]

    frames, imp_frames, rows = [], [], []
    for name, g in discharge.groupby("battery_id"):
        g = g.sort_values("test_id").copy()
        g["Cycle"] = np.arange(1, len(g) + 1)      # αριθμός κύκλου πριν αφαιρεθεί οτιδήποτε
        n_raw = len(g)
        discharge_ids = g["test_id"].values

        # 1) αφαίρεση κενών και διακοπτόμενων δοκιμών
        g = g[g["Capacity"] >= MIN_CAPACITY]
        # 2) αφαίρεση απότομων τιμών που ξεφεύγουν από τη διάμεσο των γειτονικών κύκλων
        median = g["Capacity"].rolling(7, center=True, min_periods=3).median()
        g = g[(g["Capacity"] - median).abs() <= 0.35].reset_index(drop=True)
        g["battery_id"] = name

        initial = g["Capacity"].head(3).median() if len(g) else np.nan
        reason = ""
        if len(g) < MIN_CYCLES:
            reason = f"μόνο {len(g)} έγκυροι κύκλοι"
        elif not INITIAL_RANGE[0] <= initial <= INITIAL_RANGE[1]:
            reason = f"αρχική χωρητικότητα {initial:.2f} Ah (εκτός ορίων)"

        rows.append({"battery_id": name,
                     "θερμοκρασία": int(g["ambient_temperature"].mode().iloc[0]) if len(g) else None,
                     "κύκλοι_αρχικά": n_raw, "κύκλοι_έγκυροι": len(g),
                     "αρχική_χωρητικότητα": initial, "usable": reason == "", "λόγος": reason})
        frames.append(g)

        # κάθε μέτρηση αντίστασης αντιστοιχίζεται στον κύκλο εκφόρτισης που προηγήθηκε
        imp = imp_all[imp_all["battery_id"] == name]
        if len(imp):
            cycle = np.maximum(np.searchsorted(discharge_ids, imp["test_id"].values), 1)
            imp_frames.append(pd.DataFrame({"battery_id": name, "Cycle": cycle,
                                            "Re": imp["Re"].values * 1000, "Rct": imp["Rct"].values * 1000}))

    cycles = pd.concat(frames, ignore_index=True)
    report = pd.DataFrame(rows).set_index("battery_id")
    impedance = pd.concat(imp_frames, ignore_index=True)
    return cycles[["battery_id", "Cycle", "Capacity", "ambient_temperature"]], report, impedance
