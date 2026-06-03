import streamlit as st
import pandas as pd
import altair as alt

from ortools.sat.python import cp_model


st.set_page_config(
    page_title="Montaj Hattı Dengeleme & Operatör Atama Sistemi",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-title {
        font-size: 44px;
        font-weight: 800;
        color: #2f3142;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 18px;
        color: #555;
        margin-bottom: 30px;
    }

    .metric-card {
        background: linear-gradient(135deg, #ffffff, #f7f8fc);
        border: 1px solid #e6e8f0;
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0px 4px 14px rgba(0,0,0,0.04);
    }

    .section-card {
        background-color: white;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 22px;
        box-shadow: 0px 4px 16px rgba(0,0,0,0.035);
    }

    .success-box {
        background-color: #ecfdf5;
        color: #047857;
        border: 1px solid #a7f3d0;
        padding: 14px 18px;
        border-radius: 12px;
        font-weight: 600;
    }

    .danger-box {
        background-color: #fef2f2;
        color: #b91c1c;
        border: 1px solid #fecaca;
        padding: 14px 18px;
        border-radius: 12px;
        font-weight: 600;
    }

    .small-muted {
        color: #6b7280;
        font-size: 14px;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# VERİ
# =========================================================
I = range(1, 64)
J = range(1, 37)
W = range(1, 37)

t_raw = {
    1: 2.43,  2: 9.79,  3: 2.12,  4: 9.92,  5: 4.66,  6: 11.58,
    7: 1.01,  8: 1.44,  9: 9.66, 10: 10.30, 11: 0.49, 12: 7.13,
    13: 7.18, 14: 2.44, 15: 3.58, 16: 4.90, 17: 3.21, 18: 7.78,
    19: 11.27, 20: 11.35, 21: 0.80, 22: 3.31, 23: 9.83, 24: 0.80,
    25: 4.61, 26: 5.20, 27: 11.89, 28: 6.30, 29: 13.32, 30: 0.98,
    31: 14.20, 32: 6.13, 33: 0.98, 34: 14.49, 35: 3.14, 36: 12.12,
    37: 1.07, 38: 5.14, 39: 5.63, 40: 0.57, 41: 10.13, 42: 0.90,
    43: 1.39, 44: 1.43, 45: 0.51, 46: 10.74, 47: 5.65, 48: 7.38,
    49: 1.71, 50: 15.09, 51: 7.31, 52: 6.93, 53: 10.72, 54: 1.31,
    55: 6.45, 56: 2.39, 57: 0.89, 58: 11.06, 59: 8.02, 60: 6.48,
    61: 3.13, 62: 0.53, 63: 7.74
}

SCALE = 100
t = {i: int(round(t_raw[i] * SCALE)) for i in t_raw}
P = [(i, i + 1) for i in range(1, 63)]
BIG_M = sum(t.values())


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.markdown("## ⚙️ Ayarlar")

with st.sidebar.expander("🏗️ Hat Parametreleri", expanded=True):
    L = st.number_input("Maksimum Yürüme Mesafesi (L)", min_value=0, max_value=50, value=4, step=1)
    D = st.number_input("Hedef Üretim Miktarı (D)", min_value=1, max_value=500, value=32, step=1)
    T = st.number_input("Vardiya Süresi (T - dk)", min_value=1, max_value=1440, value=510, step=5)

with st.sidebar.expander("⚖️ Optimizasyon Kısıtları", expanded=True):
    U_MAX = st.slider("Maks. Operatör Doluluğu (U_MAX)", min_value=0.50, max_value=1.00, value=0.95, step=0.01)

with st.sidebar.expander("⏱️ Çözüm Ayarları", expanded=True):
    time_limit = st.slider("Senaryo Başına Süre Limiti (sn)", min_value=5, max_value=120, value=60, step=5)
    epsilon_choice = st.slider("Detaylı Rapor İçin Operatör Sayısı", min_value=1, max_value=36, value=29, step=1)

st.sidebar.divider()
run_button = st.sidebar.button("🚀 Tüm Senaryoları Hesapla ve Analiz Et", use_container_width=True)


# =========================================================
# MODEL
# =========================================================
def solve_model(exact_workers=None, time_limit=60, upper_bound_C=None, L=4, D=32, T=510, U_MAX=0.95):
    d = {j: {k: 2 * abs(j - k) for k in J} for j in J}

    model = cp_model.CpModel()

    x = {(i, j): model.NewBoolVar(f"x_{i}_{j}") for i in I for j in J}
    y = {(w, j): model.NewBoolVar(f"y_{w}_{j}") for w in W for j in J}
    z = {w: model.NewBoolVar(f"z_{w}") for w in W}

    l = {j: model.NewIntVar(0, BIG_M, f"l_{j}") for j in J}
    q = {(w, j): model.NewIntVar(0, BIG_M, f"q_{w}_{j}") for w in W for j in J}

    C = model.NewIntVar(0, BIG_M, "C")

    if upper_bound_C is not None:
        model.Add(C <= int(round(upper_bound_C * SCALE)))

    for i in I:
        model.Add(sum(x[i, j] for j in J) == 1)

    for i, h in P:
        model.Add(sum(j * x[i, j] for j in J) <= sum(j * x[h, j] for j in J))

    for j in J:
        model.Add(l[j] == sum(t[i] * x[i, j] for i in I))

    for j in J:
        model.Add(sum(y[w, j] for w in W) == 1)

    for w in W:
        for j in J:
            model.Add(y[w, j] <= z[w])

    for w in W:
        for j in J:
            model.Add(q[w, j] <= l[j])
            model.Add(q[w, j] <= BIG_M * y[w, j])
            model.Add(q[w, j] >= l[j] - BIG_M * (1 - y[w, j]))

    for w in W:
        model.Add(sum(q[w, j] for j in J) <= C)

        max_shift_load = int(round((U_MAX * T / D) * SCALE))
        model.Add(sum(q[w, j] for j in J) <= max_shift_load)

    for j in J:
        model.Add(l[j] <= C)

    for w in W:
        for j in J:
            for k in J:
                if j < k and d[j][k] > L:
                    model.Add(y[w, j] + y[w, k] <= 1)

    if exact_workers is not None:
        model.Add(sum(z[w] for w in W) == exact_workers)

    model.Minimize(C)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 8

    status = solver.Solve(model)

    if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        return None

    C_value = solver.Value(C) / SCALE
    used_workers = sum(solver.Value(z[w]) for w in W)

    solution = {
        "C": C_value,
        "used_workers": used_workers,
        "stations_of_worker": {w: [] for w in W},
        "ops_of_station": {j: [] for j in J},
        "station_loads": {j: solver.Value(l[j]) / SCALE for j in J},
        "worker_load_per_product": {
            w: sum(solver.Value(q[w, j]) for j in J) / SCALE for w in W
        },
        "worker_load_per_shift": {
            w: D * sum(solver.Value(q[w, j]) for j in J) / SCALE for w in W
        },
        "worker_U": {
            w: 100 * ((D / T) * (sum(solver.Value(q[w, j]) for j in J) / SCALE))
            for w in W
        },
        "reachable_output": T / C_value if C_value > 0 else 0,
        "meets_target": (T / C_value >= D - 1e-6) if C_value > 0 else False,
        "status": "Optimal" if status == cp_model.OPTIMAL else "Feasible"
    }

    for i in I:
        for j in J:
            if solver.Value(x[i, j]) == 1:
                solution["ops_of_station"][j].append(i)

    for w in W:
        for j in J:
            if solver.Value(y[w, j]) == 1:
                solution["stations_of_worker"][w].append(j)

    return solution


def run_all_scenarios(L, D, T, U_MAX, time_limit):
    results = {}
    best_C_so_far = None

    progress = st.progress(0)
    status_text = st.empty()

    for eps in range(1, len(W) + 1):
        status_text.info(f"{eps} operatörlü senaryo çözülüyor...")

        res = solve_model(
            exact_workers=eps,
            time_limit=time_limit,
            upper_bound_C=best_C_so_far,
            L=L,
            D=D,
            T=T,
            U_MAX=U_MAX
        )

        if res is not None:
            best_C_so_far = res["C"]

        results[eps] = res
        progress.progress(eps / len(W))

    status_text.success("Tüm senaryolar tamamlandı.")
    return results


def build_summary_df(results):
    feasible = {eps: res for eps, res in results.items() if res is not None}

    rows = []
    for eps in sorted(results.keys()):
        res = results[eps]

        if res is None:
            rows.append({
                "Epsilon": eps,
                "F1 (C)": "Infeasible",
                "F2 (Z)": "-",
                "Ulaşılabilir Üretim": "-",
                "Hedef?": "-"
            })
        else:
            rows.append({
                "Epsilon": eps,
                "F1 (C)": round(res["C"], 2),
                "F2 (Z)": res["used_workers"],
                "Ulaşılabilir Üretim": round(res["reachable_output"], 2),
                "Hedef?": "Evet" if res["meets_target"] else "Hayır"
            })

    df = pd.DataFrame(rows)

    if feasible:
        ideal_C = min(res["C"] for res in feasible.values())
        ideal_Z = min(res["used_workers"] for res in feasible.values())
        nadir_C = max(res["C"] for res in feasible.values())
        nadir_Z = max(res["used_workers"] for res in feasible.values())
    else:
        ideal_C = ideal_Z = nadir_C = nadir_Z = None

    return df, ideal_C, ideal_Z, nadir_C, nadir_Z


def get_solution_tables(solution):
    station_rows = []
    for j, ops in solution["ops_of_station"].items():
        if ops:
            station_rows.append({
                "İstasyon": j,
                "Operasyonlar": ", ".join(map(str, ops)),
                "İstasyon Yükü (dk)": round(solution["station_loads"][j], 2)
            })

    worker_rows = []
    for w, stations in solution["stations_of_worker"].items():
        if stations:
            worker_rows.append({
                "Operatör": w,
                "Atandığı İstasyonlar": ", ".join(map(str, stations)),
                "Ürün Başı Yük (dk)": round(solution["worker_load_per_product"][w], 2),
                "Vardiya Yükü (dk)": round(solution["worker_load_per_shift"][w], 2),
                "Doluluk (%)": round(solution["worker_U"][w], 2)
            })

    return pd.DataFrame(station_rows), pd.DataFrame(worker_rows)


# =========================================================
# ARAYÜZ
# =========================================================
st.markdown('<div class="main-title">🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Google OR-Tools CP-SAT Solver tabanlı gelişmiş optimizasyon arayüzü.</div>', unsafe_allow_html=True)

if not run_button:
    st.info("Sol menüden parametreleri seçip **Tüm Senaryoları Hesapla ve Analiz Et** butonuna basınız.")
    st.stop()

results = run_all_scenarios(L, D, T, U_MAX, time_limit)
summary_df, ideal_C, ideal_Z, nadir_C, nadir_Z = build_summary_df(results)

feasible_df = summary_df[summary_df["F1 (C)"] != "Infeasible"].copy()

st.markdown("## 📌 Genel Sonuçlar")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("İdeal Çevrim Süresi", f"{ideal_C:.2f} dk" if ideal_C is not None else "-")

with col2:
    st.metric("İdeal Operatör Sayısı", f"{ideal_Z:.0f}" if ideal_Z is not None else "-")

with col3:
    st.metric("Nadir Çevrim Süresi", f"{nadir_C:.2f} dk" if nadir_C is not None else "-")

with col4:
    st.metric("Nadir Operatör Sayısı", f"{nadir_Z:.0f}" if nadir_Z is not None else "-")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Özet Tablo",
    "📈 Senaryo Analizi",
    "🧾 Detaylı Rapor",
    "📋 Veri Seti"
])

with tab1:
    st.markdown("### Özet Tablo")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    if not feasible_df.empty:
        hedef_saglayan = feasible_df[feasible_df["Hedef?"] == "Evet"]

        if not hedef_saglayan.empty:
            best_row = hedef_saglayan.iloc[0]
            st.markdown(
                f"""
                <div class="success-box">
                    ✅ Hedef üretimi sağlayan ilk senaryo: 
                    {int(best_row["Epsilon"])} operatör, 
                    çevrim süresi {best_row["F1 (C)"]} dk, 
                    ulaşılabilir üretim {best_row["Ulaşılabilir Üretim"]} adet/vardiya.
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                """
                <div class="danger-box">
                    ❌ Mevcut parametrelerle hedef üretimi sağlayan senaryo bulunamadı.
                </div>
                """,
                unsafe_allow_html=True
            )

with tab2:
    st.markdown("### Senaryo Analizi")

    if feasible_df.empty:
        st.warning("Grafik oluşturmak için uygun çözüm bulunamadı.")
    else:
        chart_df = feasible_df.copy()
        chart_df["F1 (C)"] = chart_df["F1 (C)"].astype(float)
        chart_df["Ulaşılabilir Üretim"] = chart_df["Ulaşılabilir Üretim"].astype(float)

        c_chart = alt.Chart(chart_df).mark_line(point=True).encode(
            x=alt.X("Epsilon:Q", title="Operatör Sayısı"),
            y=alt.Y("F1 (C):Q", title="Çevrim Süresi (dk)"),
            tooltip=["Epsilon", "F1 (C)", "Ulaşılabilir Üretim", "Hedef?"]
        ).properties(height=360)

        output_chart = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("Epsilon:O", title="Operatör Sayısı"),
            y=alt.Y("Ulaşılabilir Üretim:Q", title="Ulaşılabilir Üretim"),
            tooltip=["Epsilon", "F1 (C)", "Ulaşılabilir Üretim", "Hedef?"]
        ).properties(height=360)

        st.altair_chart(c_chart, use_container_width=True)
        st.altair_chart(output_chart, use_container_width=True)

with tab3:
    st.markdown(f"### Detaylı Senaryo Raporu | Operatör Sayısı = {epsilon_choice}")

    selected_solution = results.get(epsilon_choice)

    if selected_solution is None:
        st.error(f"{epsilon_choice} operatörlü senaryo için uygun çözüm bulunamadı.")
    else:
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("Çevrim Süresi", f"{selected_solution['C']:.2f} dk/ürün")

        with col2:
            st.metric("Kullanılan Operatör", selected_solution["used_workers"])

        with col3:
            st.metric("Maks. Doluluk", f"{max(selected_solution['worker_U'].values()):.2f}%")

        with col4:
            st.metric("Ulaşılabilir Üretim", f"{selected_solution['reachable_output']:.2f}")

        with col5:
            st.metric("Hedef Durumu", "Evet" if selected_solution["meets_target"] else "Hayır")

        station_df, worker_df = get_solution_tables(selected_solution)

        st.markdown("#### [1] Operasyon → İstasyon Atamaları")
        st.dataframe(station_df, use_container_width=True, hide_index=True)

        st.markdown("#### [2] İstasyon Yükleri")

        station_load_chart = alt.Chart(station_df).mark_bar().encode(
            x=alt.X("İstasyon:O", title="İstasyon"),
            y=alt.Y("İstasyon Yükü (dk):Q", title="Yük (dk)"),
            tooltip=["İstasyon", "Operasyonlar", "İstasyon Yükü (dk)"]
        ).properties(height=360)

        st.altair_chart(station_load_chart, use_container_width=True)

        st.markdown("#### [3] Operatör → İstasyon Atamaları")
        st.dataframe(
            worker_df[["Operatör", "Atandığı İstasyonlar"]],
            use_container_width=True,
            hide_index=True
        )

        st.markdown("#### [4] Operatör Toplam Yükleri ve Doluluk Değerleri")
        st.dataframe(worker_df, use_container_width=True, hide_index=True)

        worker_load_chart = alt.Chart(worker_df).mark_bar().encode(
            x=alt.X("Operatör:O", title="Operatör"),
            y=alt.Y("Doluluk (%):Q", title="Doluluk (%)"),
            tooltip=["Operatör", "Atandığı İstasyonlar", "Ürün Başı Yük (dk)", "Vardiya Yükü (dk)", "Doluluk (%)"]
        ).properties(height=360)

        st.altair_chart(worker_load_chart, use_container_width=True)

with tab4:
    st.markdown("### Operasyon Süreleri")

    data_df = pd.DataFrame({
        "Operasyon": list(t_raw.keys()),
        "Süre (dk)": list(t_raw.values())
    })

    st.dataframe(data_df, use_container_width=True, hide_index=True)

    data_chart = alt.Chart(data_df).mark_bar().encode(
        x=alt.X("Operasyon:O", title="Operasyon"),
        y=alt.Y("Süre (dk):Q", title="Süre (dk)"),
        tooltip=["Operasyon", "Süre (dk)"]
    ).properties(height=380)

    st.altair_chart(data_chart, use_container_width=True)
