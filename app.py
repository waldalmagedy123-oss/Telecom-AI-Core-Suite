import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest

# ==============================================================================
# إعداد الصفحة والهوية البصرية للمنصة الاحترافية (v2.1 Enterprise)
# ==============================================================================
st.set_page_config(
    page_title="Telecom AI-Core Suite v2.1 | Autonomous Network & Revenue Platform",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #09151e 0%, #163245 50%, #1f4e68 100%);
            padding: 22px;
            border-radius: 14px;
            color: white;
            margin-bottom: 18px;
            border: 1px solid rgba(255,255,255,0.12);
        }
        .badge {
            background-color: #00c896;
            color: #06211a;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: bold;
        }
    </style>
    <div class="main-header">
        <span class="badge">ENTERPRISE AUTONOMOUS EDITION v2.1</span>
        <h2 style="margin-top:8px;">🛰️ Telecom AI-Core Suite — منصة التشغيل الذاتي للشبكات والطاقة وحماية الإيرادات</h2>
        <p style="margin-bottom:0;">التنبؤ الزمني بالازدحام، الضبط الذاتي SON، تحليل السبب الجذري RCA، صيانة الطاقة، وكشف SIM Box والـ Churn</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# دوال التحليل الهندسي والذكاء الاصطناعي الموحدة
# ==============================================================================
def enrich_sites_dataframe(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    out = df.copy()

    iso = IsolationForest(contamination=0.08, random_state=seed)
    features = ["PRB_Utilization_Pct", "Latency_ms", "Battery_SOH_Pct", "BBU_Temp_C"]
    out["Anomaly_Flag"] = np.where(
        iso.fit_predict(out[features]) == -1, "شذوذ حرج ⚠️", "طبيعي ✅"
    )

    # مؤشر صحة الموقع الموحد (Site Health Index: 0 - 100)
    prb_penalty = np.clip((out["PRB_Utilization_Pct"] - 50) * 0.55, 0, 30)
    lat_penalty = np.clip((out["Latency_ms"] - 25) * 0.45, 0, 25)
    bat_penalty = np.clip((85 - out["Battery_SOH_Pct"]) * 0.65, 0, 25)
    temp_penalty = np.clip((out["BBU_Temp_C"] - 50) * 0.85, 0, 20)
    out["Health_Score"] = np.round(
        np.clip(100 - (prb_penalty + lat_penalty + bat_penalty + temp_penalty), 5, 100),
        1,
    )

    # محرك تحليل السبب الجذري (Automated RCA)
    def detect_rca(r):
        reasons = []
        if r["PRB_Utilization_Pct"] > 85:
            reasons.append("تشبّع موارد الراديو (High PRB)")
        if r["Latency_ms"] > 50:
            reasons.append("ارتفاع زمن التأخير (Backhaul/RAN Latency)")
        if r["SINR_dB"] < 5:
            reasons.append("تداخل إشارة أو ضعف جودة راديوية (Low SINR)")
        if r["BBU_Temp_C"] >= 68:
            reasons.append("إجهاد حراري لوحدة BBU")
        if r["Battery_SOH_Pct"] < 62:
            reasons.append("تراجع صحة البطاريات (Battery SOH)")
        return " | ".join(reasons) if reasons else "لا يوجد سبب جذري حرج"

    # محرك SON لضبط معاملات التغطية والأحمال
    def compute_son_parameters(r):
        if r["PRB_Utilization_Pct"] > 90:
            return "CIO: +4 dB | RET Tilt: +2° | Offload F2"
        if r["PRB_Utilization_Pct"] > 85:
            return "CIO: +2 dB | RET Tilt: +1° | Load Balance"
        if r["SINR_dB"] < 5:
            return "PCI Mod3 Check | Power Boost +1.5 dB"
        if r["PRB_Utilization_Pct"] < 35:
            return "MIMO Micro-Sleep (2T2R) | Save ~18% Power"
        return "Optimal RF Parameters (No Change)"

    # محرك القرارات المركب (MAPK Agent)
    def decide_composite_action(r):
        actions = []
        if r["BBU_Temp_C"] >= 68 or r["Battery_SOH_Pct"] < 62:
            actions.append("صيانة تنبؤية عاجلة (بطارية/تبريد)")
        if r["PRB_Utilization_Pct"] > 85 and r["Latency_ms"] > 50:
            actions.append("توجيه ترافيك آلي (SON Load Balancing)")
        elif r["PRB_Utilization_Pct"] < 35:
            actions.append("توفير طاقة ليلي (MIMO Micro-Sleep)")
        return " + ".join(actions) if actions else "تشغيل مثالي مستقر"

    out["Root_Cause_RCA"] = out.apply(detect_rca, axis=1)
    out["SON_RF_Tuning"] = out.apply(compute_son_parameters, axis=1)
    out["MAPK_Agent_Decision"] = out.apply(decide_composite_action, axis=1)
    return out


def enrich_cdr_dataframe(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    out = df.copy()
    out["Out_In_Ratio"] = np.round(
        out["Outgoing_Calls_Hr"] / (out["Incoming_Calls_Hr"] + 0.5), 2
    )
    cdr_iso = IsolationForest(contamination=0.04, random_state=seed)
    cdr_feats = [
        "Outgoing_Calls_Hr",
        "Incoming_Calls_Hr",
        "Unique_Cells_24h",
        "Out_In_Ratio",
    ]
    out["Fraud_Status"] = np.where(
        cdr_iso.fit_predict(out[cdr_feats]) == -1,
        "اشتباه SIM Box 🚨",
        "مشترك طبيعي",
    )
    out["Estimated_Daily_Loss_USD"] = np.where(
        out["Fraud_Status"] == "اشتباه SIM Box 🚨",
        np.round(out["Outgoing_Calls_Hr"] * 2.4, 2),
        0.0,
    )
    out["Churn_Risk_Pct"] = np.clip(
        np.round(out["Complaints_30d"] * 18 + out["Usage_Drop_Pct"] * 0.75, 1),
        2,
        98,
    )
    return out


@st.cache_data
def generate_enterprise_telecom_data(seed: int = 42):
    np.random.seed(seed)
    governorates = ["صنعاء", "إب", "تعز", "عدن", "الحديدة"]
    n_sites = 200

    gov_list = np.random.choice(governorates, n_sites)
    site_ids = [f"SITE_{gov[:2]}_{100 + i}" for i, gov in enumerate(gov_list)]

    prb_util = np.round(np.random.uniform(22, 98, n_sites), 1)
    sinr_db = np.round(
        np.clip(24 - prb_util * 0.16 + np.random.normal(0, 2, n_sites), -3, 28), 1
    )
    latency_ms = np.round(
        np.clip(12 + (prb_util / 100) ** 3 * 70 + np.random.normal(0, 3, n_sites), 10, 130),
        1,
    )
    throughput_mbps = np.round(
        np.clip((100 - prb_util * 0.5) * (sinr_db / 10) * 6, 8, 420), 1
    )
    battery_soh = np.round(np.random.uniform(50, 99, n_sites), 1)
    bbu_temp = np.round(np.random.uniform(34, 77, n_sites), 1)
    diesel_liters_day = np.round(np.random.uniform(7, 46, n_sites), 1)
    solar_share_pct = np.round(np.random.uniform(20, 88, n_sites), 1)

    raw_sites = pd.DataFrame(
        {
            "Site_ID": site_ids,
            "Governorate": gov_list,
            "PRB_Utilization_Pct": prb_util,
            "SINR_dB": sinr_db,
            "Latency_ms": latency_ms,
            "Throughput_Mbps": throughput_mbps,
            "Battery_SOH_Pct": battery_soh,
            "BBU_Temp_C": bbu_temp,
            "Diesel_Liters_Day": diesel_liters_day,
            "Solar_Share_Pct": solar_share_pct,
        }
    )
    sites_df = enrich_sites_dataframe(raw_sites, seed=seed)

    hours = np.arange(0, 24)
    base_curve = (
        42
        + 28 * np.sin((hours - 8) * np.pi / 12) ** 2
        + 18 * np.sin((hours - 19) * np.pi / 5) ** 2
    )
    forecast_df = pd.DataFrame(
        {
            "Hour": [f"{h:02d}:00" for h in hours],
            "Hour_Num": hours,
            "Historical_Avg_PRB": np.round(base_curve + np.random.normal(0, 2, 24), 1),
            "AI_Predicted_PRB": np.round(
                np.clip(base_curve + 3.5 + np.random.normal(0, 1.5, 24), 15, 99), 1
            ),
            "Predicted_Latency_ms": np.round(14 + (base_curve / 100) ** 3 * 65, 1),
        }
    )

    n_subs = 500
    sub_ids = [f"77{np.random.randint(1000000, 9999999)}" for _ in range(n_subs)]
    outgoing_calls_hr = np.random.poisson(3, n_subs)
    incoming_calls_hr = np.random.poisson(3, n_subs)
    unique_cells_visited = np.random.randint(1, 15, n_subs)
    call_duration_avg_sec = np.random.uniform(40, 240, n_subs)
    complaint_tickets_30d = np.random.choice([0, 0, 0, 1, 2, 3, 4], n_subs)
    usage_drop_pct = np.round(np.random.uniform(-10, 65, n_subs), 1)

    fraud_indices = np.random.choice(n_subs, 20, replace=False)
    outgoing_calls_hr[fraud_indices] = np.random.randint(48, 110, 20)
    incoming_calls_hr[fraud_indices] = np.random.choice([0, 1], 20)
    unique_cells_visited[fraud_indices] = 1
    call_duration_avg_sec[fraud_indices] = np.random.uniform(180, 420, 20)

    raw_cdr = pd.DataFrame(
        {
            "MSISDN": sub_ids,
            "Governorate": np.random.choice(governorates, n_subs),
            "Outgoing_Calls_Hr": outgoing_calls_hr,
            "Incoming_Calls_Hr": incoming_calls_hr,
            "Unique_Cells_24h": unique_cells_visited,
            "Avg_Call_Sec": np.round(call_duration_avg_sec, 1),
            "Complaints_30d": complaint_tickets_30d,
            "Usage_Drop_Pct": usage_drop_pct,
        }
    )
    cdr_df = enrich_cdr_dataframe(raw_cdr, seed=seed)

    return sites_df, forecast_df, cdr_df


sites_df, forecast_df, cdr_df = generate_enterprise_telecom_data()

# ==============================================================================
# الشريط الجانبي: الفلترة ورفع ملفات البيانات الحقيقية (KPIs + CDRs)
# ==============================================================================
st.sidebar.header("⚙️ مركز التحكم والبيانات الحية")
selected_gov = st.sidebar.multiselect(
    "تصفية النطاق الجغرافي (المحافظات):",
    options=sites_df["Governorate"].unique(),
    default=sites_df["Governorate"].unique(),
)

uploaded_kpi = st.sidebar.file_uploader("📂 رفع ملف KPIs الشبكة والطاقة (CSV)", type=["csv"])
if uploaded_kpi is not None:
    try:
        custom_kpi = pd.read_csv(uploaded_kpi)
        required_kpi_cols = {
            "Site_ID",
            "Governorate",
            "PRB_Utilization_Pct",
            "SINR_dB",
            "Latency_ms",
            "Throughput_Mbps",
            "Battery_SOH_Pct",
            "BBU_Temp_C",
            "Diesel_Liters_Day",
            "Solar_Share_Pct",
        }
        if required_kpi_cols.issubset(set(custom_kpi.columns)):
            sites_df = enrich_sites_dataframe(custom_kpi, seed=42)
            st.sidebar.success("تم تحليل ملف KPIs الحقيقي بنجاح!")
        else:
            missing = sorted(list(required_kpi_cols - set(custom_kpi.columns)))
            st.sidebar.error(f"أعمدة ناقصة في ملف KPIs: {', '.join(missing)}")
    except Exception as exc:
        st.sidebar.error(f"تعذر قراءة ملف KPIs: {exc}")

uploaded_cdr = st.sidebar.file_uploader("📂 رفع ملف CDR للمشتركين (CSV)", type=["csv"])
if uploaded_cdr is not None:
    try:
        custom_cdr = pd.read_csv(uploaded_cdr)
        required_cdr_cols = {
            "MSISDN",
            "Governorate",
            "Outgoing_Calls_Hr",
            "Incoming_Calls_Hr",
            "Unique_Cells_24h",
            "Avg_Call_Sec",
            "Complaints_30d",
            "Usage_Drop_Pct",
        }
        if required_cdr_cols.issubset(set(custom_cdr.columns)):
            cdr_df = enrich_cdr_dataframe(custom_cdr, seed=42)
            st.sidebar.success("تم تحليل ملف CDR الحقيقي بنجاح!")
        else:
            missing = sorted(list(required_cdr_cols - set(custom_cdr.columns)))
            st.sidebar.error(f"أعمدة ناقصة في ملف CDR: {', '.join(missing)}")
    except Exception as exc:
        st.sidebar.error(f"تعذر قراءة ملف CDR: {exc}")

filtered_sites = sites_df[sites_df["Governorate"].isin(selected_gov)]
filtered_cdr = cdr_df[cdr_df["Governorate"].isin(selected_gov)]

# ==============================================================================
# مؤشرات الأداء التنفيذية العليا (Executive KPIs)
# ==============================================================================
c1, c2, c3, c4, c5, c6 = st.columns(6)
congested_count = int((filtered_sites["PRB_Utilization_Pct"] > 85).sum())
maintenance_count = int(
    ((filtered_sites["BBU_Temp_C"] >= 68) | (filtered_sites["Battery_SOH_Pct"] < 62)).sum()
)
avg_health = float(filtered_sites["Health_Score"].mean()) if len(filtered_sites) > 0 else 0.0
fraud_count = int((filtered_cdr["Fraud_Status"] == "اشتباه SIM Box 🚨").sum())
high_churn_count = int((filtered_cdr["Churn_Risk_Pct"] >= 70).sum())
saved_revenue_monthly = float(filtered_cdr["Estimated_Daily_Loss_USD"].sum() * 30)

c1.metric("🩺 صحة الشبكة (SHI)", f"{avg_health:.1f}/100", "مؤشر موحد")
c2.metric("📶 خلايا مزدحمة", f"{congested_count}", ">85% PRB")
c3.metric("🔋 صيانة تنبؤية", f"{maintenance_count} برج", "إنذار 48 ساعة")
c4.metric("🚨 شرائح SIM Box", f"{fraud_count}", "حظر فوري")
c5.metric("📉 خطر Churn", f"{high_churn_count}", "مغادرة محتملة")
c6.metric("💰 الإيراد المحمي/شهر", f"${saved_revenue_monthly:,.0f}", "+ وفورات وقود")

# ==============================================================================
# التبويبات الخمسة للمنصة الشاملة
# ==============================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1️⃣ التحسين الذاتي والتنبؤ (SON & Forecast)",
        "2️⃣ طاقة الأبراج والصيانة التنبؤية (NOC Energy)",
        "3️⃣ حماية الإيرادات والعملاء (Fraud & Churn)",
        "4️⃣ مساعد العمليات الذكي (Agentic NOC Copilot)",
        "5️⃣ محاكي العائد المالي (Executive ROI)",
    ]
)

with tab1:
    st.subheader("التنبؤ الزمني بحمل الشبكة (24 ساعة) والسبب الجذري RCA وضبط SON")
    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(
                x=forecast_df["Hour"],
                y=forecast_df["Historical_Avg_PRB"],
                name="المتوسط التاريخي PRB (%)",
                line=dict(color="#5dade2", dash="dot"),
            )
        )
        fig_fc.add_trace(
            go.Scatter(
                x=forecast_df["Hour"],
                y=forecast_df["AI_Predicted_PRB"],
                name="تنبؤ الذكاء الاصطناعي PRB (%)",
                line=dict(color="#f39c12", width=3),
            )
        )
        fig_fc.add_hline(y=85, line_dash="dash", line_color="red", annotation_text="عتبة الاختناق 85%")
        fig_fc.update_layout(
            title="التنبؤ الاستباقي بالازدحام للـ 24 ساعة القادمة",
            xaxis_title="الساعة",
            yaxis_title="PRB (%)",
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    with col_b:
        fig_ran = px.scatter(
            filtered_sites,
            x="PRB_Utilization_Pct",
            y="Latency_ms",
            color="Health_Score",
            size="Throughput_Mbps",
            hover_data=["Site_ID", "Governorate", "Root_Cause_RCA", "SON_RF_Tuning"],
            title="مؤشر صحة الموقع (SHI) مقابل الازدحام والتأخير",
        )
        st.plotly_chart(fig_ran, use_container_width=True)

    st.markdown("**جدول المواقع ذات الأولوية مع السبب الجذري (RCA) وأوامر SON:**")
    priority_sites = filtered_sites.sort_values(by="Health_Score", ascending=True).head(25)
    st.dataframe(
        priority_sites[
            [
                "Site_ID",
                "Governorate",
                "Health_Score",
                "PRB_Utilization_Pct",
                "Latency_ms",
                "Root_Cause_RCA",
                "SON_RF_Tuning",
                "MAPK_Agent_Decision",
            ]
        ],
        use_container_width=True,
    )

with tab2:
    st.subheader("إدارة طاقة الأبراج والصيانة التنبؤية للبطاريات ووحدات البث")
    e1, e2 = st.columns(2)
    with e1:
        fig_energy = px.scatter(
            filtered_sites,
            x="Battery_SOH_Pct",
            y="BBU_Temp_C",
            color="Anomaly_Flag",
            hover_data=["Site_ID", "Governorate", "Diesel_Liters_Day", "Root_Cause_RCA"],
            title="مصفوفة الخطر الحراري وصحة البطاريات (SOH %)",
        )
        fig_energy.add_hline(y=68, line_dash="dash", line_color="crimson", annotation_text="خطر حرارة 68°C")
        fig_energy.add_vline(x=62, line_dash="dash", line_color="orange", annotation_text="استبدال بطارية <62%")
        st.plotly_chart(fig_energy, use_container_width=True)

    with e2:
        gov_diesel = (
            filtered_sites.groupby("Governorate")[["Diesel_Liters_Day", "Solar_Share_Pct"]]
            .mean()
            .reset_index()
        )
        fig_bar = px.bar(
            gov_diesel,
            x="Governorate",
            y="Diesel_Liters_Day",
            color="Solar_Share_Pct",
            title="متوسط استهلاك الديزل (لتر/يوم) مقابل نسبة الطاقة الشمسية",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    maint_orders = filtered_sites[
        (filtered_sites["BBU_Temp_C"] >= 68) | (filtered_sites["Battery_SOH_Pct"] < 62)
    ]
    st.download_button(
        label="📥 تصدير أوامر الصيانة الميدانية الاستباقية (CSV)",
        data=maint_orders.to_csv(index=False).encode("utf-8-sig"),
        file_name="NOC_Proactive_Maintenance_Orders.csv",
        mime="text/csv",
    )

with tab3:
    st.subheader("محرك كشف احتيال SIM Box والتنبؤ بمغادرة العملاء (Churn Prediction)")
    f1, f2 = st.columns(2)
    with f1:
        fig_fraud = px.scatter(
            filtered_cdr,
            x="Outgoing_Calls_Hr",
            y="Incoming_Calls_Hr",
            color="Fraud_Status",
            size="Out_In_Ratio",
            hover_data=["MSISDN", "Governorate", "Estimated_Daily_Loss_USD"],
            title="كشف تمرير المكالمات غير الشرعي (SIM Box Behavioral Detection)",
        )
        st.plotly_chart(fig_fraud, use_container_width=True)

    with f2:
        fig_churn = px.histogram(
            filtered_cdr,
            x="Churn_Risk_Pct",
            color="Governorate",
            nbins=20,
            title="توزيع مؤشر احتمالية مغادرة المشتركين للشبكة (Churn Risk %)",
        )
        fig_churn.add_vline(x=70, line_dash="dash", line_color="red", annotation_text="عتبة التدخل 70%")
        st.plotly_chart(fig_churn, use_container_width=True)

    fraud_list = filtered_cdr[filtered_cdr["Fraud_Status"] == "اشتباه SIM Box 🚨"].sort_values(
        by="Estimated_Daily_Loss_USD", ascending=False
    )
    st.download_button(
        label="📥 تصدير قائمة أرقام SIM Box للحظر الفوري (CSV)",
        data=fraud_list.to_csv(index=False).encode("utf-8-sig"),
        file_name="Fraud_SIM_Box_Block_List.csv",
        mime="text/csv",
    )
    st.dataframe(
        fraud_list[
            [
                "MSISDN",
                "Governorate",
                "Outgoing_Calls_Hr",
                "Out_In_Ratio",
                "Churn_Risk_Pct",
                "Estimated_Daily_Loss_USD",
            ]
        ],
        use_container_width=True,
    )

with tab4:
    st.subheader("🤖 مساعد عمليات الشبكة الذكي (Agentic AI NOC Copilot)")
    quick_prompt = st.selectbox(
        "اختر سيناريو تحليلي فوري:",
        [
            "ما هي أخطر 5 مواقع تحتاج تدخلاً هندسياً فورياً الآن؟",
            "ولّد أوامر تنفيذ SON (MML/CLI) لتفريغ الازدحام عن أعلى خلية",
            "اعرض ملخص خطة توفير الطاقة والوقود للمحافظات المحددة",
            "قدّم تقريراً تنفيذياً سريعاً للإدارة حول الاحتيال وحماية الإيرادات",
        ],
    )

    if st.button("⚡ تشغيل تحليل الوكيل الذكي"):
        if "أخطر 5 مواقع" in quick_prompt:
            top5 = filtered_sites.sort_values(by="Health_Score", ascending=True).head(5)
            st.warning("تقرير الأولوية القصوى لفرق الـ NOC (بناءً على مؤشر الصحة SHI):")
            st.table(
                top5[
                    [
                        "Site_ID",
                        "Governorate",
                        "Health_Score",
                        "Root_Cause_RCA",
                        "MAPK_Agent_Decision",
                    ]
                ]
            )
        elif "أوامر تنفيذ SON" in quick_prompt:
            worst_cell = filtered_sites.sort_values(by="PRB_Utilization_Pct", ascending=False).iloc[0]
            st.code(
                f"""# Automated SON Execution Script for {worst_cell['Site_ID']} ({worst_cell['Governorate']})
# PRB Utilization: {worst_cell['PRB_Utilization_Pct']}% | Latency: {worst_cell['Latency_ms']} ms | Health Score: {worst_cell['Health_Score']}
MOD CELLMLB: LocalCellId=1, InterFreqLoadEvalPrd=5, LoadOffset=4;
MOD CELLHOPARACFG: LocalCellId=1, CellIndividualOffset=3;
MOD RETSUBUNIT: DevNo=1, Tilt={int(worst_cell['PRB_Utilization_Pct'] // 15)};""",
                language="bash",
            )
        elif "توفير الطاقة" in quick_prompt:
            low_load = int((filtered_sites["PRB_Utilization_Pct"] < 35).sum())
            avg_diesel = float(filtered_sites["Diesel_Liters_Day"].mean())
            st.success(
                f"تم تحديد **{low_load} موقعاً** مؤهلاً لتفعيل وضع السكون الليلي (`MIMO Micro-Sleep`). "
                f"متوسط استهلاك الديزل الحالي **{avg_diesel:.1f} لتر/يوم** للبرج، وتطبيق الجدولة الذكية يوفّر ما يقدر بـ **15%–20%** من الوقود."
            )
        else:
            st.info(
                f"تم رصد **{fraud_count} شريحة** بنمط `SIM Box` تسبب تسرباً مالياً يقدر بـ **${saved_revenue_monthly:,.0f} شهرياً**، "
                f"بالإضافة إلى **{high_churn_count} مشتركاً** لديهم مؤشر مغادرة مرتفع (`Churn >= 70%`) يُنصح باستهدافهم بباقات ولاء."
            )

with tab5:
    st.subheader("محاكي العائد المالي والاستثماري (Executive ROI Simulator)")
    s1, s2, s3 = st.columns(3)
    total_towers = s1.number_input("إجمالي عدد أبراج الشركة:", min_value=100, max_value=10000, value=1800, step=100)
    avg_fuel_cost_tower = s2.number_input("متوسط تكلفة الوقود والصيانة للبرج شهرياً ($):", min_value=100, max_value=5000, value=650, step=50)
    fuel_saving_pct = s3.slider("نسبة التوفير المتوقعة بالذكاء الاصطناعي (%):", min_value=10, max_value=30, value=18)

    annual_energy_savings = total_towers * avg_fuel_cost_tower * 12 * (fuel_saving_pct / 100.0)
    annual_fraud_recovery = saved_revenue_monthly * 12 * (total_towers / 200.0)
    total_annual_value = annual_energy_savings + annual_fraud_recovery

    r1, r2, r3 = st.columns(3)
    r1.success(f"**وفورات الطاقة والصيانة سنوياً:**\n\n### ${annual_energy_savings:,.0f}")
    r2.info(f"**الإيرادات المستردة من كشف الاحتيال سنوياً:**\n\n### ${annual_fraud_recovery:,.0f}")
    r3.warning(f"**إجمالي العائد المالي السنوي للشركة:**\n\n### ${total_annual_value:,.0f}")
