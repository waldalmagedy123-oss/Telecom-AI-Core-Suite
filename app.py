import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="Telecom AI-Core Suite | منصة الذكاء الاصطناعي للاتصالات",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #0f2027, #203a43, #2c5364);
            padding: 20px;
            border-radius: 12px;
            color: white;
            margin-bottom: 20px;
        }
    </style>
    <div class="main-header">
        <h2>📡 Telecom AI-Core Suite — المنصة الموحدة لإدارة الشبكات والطاقة وحماية الإيرادات</h2>
        <p>نظام ذكاء اصطناعي متكامل لتحسين أداء 4G/Broadband، الصيانة التنبؤية لطاقة الأبراج، وكشف الاحتيال في الزمن الحقيقي</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def generate_telecom_suite_data(seed: int = 42):
    np.random.seed(seed)
    governorates = ["صنعاء", "إب", "تعز", "عدن", "الحديدة"]
    n_sites = 200

    site_ids = [
        f"SITE_{gov[:2]}_{100 + i}"
        for i, gov in enumerate(np.random.choice(governorates, n_sites))
    ]
    gov_list = np.random.choice(governorates, n_sites)

    prb_util = np.round(np.random.uniform(25, 98, n_sites), 1)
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

    battery_soh = np.round(np.random.uniform(52, 99, n_sites), 1)
    bbu_temp = np.round(np.random.uniform(35, 76, n_sites), 1)
    diesel_liters_day = np.round(np.random.uniform(8, 45, n_sites), 1)
    solar_share_pct = np.round(np.random.uniform(20, 85, n_sites), 1)

    sites_df = pd.DataFrame(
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

    iso = IsolationForest(contamination=0.08, random_state=seed)
    features = ["PRB_Utilization_Pct", "Latency_ms", "Battery_SOH_Pct", "BBU_Temp_C"]
    sites_df["Anomaly_Flag"] = np.where(
        iso.fit_predict(sites_df[features]) == -1, "شذوذ حرج ⚠️", "طبيعي ✅"
    )

    def decide_action(r):
        if r["BBU_Temp_C"] >= 68 or r["Battery_SOH_Pct"] < 62:
            return "صيانة تنبؤية عاجلة (بطارية / تبريد BBU)"
        if r["PRB_Utilization_Pct"] > 85 and r["Latency_ms"] > 50:
            return "توجيه ترافيك آلي (CIO +3dB / Load Balancing)"
        if r["PRB_Utilization_Pct"] < 35:
            return "توفير طاقة ليلي (MIMO Micro-Sleep)"
        return "تشغيل مثالي مستقر"

    sites_df["MAPK_Agent_Decision"] = sites_df.apply(decide_action, axis=1)

    n_subs = 500
    sub_ids = [f"77{np.random.randint(1000000, 9999999)}" for _ in range(n_subs)]
    outgoing_calls_hr = np.random.poisson(3, n_subs)
    incoming_calls_hr = np.random.poisson(3, n_subs)
    unique_cells_visited = np.random.randint(1, 15, n_subs)
    call_duration_avg_sec = np.random.uniform(40, 240, n_subs)

    fraud_indices = np.random.choice(n_subs, 18, replace=False)
    outgoing_calls_hr[fraud_indices] = np.random.randint(45, 110, 18)
    incoming_calls_hr[fraud_indices] = np.random.choice([0, 1], 18)
    unique_cells_visited[fraud_indices] = 1
    call_duration_avg_sec[fraud_indices] = np.random.uniform(180, 420, 18)

    cdr_df = pd.DataFrame(
        {
            "MSISDN": sub_ids,
            "Governorate": np.random.choice(governorates, n_subs),
            "Outgoing_Calls_Hr": outgoing_calls_hr,
            "Incoming_Calls_Hr": incoming_calls_hr,
            "Unique_Cells_24h": unique_cells_visited,
            "Avg_Call_Sec": np.round(call_duration_avg_sec, 1),
        }
    )

    cdr_df["Out_In_Ratio"] = np.round(
        cdr_df["Outgoing_Calls_Hr"] / (cdr_df["Incoming_Calls_Hr"] + 0.5), 2
    )
    cdr_iso = IsolationForest(contamination=0.04, random_state=seed)
    cdr_feats = [
        "Outgoing_Calls_Hr",
        "Incoming_Calls_Hr",
        "Unique_Cells_24h",
        "Out_In_Ratio",
    ]
    cdr_df["Fraud_Status"] = np.where(
        cdr_iso.fit_predict(cdr_df[cdr_feats]) == -1,
        "اشتباه SIM Box 🚨",
        "مشترك طبيعي",
    )
    cdr_df["Estimated_Daily_Loss_USD"] = np.where(
        cdr_df["Fraud_Status"] == "اشتباه SIM Box 🚨",
        np.round(cdr_df["Outgoing_Calls_Hr"] * 2.4, 2),
        0.0,
    )

    return sites_df, cdr_df


sites_df, cdr_df = generate_telecom_suite_data()

st.sidebar.header("⚙️ لوحة التحكم والبيانات")
selected_gov = st.sidebar.multiselect(
    "تصفية حسب المحافظة:",
    options=sites_df["Governorate"].unique(),
    default=sites_df["Governorate"].unique(),
)

uploaded_kpi = st.sidebar.file_uploader("📂 رفع ملف KPIs حقيقي للشركة (CSV)", type=["csv"])
if uploaded_kpi is not None:
    try:
        custom_df = pd.read_csv(uploaded_kpi)
        required_cols = {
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
        if required_cols.issubset(set(custom_df.columns)):
            iso_custom = IsolationForest(contamination=0.08, random_state=42)
            custom_df["Anomaly_Flag"] = np.where(
                iso_custom.fit_predict(
                    custom_df[
                        ["PRB_Utilization_Pct", "Latency_ms", "Battery_SOH_Pct", "BBU_Temp_C"]
                    ]
                )
                == -1,
                "شذوذ حرج ⚠️",
                "طبيعي ✅",
            )
            custom_df["MAPK_Agent_Decision"] = custom_df.apply(
                lambda r: (
                    "صيانة تنبؤية عاجلة (بطارية / تبريد BBU)"
                    if (r["BBU_Temp_C"] >= 68 or r["Battery_SOH_Pct"] < 62)
                    else (
                        "توجيه ترافيك آلي (CIO +3dB / Load Balancing)"
                        if (r["PRB_Utilization_Pct"] > 85 and r["Latency_ms"] > 50)
                        else (
                            "توفير طاقة ليلي (MIMO Micro-Sleep)"
                            if r["PRB_Utilization_Pct"] < 35
                            else "تشغيل مثالي مستقر"
                        )
                    )
                ),
                axis=1,
            )
            sites_df = custom_df
            st.sidebar.success("تم تحميل بيانات الشركة وتحليلها بنجاح!")
        else:
            missing = sorted(list(required_cols - set(custom_df.columns)))
            st.sidebar.error(f"الملف ينقصه الأعمدة التالية: {', '.join(missing)}")
    except Exception as exc:
        st.sidebar.error(f"خطأ في قراءة الملف: {exc}")

filtered_sites = sites_df[sites_df["Governorate"].isin(selected_gov)]
filtered_cdr = cdr_df[cdr_df["Governorate"].isin(selected_gov)]

col1, col2, col3, col4 = st.columns(4)
congested_count = int((filtered_sites["PRB_Utilization_Pct"] > 85).sum())
maintenance_count = int(
    ((filtered_sites["BBU_Temp_C"] >= 68) | (filtered_sites["Battery_SOH_Pct"] < 62)).sum()
)
fraud_count = int((filtered_cdr["Fraud_Status"] == "اشتباه SIM Box 🚨").sum())
saved_revenue_monthly = float(filtered_cdr["Estimated_Daily_Loss_USD"].sum() * 30)

col1.metric("📶 خلايا مزدحمة (>85% PRB)", f"{congested_count} خلية", "تحتاج موازنة أحمال")
col2.metric("🔋 أبراج تحتاج صيانة تنبؤية", f"{maintenance_count} برج", "إنذار مبكر 48 ساعة")
col3.metric("🚨 شرائح SIM Box مكتشفة", f"{fraud_count} شريحة", "إيقاف فوري مقترح")
col4.metric("💰 الإيراد المحمي شهرياً", f"${saved_revenue_monthly:,.0f}", "+ وفورات الوقود")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1️⃣ تحسين الشبكة والاختناقات (RAN & QoE)",
        "2️⃣ طاقة الأبراج والصيانة التنبؤية (NOC Energy)",
        "3️⃣ كشف الاحتيال وحماية الإيرادات (Fraud AI)",
        "4️⃣ حاسبة العائد المالي للشركة (ROI Simulator)",
    ]
)

with tab1:
    st.subheader("تحليل الازدحام وقرارات وكيل الذكاء الاصطناعي (MAPK Agent)")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig_ran = px.scatter(
            filtered_sites,
            x="PRB_Utilization_Pct",
            y="Latency_ms",
            color="MAPK_Agent_Decision",
            size="Throughput_Mbps",
            hover_data=["Site_ID", "Governorate", "SINR_dB"],
            title="العلاقة بين استهلاك الموارد (PRB %) وزمن التأخير وقرارات الوكيل الآلي",
        )
        fig_ran.add_vline(
            x=85, line_dash="dash", line_color="red", annotation_text="عتبة الازدحام 85%"
        )
        st.plotly_chart(fig_ran, use_container_width=True)
    with c2:
        decision_counts = (
            filtered_sites["MAPK_Agent_Decision"].value_counts().reset_index()
        )
        decision_counts.columns = ["القرار الآلي", "عدد المواقع"]
        fig_pie = px.pie(
            decision_counts,
            names="القرار الآلي",
            values="عدد المواقع",
            hole=0.45,
            title="توزيع الإجراءات الذاتية لوكيل NOC",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("**قائمة المواقع ذات الأولوية للتدخل الهندسي الفوري:**")
    priority_sites = filtered_sites[filtered_sites["PRB_Utilization_Pct"] > 85].sort_values(
        by="PRB_Utilization_Pct", ascending=False
    )
    st.dataframe(
        priority_sites[
            [
                "Site_ID",
                "Governorate",
                "PRB_Utilization_Pct",
                "Latency_ms",
                "Throughput_Mbps",
                "MAPK_Agent_Decision",
            ]
        ],
        use_container_width=True,
    )

with tab2:
    st.subheader("مراقبة البطاريات وحرارة وحدات البث وتوفير الديزل")
    c1, c2 = st.columns(2)
    with c1:
        fig_energy = px.scatter(
            filtered_sites,
            x="Battery_SOH_Pct",
            y="BBU_Temp_C",
            color="Anomaly_Flag",
            hover_data=["Site_ID", "Governorate", "Diesel_Liters_Day"],
            title="خريطة المخاطر الحرارية وصحة البطاريات (SOH %) في الأبراج",
        )
        fig_energy.add_hline(
            y=68, line_dash="dash", line_color="crimson", annotation_text="خطر حرارة 68°C"
        )
        fig_energy.add_vline(
            x=62,
            line_dash="dash",
            line_color="orange",
            annotation_text="حد استبدال البطارية 62%",
        )
        st.plotly_chart(fig_energy, use_container_width=True)
    with c2:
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
            title="متوسط استهلاك الديزل اليومي لكل برج حسب المحافظة (لتر/يوم)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with tab3:
    st.subheader("محرك كشف تمرير المكالمات غير الشرعي (SIM Box) وتسرب الإيرادات")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig_fraud = px.scatter(
            filtered_cdr,
            x="Outgoing_Calls_Hr",
            y="Incoming_Calls_Hr",
            color="Fraud_Status",
            size="Out_In_Ratio",
            hover_data=[
                "MSISDN",
                "Governorate",
                "Unique_Cells_24h",
                "Estimated_Daily_Loss_USD",
            ],
            title="كشف السلوك الشاذ للمكالمات (مكالمات صادرة كثيفة مقابل صفر مكالمات واردة)",
        )
        st.plotly_chart(fig_fraud, use_container_width=True)
    with c2:
        fraud_list = filtered_cdr[filtered_cdr["Fraud_Status"] == "اشتباه SIM Box 🚨"].sort_values(
            by="Estimated_Daily_Loss_USD", ascending=False
        )
        st.markdown("**الشرائح المكتشفة عالية الخطورة (مرشحة للحظر الفوري):**")
        st.dataframe(
            fraud_list[
                [
                    "MSISDN",
                    "Governorate",
                    "Outgoing_Calls_Hr",
                    "Out_In_Ratio",
                    "Estimated_Daily_Loss_USD",
                ]
            ],
            use_container_width=True,
        )

with tab4:
    st.subheader("محاكي العائد على الاستثمار (ROI) للإدارة المالية والتنفيذية")
    st.write("أدخل أرقام الشركة الفعلية لحساب الوفورات السنوية المتوقعة من تشغيل المنصة:")
    s1, s2, s3 = st.columns(3)
    total_towers = s1.number_input(
        "إجمالي عدد أبراج الشركة:", min_value=100, max_value=10000, value=1800, step=100
    )
    avg_fuel_cost_tower = s2.number_input(
        "متوسط تكلفة الوقود والصيانة للبرج شهرياً ($):",
        min_value=100,
        max_value=5000,
        value=650,
        step=50,
    )
    fuel_saving_pct = s3.slider(
        "نسبة التوفير المتوقعة بالذكاء الاصطناعي (%):",
        min_value=10,
        max_value=30,
        value=18,
    )

    annual_energy_savings = (
        total_towers * avg_fuel_cost_tower * 12 * (fuel_saving_pct / 100.0)
    )
    annual_fraud_recovery = saved_revenue_monthly * 12 * (total_towers / 200.0)
    total_annual_value = annual_energy_savings + annual_fraud_recovery

    r1, r2, r3 = st.columns(3)
    r1.success(f"**وفورات الطاقة والصيانة سنوياً:**\n\n### ${annual_energy_savings:,.0f}")
    r2.info(f"**الإيرادات المستردة من كشف الاحتيال سنوياً:**\n\n### ${annual_fraud_recovery:,.0f}")
    r3.warning(f"**إجمالي العائد المالي السنوي للشركة:**\n\n### ${total_annual_value:,.0f}")
      
