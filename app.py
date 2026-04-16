import os
from io import BytesIO
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from gtts import gTTS
from streamlit_geolocation import streamlit_geolocation
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="MediTrack Analytics Dashboard",
    page_icon="🏥",
    layout="wide"
)

# -------------------------------------------------
# Configuration
# -------------------------------------------------
DATA_FILE = "meditrack_appointments.csv"
AUDIT_FILE = "audit_log.csv"
VOICE_DIR = "voice_responses"
VALID_STATUSES = ["completed", "cancelled", "no-show"]
VALID_HOURS = [9, 10, 11, 12, 14, 15, 16, 17, 18]
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

CITY_COORDS = {
    "Karachi": {"lat": 24.8607, "lon": 67.0011},
    "Lahore": {"lat": 31.5204, "lon": 74.3587},
    "Islamabad": {"lat": 33.6844, "lon": 73.0479},
    "Peshawar": {"lat": 34.0151, "lon": 71.5249},
    "Multan": {"lat": 30.1575, "lon": 71.5249},
}

VOICE_QUESTIONS = [
    "How would you rate your appointment experience today?",
    "Did the doctor arrive on time?",
    "Was the clinic environment clean and comfortable?",
    "Would you recommend this clinic to others?",
    "Please describe any issue you faced during your visit."
]

VOICE_ASSISTANT_PROMPTS = [
    "Welcome to MediTrack. How can I help you today?",
    "Please tell me how your clinic experience was.",
    "Do you want to share feedback about your appointment?",
    "Would you like to report any issue in your current location?"
]

# -------------------------------------------------
# Custom Styling
# -------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b132b, #1c2541, #3a506b);
    color: white;
}
section[data-testid="stSidebar"] {
    background: rgba(0, 0, 0, 0.35);
}
h1, h2, h3, h4, h5, h6, p, label, div, span {
    color: white !important;
}
.insight-box {
    background: rgba(255,255,255,0.08);
    padding: 14px;
    border-left: 5px solid #00d4ff;
    border-radius: 12px;
    margin-top: 8px;
    margin-bottom: 8px;
}
.small-note {
    font-size: 13px;
    opacity: 0.9;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Utilities
# -------------------------------------------------
def ensure_audit_file():
    if not os.path.exists(AUDIT_FILE):
        audit_df = pd.DataFrame(columns=[
            "timestamp",
            "action",
            "appointment_id",
            "doctor_name",
            "department",
            "city",
            "status",
            "note"
        ])
        audit_df.to_csv(AUDIT_FILE, index=False)

def ensure_voice_dir():
    os.makedirs(VOICE_DIR, exist_ok=True)

@st.cache_data
def load_data():
    df_local = pd.read_csv(DATA_FILE)
    df_local["appointment_date"] = pd.to_datetime(df_local["appointment_date"])
    return df_local

@st.cache_data
def load_audit_log():
    ensure_audit_file()
    return pd.read_csv(AUDIT_FILE)

def save_data(dataframe):
    df_to_save = dataframe.copy()
    df_to_save["appointment_date"] = pd.to_datetime(df_to_save["appointment_date"]).dt.date
    df_to_save.to_csv(DATA_FILE, index=False)
    st.cache_data.clear()
    st.cache_resource.clear()

def log_action(action, appointment_id, doctor_name="", department="", city="", status="", note=""):
    ensure_audit_file()
    log_row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "appointment_id": appointment_id,
        "doctor_name": doctor_name,
        "department": department,
        "city": city,
        "status": status,
        "note": note
    }])

    if os.path.exists(AUDIT_FILE):
        existing = pd.read_csv(AUDIT_FILE)
        updated = pd.concat([existing, log_row], ignore_index=True)
    else:
        updated = log_row

    updated.to_csv(AUDIT_FILE, index=False)
    st.cache_data.clear()

def validate_appointment_inputs(doctor_name, clinic_name, consultation_fee, appointment_hour, status):
    errors = []

    if not str(doctor_name).strip():
        errors.append("Doctor name cannot be empty.")
    if not str(clinic_name).strip():
        errors.append("Clinic name cannot be empty.")
    if int(consultation_fee) < 0:
        errors.append("Consultation fee cannot be negative.")
    if int(appointment_hour) not in VALID_HOURS:
        errors.append("Appointment hour is invalid.")
    if status not in VALID_STATUSES:
        errors.append("Status is invalid.")

    return errors

def save_voice_response(audio_bytes, question_text):
    ensure_voice_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_question = "".join(
        c for c in question_text[:40] if c.isalnum() or c in (" ", "_", "-")
    ).strip()
    safe_question = safe_question.replace(" ", "_") if safe_question else "response"
    filename = os.path.join(VOICE_DIR, f"{timestamp}_{safe_question}.wav")

    with open(filename, "wb") as f:
        f.write(audio_bytes)

    return filename

def build_map_dataframe(source_df):
    city_map = pd.DataFrame.from_dict(CITY_COORDS, orient="index").reset_index()
    city_map.columns = ["city", "lat", "lon"]

    city_summary = source_df.groupby("city", as_index=False).agg(
        appointments=("appointment_id", "count"),
        revenue=("revenue", "sum"),
        no_shows=("is_no_show", "sum"),
        clinics=("clinic_name", "nunique")
    )

    map_df = city_summary.merge(city_map, on="city", how="left")
    return map_df.dropna(subset=["lat", "lon"])

def text_to_speech_bytes(text, lang="en"):
    mp3_buffer = BytesIO()
    tts = gTTS(text=text, lang=lang)
    tts.write_to_fp(mp3_buffer)
    mp3_buffer.seek(0)
    return mp3_buffer

def get_live_location_df(location_data):
    if not location_data:
        return pd.DataFrame()

    latitude = location_data.get("latitude")
    longitude = location_data.get("longitude")

    if latitude is None or longitude is None:
        return pd.DataFrame()

    return pd.DataFrame({
        "lat": [latitude],
        "lon": [longitude]
    })

# -------------------------------------------------
# Load Main Data
# -------------------------------------------------
df = load_data()

# -------------------------------------------------
# Title
# -------------------------------------------------
st.title("🏥 MediTrack Healthcare Analytics Dashboard")
st.write(
    "Advanced healthcare analytics for operational monitoring, revenue intelligence, "
    "doctor performance, no-show prediction, appointment CRUD management, map tracking, "
    "voice response capture, and live location support."
)

# -------------------------------------------------
# Sidebar Filters
# -------------------------------------------------
page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Department & Doctor Performance",
        "Appointment Trends",
        "No-Show Prediction",
        "Advanced Insights",
        "Map Tracker",
        "CRUD Operations",
        "Voice Response",
        "Voice + Live Location"
    ]
)

city_filter = st.sidebar.multiselect(
    "Filter by City",
    sorted(df["city"].dropna().unique()),
    default=sorted(df["city"].dropna().unique())
)

dept_filter = st.sidebar.multiselect(
    "Filter by Department",
    sorted(df["department"].dropna().unique()),
    default=sorted(df["department"].dropna().unique())
)

seniority_filter = st.sidebar.multiselect(
    "Filter by Seniority",
    sorted(df["seniority"].dropna().unique()),
    default=sorted(df["seniority"].dropna().unique())
)

status_filter = st.sidebar.multiselect(
    "Filter by Status",
    sorted(df["status"].dropna().unique()),
    default=sorted(df["status"].dropna().unique())
)

filtered_df = df[
    (df["city"].isin(city_filter)) &
    (df["department"].isin(dept_filter)) &
    (df["seniority"].isin(seniority_filter)) &
    (df["status"].isin(status_filter))
].copy()

csv = filtered_df.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    "Download Filtered CSV",
    csv,
    "meditrack_filtered.csv",
    "text/csv"
)

# -------------------------------------------------
# Reusable Metrics
# -------------------------------------------------
total_appointments = len(filtered_df)
completed = (filtered_df["status"] == "completed").sum()
cancelled = (filtered_df["status"] == "cancelled").sum()
no_shows = (filtered_df["status"] == "no-show").sum()
total_revenue = filtered_df["revenue"].sum()

completion_rate = (completed / total_appointments * 100) if total_appointments else 0
no_show_rate = (no_shows / total_appointments * 100) if total_appointments else 0
cancel_rate = (cancelled / total_appointments * 100) if total_appointments else 0
returning_rate = (filtered_df["is_returning"].mean() * 100) if total_appointments else 0

# -------------------------------------------------
# ML Model
# -------------------------------------------------
@st.cache_resource
def train_model(dataframe):
    features = ["appointment_hour", "department", "weekday", "is_returning", "city"]
    X = dataframe[features]
    y = dataframe["is_no_show"]

    categorical = ["department", "weekday", "city"]
    numeric = ["appointment_hour", "is_returning"]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42, n_estimators=120))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)

    metrics = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm
    }

    return model, metrics

model, metrics = train_model(df)

# -------------------------------------------------
# Executive Overview
# -------------------------------------------------
if page == "Executive Overview":
    st.subheader("Executive Overview")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Appointments", total_appointments)
    c2.metric("Completed", completed)
    c3.metric("Cancelled", cancelled)
    c4.metric("No-Shows", no_shows)
    c5.metric("Revenue (PKR)", f"{int(total_revenue):,}")

    c6, c7, c8, c9 = st.columns(4)
    c6.metric("Completion Rate", f"{completion_rate:.1f}%")
    c7.metric("No-Show Rate", f"{no_show_rate:.1f}%")
    c8.metric("Cancellation Rate", f"{cancel_rate:.1f}%")
    c9.metric("Returning Patients", f"{returning_rate:.1f}%")

    city_rev = (
        filtered_df.groupby("city", as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
    )

    fig_city = px.bar(
        city_rev,
        x="city",
        y="revenue",
        color="revenue",
        title="Revenue by City"
    )
    st.plotly_chart(fig_city, use_container_width=True)

    dept_perf = filtered_df.groupby("department", as_index=False).agg(
        appointments=("appointment_id", "count"),
        revenue=("revenue", "sum"),
        no_show_rate=("is_no_show", "mean")
    )
    dept_perf["no_show_rate"] = (dept_perf["no_show_rate"] * 100).round(2)

    st.subheader("Department Performance")
    st.dataframe(dept_perf, use_container_width=True)

    if not city_rev.empty:
        top_city = city_rev.iloc[0]["city"]
        top_city_rev = int(city_rev.iloc[0]["revenue"])
    else:
        top_city = "N/A"
        top_city_rev = 0

    underperforming = dept_perf.sort_values("no_show_rate", ascending=False).head(1)
    if not underperforming.empty and underperforming.iloc[0]["no_show_rate"] > 12:
        st.warning(
            f"Underperforming department alert: {underperforming.iloc[0]['department']} "
            f"has a no-show rate of {underperforming.iloc[0]['no_show_rate']}%."
        )

    st.markdown("### Executive Insight Engine")
    st.markdown(f"""
    <div class="insight-box">
    <b>Top Revenue City:</b> {top_city} generated PKR {top_city_rev:,}.<br>
    <b>Overall Completion Rate:</b> {completion_rate:.1f}%<br>
    <b>Overall No-Show Rate:</b> {no_show_rate:.1f}%<br>
    <b>Recommendation:</b> Strengthen reminders for departments and cities with weaker attendance patterns.
    </div>
    """, unsafe_allow_html=True)

# -------------------------------------------------
# Department & Doctor Performance
# -------------------------------------------------
elif page == "Department & Doctor Performance":
    st.subheader("Department & Doctor Performance")

    dept_noshow = filtered_df.groupby("department", as_index=False)["is_no_show"].mean()
    dept_noshow["no_show_rate_pct"] = (dept_noshow["is_no_show"] * 100).round(2)

    fig_dept = px.bar(
        dept_noshow,
        x="department",
        y="no_show_rate_pct",
        title="No-Show Rate by Department (%)",
        color="no_show_rate_pct"
    )
    st.plotly_chart(fig_dept, use_container_width=True)

    doctor_perf = filtered_df.groupby(["doctor_name", "department", "city"], as_index=False).agg(
        appointments=("appointment_id", "count"),
        no_show_rate=("is_no_show", "mean"),
        revenue=("revenue", "sum"),
        avg_fee=("consultation_fee", "mean"),
        completed_count=("status", lambda x: (x == "completed").sum())
    )

    doctor_perf["no_show_rate"] = (doctor_perf["no_show_rate"] * 100).round(2)
    doctor_perf["productivity_index"] = (
        (doctor_perf["completed_count"] * 0.5) +
        (doctor_perf["revenue"] / 10000 * 0.3) +
        ((100 - doctor_perf["no_show_rate"]) * 0.2)
    ).round(2)

    st.subheader("Doctors with Highest No-Show Rates")
    st.dataframe(
        doctor_perf.sort_values("no_show_rate", ascending=False).head(15),
        use_container_width=True
    )

    st.subheader("Doctor Productivity Index")
    top_productive = doctor_perf.sort_values("productivity_index", ascending=False).head(10)
    fig_prod = px.bar(
        top_productive,
        x="doctor_name",
        y="productivity_index",
        color="productivity_index",
        title="Top 10 Doctors by Productivity Index"
    )
    st.plotly_chart(fig_prod, use_container_width=True)

    st.subheader("Top Doctors by Revenue")
    top_doctors_revenue = doctor_perf.sort_values("revenue", ascending=False).head(10)
    fig_doc_rev = px.bar(
        top_doctors_revenue,
        x="doctor_name",
        y="revenue",
        color="revenue",
        title="Top 10 Doctors by Revenue"
    )
    st.plotly_chart(fig_doc_rev, use_container_width=True)

    risky_doctor = doctor_perf.sort_values("no_show_rate", ascending=False).head(1)
    if not risky_doctor.empty and risky_doctor.iloc[0]["no_show_rate"] > 20:
        st.error(
            f"Doctor alert: {risky_doctor.iloc[0]['doctor_name']} has a very high no-show rate "
            f"of {risky_doctor.iloc[0]['no_show_rate']}%."
        )

# -------------------------------------------------
# Appointment Trends
# -------------------------------------------------
elif page == "Appointment Trends":
    st.subheader("Appointment Trends")

    monthly = filtered_df.groupby("month", as_index=False)["appointment_id"].count()
    monthly = monthly.rename(columns={"appointment_id": "appointments"})

    fig_month = px.line(
        monthly,
        x="month",
        y="appointments",
        markers=True,
        title="Monthly Appointment Volume"
    )
    st.plotly_chart(fig_month, use_container_width=True)

    monthly_rev = filtered_df.groupby("month", as_index=False)["revenue"].sum()
    monthly_rev["forecast_revenue"] = (
        monthly_rev["revenue"].rolling(3, min_periods=1).mean().round(0)
    )

    fig_forecast = px.line(
        monthly_rev,
        x="month",
        y=["revenue", "forecast_revenue"],
        markers=True,
        title="Revenue and Simple Forecast Trend"
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    weekday_df = filtered_df.groupby("weekday", as_index=False)["appointment_id"].count()
    weekday_df["weekday"] = pd.Categorical(
        weekday_df["weekday"],
        categories=WEEKDAY_ORDER,
        ordered=True
    )
    weekday_df = weekday_df.sort_values("weekday")

    fig_weekday = px.bar(
        weekday_df,
        x="weekday",
        y="appointment_id",
        title="Appointments by Day of Week",
        color="appointment_id"
    )
    st.plotly_chart(fig_weekday, use_container_width=True)

    heat = filtered_df.groupby(["weekday", "appointment_hour"], as_index=False)["appointment_id"].count()
    heat["weekday"] = pd.Categorical(
        heat["weekday"],
        categories=WEEKDAY_ORDER,
        ordered=True
    )
    heat = heat.sort_values(["weekday", "appointment_hour"])

    fig_heat = px.density_heatmap(
        heat,
        x="appointment_hour",
        y="weekday",
        z="appointment_id",
        histfunc="sum",
        title="Appointment Volume Heatmap"
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    status_counts = filtered_df["status"].value_counts().reset_index()
    status_counts.columns = ["status", "count"]
    fig_status = px.pie(
        status_counts,
        names="status",
        values="count",
        title="Appointment Status Distribution"
    )
    st.plotly_chart(fig_status, use_container_width=True)

# -------------------------------------------------
# No-Show Prediction
# -------------------------------------------------
elif page == "No-Show Prediction":
    st.subheader("No-Show Prediction")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    c2.metric("Precision", f"{metrics['precision']:.2%}")
    c3.metric("Recall", f"{metrics['recall']:.2%}")
    c4.metric("F1-Score", f"{metrics['f1']:.2%}")

    st.markdown("### Predict No-Show Likelihood")

    col1, col2, col3 = st.columns(3)
    city = col1.selectbox("City", sorted(df["city"].dropna().unique()))
    department = col2.selectbox("Department", sorted(df["department"].dropna().unique()))
    weekday = col3.selectbox("Day of Week", WEEKDAY_ORDER)

    col4, col5 = st.columns(2)
    appointment_hour = col4.slider("Appointment Hour", 9, 18, 11)
    patient_type = col5.selectbox("Patient Type", ["New", "Returning"])

    input_df = pd.DataFrame([{
        "appointment_hour": appointment_hour,
        "department": department,
        "weekday": weekday,
        "is_returning": 1 if patient_type == "Returning" else 0,
        "city": city
    }])

    prob = model.predict_proba(input_df)[0][1]
    patient_risk_score = round(prob * 100, 1)

    st.metric("Patient Risk Score", f"{patient_risk_score}/100")

    if prob >= 0.50:
        st.error(f"High no-show risk: {prob:.1%}")
        st.info("Recommended action: send SMS + WhatsApp + phone call reminder.")
    elif prob >= 0.25:
        st.warning(f"Moderate no-show risk: {prob:.1%}")
        st.info("Recommended action: send strong reminder 24 hours before appointment.")
    else:
        st.success(f"Low no-show risk: {prob:.1%}")
        st.info("Recommended action: standard reminder is enough.")

    classifier = model.named_steps["classifier"]
    encoded_columns = model.named_steps["preprocessor"].get_feature_names_out()
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "feature": encoded_columns,
        "importance": importances
    }).sort_values("importance", ascending=False).head(10)

    st.markdown("### Top Feature Importance")
    fig_imp = px.bar(
        importance_df,
        x="importance",
        y="feature",
        orientation="h",
        title="Top 10 Features Influencing No-Show Prediction"
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("### Confusion Matrix")
    cm = metrics["confusion_matrix"]
    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )
    fig_cm = px.imshow(
        cm_df,
        text_auto=True,
        aspect="auto",
        title="Confusion Matrix"
    )
    st.plotly_chart(fig_cm, use_container_width=True)

# -------------------------------------------------
# Advanced Insights
# -------------------------------------------------
elif page == "Advanced Insights":
    st.subheader("Advanced Insights")

    clinic_eff = filtered_df.groupby(["clinic_name", "city"], as_index=False).agg(
        appointments=("appointment_id", "count"),
        completed=("status", lambda x: (x == "completed").sum()),
        no_shows=("status", lambda x: (x == "no-show").sum()),
        revenue=("revenue", "sum")
    )

    clinic_eff["completion_rate"] = np.where(
        clinic_eff["appointments"] > 0,
        clinic_eff["completed"] / clinic_eff["appointments"] * 100,
        0
    )

    max_revenue = clinic_eff["revenue"].max() if not clinic_eff.empty else 1
    if max_revenue == 0:
        max_revenue = 1

    clinic_eff["clinic_efficiency_score"] = (
        clinic_eff["completion_rate"] * 0.5 +
        (clinic_eff["revenue"] / max_revenue * 100) * 0.3 +
        ((1 - (clinic_eff["no_shows"] / clinic_eff["appointments"].replace(0, 1))) * 100) * 0.2
    ).round(2)

    st.markdown("### Clinic Efficiency Score")
    fig_clinic = px.bar(
        clinic_eff.sort_values("clinic_efficiency_score", ascending=False).head(10),
        x="clinic_name",
        y="clinic_efficiency_score",
        color="clinic_efficiency_score",
        title="Top Clinics by Efficiency Score"
    )
    st.plotly_chart(fig_clinic, use_container_width=True)

    retention_df = filtered_df.groupby("city", as_index=False)["is_returning"].mean()
    retention_df["returning_rate_pct"] = (retention_df["is_returning"] * 100).round(2)

    st.markdown("### Patient Retention Analytics")
    fig_ret = px.bar(
        retention_df,
        x="city",
        y="returning_rate_pct",
        color="returning_rate_pct",
        title="Returning Patient Rate by City"
    )
    st.plotly_chart(fig_ret, use_container_width=True)

    risk_hour = filtered_df.groupby("appointment_hour", as_index=False)["is_no_show"].mean()
    risk_hour["risk_pct"] = (risk_hour["is_no_show"] * 100).round(2)

    st.markdown("### No-Show Risk by Appointment Hour")
    fig_risk_hour = px.line(
        risk_hour,
        x="appointment_hour",
        y="risk_pct",
        markers=True,
        title="No-Show Risk by Appointment Hour"
    )
    st.plotly_chart(fig_risk_hour, use_container_width=True)

    dept_bubble = filtered_df.groupby("department", as_index=False).agg(
        revenue=("revenue", "sum"),
        no_show_rate=("is_no_show", "mean"),
        appointments=("appointment_id", "count")
    )
    dept_bubble["no_show_rate"] = dept_bubble["no_show_rate"] * 100

    st.markdown("### Department Revenue vs No-Show Risk")
    fig_bubble = px.scatter(
        dept_bubble,
        x="revenue",
        y="no_show_rate",
        size="appointments",
        color="department",
        hover_name="department",
        title="Department Revenue vs No-Show Rate"
    )
    st.plotly_chart(fig_bubble, use_container_width=True)

    if not clinic_eff.empty and not retention_df.empty and not risk_hour.empty:
        best_clinic = clinic_eff.sort_values("clinic_efficiency_score", ascending=False).head(1)
        best_city_retention = retention_df.sort_values("returning_rate_pct", ascending=False).head(1)
        highest_risk_hour = risk_hour.sort_values("risk_pct", ascending=False).head(1)

        st.markdown("### Management Summary Engine")
        st.markdown(f"""
        <div class="insight-box">
        <b>Best Clinic:</b> {best_clinic.iloc[0]['clinic_name']} with efficiency score {best_clinic.iloc[0]['clinic_efficiency_score']}.<br>
        <b>Best Patient Retention City:</b> {best_city_retention.iloc[0]['city']} with returning rate {best_city_retention.iloc[0]['returning_rate_pct']}%.<br>
        <b>Highest Risk Appointment Hour:</b> {int(highest_risk_hour.iloc[0]['appointment_hour'])}:00 with no-show risk {highest_risk_hour.iloc[0]['risk_pct']}%.<br>
        <b>Recommendation:</b> Allocate stronger reminder strategies to high-risk time slots and low-efficiency clinics.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Not enough filtered data available to generate advanced summary insights.")

# -------------------------------------------------
# Map Tracker
# -------------------------------------------------
elif page == "Map Tracker":
    st.subheader("Map Tracker")
    st.write("Track MediTrack city activity, clinic coverage, appointments, and revenue on a map.")

    map_df = build_map_dataframe(filtered_df)

    if map_df.empty:
        st.info("No mappable city data available for the current filters.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mapped Cities", int(map_df["city"].nunique()))
        c2.metric("Mapped Clinics", int(map_df["clinics"].sum()))
        c3.metric("Mapped Appointments", int(map_df["appointments"].sum()))
        c4.metric("Mapped Revenue", f"PKR {int(map_df['revenue'].sum()):,}")

        st.markdown("### City Map")
        st.map(map_df[["lat", "lon"]], zoom=4, use_container_width=True)

        st.markdown("### City Activity Table")
        display_map_df = map_df.copy()
        display_map_df["revenue"] = display_map_df["revenue"].astype(int)
        display_map_df["no_shows"] = display_map_df["no_shows"].astype(int)
        display_map_df["appointments"] = display_map_df["appointments"].astype(int)
        display_map_df["clinics"] = display_map_df["clinics"].astype(int)

        st.dataframe(
            display_map_df[["city", "appointments", "revenue", "no_shows", "clinics", "lat", "lon"]],
            use_container_width=True
        )

        st.markdown("### Revenue by Location")
        fig_map_rev = px.scatter_mapbox(
            map_df,
            lat="lat",
            lon="lon",
            size="revenue",
            color="appointments",
            hover_name="city",
            hover_data={
                "revenue": True,
                "appointments": True,
                "no_shows": True,
                "clinics": True,
                "lat": False,
                "lon": False
            },
            zoom=4,
            height=500,
            title="Revenue and Appointment Intensity by City"
        )
        fig_map_rev.update_layout(mapbox_style="open-street-map")
        st.plotly_chart(fig_map_rev, use_container_width=True)

        st.markdown("### Map Insight")
        top_map_city = map_df.sort_values("revenue", ascending=False).iloc[0]
        st.markdown(f"""
        <div class="insight-box">
        <b>Top City on Map:</b> {top_map_city['city']}<br>
        <b>Appointments:</b> {int(top_map_city['appointments'])}<br>
        <b>Revenue:</b> PKR {int(top_map_city['revenue']):,}<br>
        <b>No-Shows:</b> {int(top_map_city['no_shows'])}<br>
        <b>Recommendation:</b> Prioritize high-volume cities for resource planning and targeted reminder campaigns.
        </div>
        """, unsafe_allow_html=True)

# -------------------------------------------------
# CRUD Operations
# -------------------------------------------------
elif page == "CRUD Operations":
    st.subheader("CRUD Operations for Appointments")
    st.write("Manage appointment records with Create, Read, Update, Delete, query-based search, and audit tracking.")

    crud_tab1, crud_tab2, crud_tab3, crud_tab4, crud_tab5, crud_tab6 = st.tabs(
        ["Create", "Read / Query", "Update", "Delete", "SQL-like Query", "Audit Log"]
    )

    with crud_tab1:
        st.markdown("### Create New Appointment")

        with st.form("create_form"):
            patient_id = st.number_input("Patient ID", min_value=1, step=1)
            doctor_id = st.number_input("Doctor ID", min_value=1, step=1)
            doctor_name = st.text_input("Doctor Name")
            city = st.selectbox("City", sorted(df["city"].dropna().unique()))
            clinic_name = st.text_input("Clinic Name")
            department = st.selectbox("Department", sorted(df["department"].dropna().unique()))
            seniority = st.selectbox("Seniority", sorted(df["seniority"].dropna().unique()))
            consultation_fee = st.number_input("Consultation Fee", min_value=0, step=100)
            appointment_date = st.date_input("Appointment Date")
            appointment_hour = st.selectbox("Appointment Hour", VALID_HOURS)
            is_returning = st.selectbox("Patient Type", ["New", "Returning"])
            status = st.selectbox("Status", VALID_STATUSES)

            submitted = st.form_submit_button("Add Appointment")

            if submitted:
                validation_errors = validate_appointment_inputs(
                    doctor_name=doctor_name,
                    clinic_name=clinic_name,
                    consultation_fee=consultation_fee,
                    appointment_hour=appointment_hour,
                    status=status
                )

                if validation_errors:
                    for err in validation_errors:
                        st.error(err)
                else:
                    new_id = int(df["appointment_id"].max()) + 1 if not df.empty else 1
                    weekday = pd.to_datetime(appointment_date).strftime("%A")
                    month = pd.to_datetime(appointment_date).strftime("%Y-%m")
                    is_returning_val = 1 if is_returning == "Returning" else 0
                    revenue = int(consultation_fee) if status == "completed" else 0
                    is_no_show = 1 if status == "no-show" else 0

                    new_row = pd.DataFrame([{
                        "appointment_id": new_id,
                        "patient_id": int(patient_id),
                        "doctor_id": int(doctor_id),
                        "doctor_name": doctor_name.strip(),
                        "city": city,
                        "clinic_name": clinic_name.strip(),
                        "department": department,
                        "seniority": seniority,
                        "consultation_fee": int(consultation_fee),
                        "appointment_date": pd.to_datetime(appointment_date),
                        "month": month,
                        "weekday": weekday,
                        "appointment_hour": int(appointment_hour),
                        "is_returning": is_returning_val,
                        "status": status,
                        "revenue": revenue,
                        "is_no_show": is_no_show
                    }])

                    updated_df = pd.concat([df, new_row], ignore_index=True)
                    save_data(updated_df)
                    log_action(
                        action="CREATE",
                        appointment_id=new_id,
                        doctor_name=doctor_name.strip(),
                        department=department,
                        city=city,
                        status=status,
                        note="New appointment added"
                    )
                    st.success(f"Appointment {new_id} added successfully.")
                    st.rerun()

    with crud_tab2:
        st.markdown("### Read and Search Appointments")

        search_col1, search_col2, search_col3 = st.columns(3)
        query_city = search_col1.selectbox(
            "Query by City",
            ["All"] + sorted(df["city"].dropna().unique().tolist())
        )
        query_department = search_col2.selectbox(
            "Query by Department",
            ["All"] + sorted(df["department"].dropna().unique().tolist())
        )
        query_status = search_col3.selectbox(
            "Query by Status",
            ["All"] + sorted(df["status"].dropna().unique().tolist())
        )

        query_df = df.copy()

        if query_city != "All":
            query_df = query_df[query_df["city"] == query_city]
        if query_department != "All":
            query_df = query_df[query_df["department"] == query_department]
        if query_status != "All":
            query_df = query_df[query_df["status"] == query_status]

        st.write(f"Showing {len(query_df)} records")
        st.dataframe(query_df.sort_values("appointment_id", ascending=False), use_container_width=True)

    with crud_tab3:
        st.markdown("### Update Appointment")

        appointment_ids = sorted(df["appointment_id"].unique().tolist())
        if appointment_ids:
            selected_id = st.selectbox("Select Appointment ID to Update", appointment_ids)
            selected_row = df[df["appointment_id"] == selected_id].iloc[0]

            with st.form("update_form"):
                up_patient_id = st.number_input("Patient ID", min_value=1, step=1, value=int(selected_row["patient_id"]))
                up_doctor_id = st.number_input("Doctor ID", min_value=1, step=1, value=int(selected_row["doctor_id"]))
                up_doctor_name = st.text_input("Doctor Name", value=str(selected_row["doctor_name"]))
                up_city = st.selectbox(
                    "City",
                    sorted(df["city"].dropna().unique()),
                    index=sorted(df["city"].dropna().unique()).index(selected_row["city"])
                )
                up_clinic_name = st.text_input("Clinic Name", value=str(selected_row["clinic_name"]))
                up_department = st.selectbox(
                    "Department",
                    sorted(df["department"].dropna().unique()),
                    index=sorted(df["department"].dropna().unique()).index(selected_row["department"])
                )
                up_seniority = st.selectbox(
                    "Seniority",
                    sorted(df["seniority"].dropna().unique()),
                    index=sorted(df["seniority"].dropna().unique()).index(selected_row["seniority"])
                )
                up_fee = st.number_input("Consultation Fee", min_value=0, step=100, value=int(selected_row["consultation_fee"]))
                up_date = st.date_input("Appointment Date", value=pd.to_datetime(selected_row["appointment_date"]).date())
                up_hour = st.selectbox(
                    "Appointment Hour",
                    VALID_HOURS,
                    index=VALID_HOURS.index(int(selected_row["appointment_hour"]))
                )
                up_is_returning = st.selectbox(
                    "Patient Type",
                    ["New", "Returning"],
                    index=1 if int(selected_row["is_returning"]) == 1 else 0
                )
                up_status = st.selectbox(
                    "Status",
                    VALID_STATUSES,
                    index=VALID_STATUSES.index(selected_row["status"])
                )

                update_submitted = st.form_submit_button("Update Appointment")

                if update_submitted:
                    validation_errors = validate_appointment_inputs(
                        doctor_name=up_doctor_name,
                        clinic_name=up_clinic_name,
                        consultation_fee=up_fee,
                        appointment_hour=up_hour,
                        status=up_status
                    )

                    if validation_errors:
                        for err in validation_errors:
                            st.error(err)
                    else:
                        idx = df[df["appointment_id"] == selected_id].index[0]
                        weekday = pd.to_datetime(up_date).strftime("%A")
                        month = pd.to_datetime(up_date).strftime("%Y-%m")
                        is_returning_val = 1 if up_is_returning == "Returning" else 0
                        revenue = int(up_fee) if up_status == "completed" else 0
                        is_no_show = 1 if up_status == "no-show" else 0

                        updated_df = df.copy()
                        updated_df.loc[idx, "patient_id"] = int(up_patient_id)
                        updated_df.loc[idx, "doctor_id"] = int(up_doctor_id)
                        updated_df.loc[idx, "doctor_name"] = up_doctor_name.strip()
                        updated_df.loc[idx, "city"] = up_city
                        updated_df.loc[idx, "clinic_name"] = up_clinic_name.strip()
                        updated_df.loc[idx, "department"] = up_department
                        updated_df.loc[idx, "seniority"] = up_seniority
                        updated_df.loc[idx, "consultation_fee"] = int(up_fee)
                        updated_df.loc[idx, "appointment_date"] = pd.to_datetime(up_date)
                        updated_df.loc[idx, "month"] = month
                        updated_df.loc[idx, "weekday"] = weekday
                        updated_df.loc[idx, "appointment_hour"] = int(up_hour)
                        updated_df.loc[idx, "is_returning"] = is_returning_val
                        updated_df.loc[idx, "status"] = up_status
                        updated_df.loc[idx, "revenue"] = revenue
                        updated_df.loc[idx, "is_no_show"] = is_no_show

                        save_data(updated_df)
                        log_action(
                            action="UPDATE",
                            appointment_id=selected_id,
                            doctor_name=up_doctor_name.strip(),
                            department=up_department,
                            city=up_city,
                            status=up_status,
                            note="Appointment updated"
                        )
                        st.success(f"Appointment {selected_id} updated successfully.")
                        st.rerun()
        else:
            st.info("No appointment records available to update.")

    with crud_tab4:
        st.markdown("### Delete Appointment")

        delete_ids = sorted(df["appointment_id"].unique().tolist())
        if delete_ids:
            delete_id = st.selectbox("Select Appointment ID to Delete", delete_ids)
            selected_delete_row = df[df["appointment_id"] == delete_id].iloc[0]
            st.dataframe(df[df["appointment_id"] == delete_id], use_container_width=True)

            if st.button("Delete Selected Appointment", type="primary"):
                updated_df = df[df["appointment_id"] != delete_id].copy()
                save_data(updated_df)
                log_action(
                    action="DELETE",
                    appointment_id=delete_id,
                    doctor_name=str(selected_delete_row["doctor_name"]),
                    department=str(selected_delete_row["department"]),
                    city=str(selected_delete_row["city"]),
                    status=str(selected_delete_row["status"]),
                    note="Appointment deleted"
                )
                st.success(f"Appointment {delete_id} deleted successfully.")
                st.rerun()
        else:
            st.info("No appointment records available to delete.")

    with crud_tab5:
        st.markdown("### SQL-like Query using Pandas Query")
        st.write("Example queries:")
        st.code("city == 'Karachi'")
        st.code("department == 'Cardiology' and status == 'completed'")
        st.code("appointment_hour >= 17 and is_no_show == 1")
        st.code("revenue > 3000")

        query_text = st.text_input("Enter query")

        if query_text:
            try:
                query_result = df.query(query_text)
                st.success(f"Query executed successfully. {len(query_result)} records found.")
                st.dataframe(query_result, use_container_width=True)
            except Exception as e:
                st.error(f"Invalid query: {e}")

    with crud_tab6:
        st.markdown("### Audit Log")
        audit_df = load_audit_log()

        if audit_df.empty:
            st.info("No audit log entries yet.")
        else:
            st.dataframe(audit_df.sort_values("timestamp", ascending=False), use_container_width=True)

            audit_csv = audit_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Audit Log CSV",
                audit_csv,
                "audit_log.csv",
                "text/csv"
            )

# -------------------------------------------------
# Voice Response
# -------------------------------------------------
elif page == "Voice Response":
    st.subheader("Voice Response")
    st.write("The system asks a question, and the user can respond using their voice.")

    selected_question = st.selectbox("Choose a question", VOICE_QUESTIONS)

    st.markdown("### System Question")
    st.info(selected_question)

    st.markdown("### Record Your Voice Answer")
    st.caption("Use the microphone below to record your response.")

    audio_value = st.audio_input("Record your answer")

    if audio_value is not None:
        audio_bytes = audio_value.getvalue()

        st.success("Voice response recorded successfully.")
        st.markdown("### Playback")
        st.audio(audio_bytes, format="audio/wav")

        saved_path = save_voice_response(audio_bytes, selected_question)

        st.markdown("### Saved File")
        st.code(saved_path)

        st.markdown("### Optional Manual Transcript")
        manual_transcript = st.text_area(
            "If needed, type your answer here:",
            placeholder="Type transcript or notes..."
        )

        if st.button("Save Voice Response Details"):
            log_action(
                action="VOICE_RESPONSE",
                appointment_id="N/A",
                doctor_name="",
                department="",
                city="",
                status="",
                note=f"Question: {selected_question} | File: {saved_path} | Transcript: {manual_transcript[:200]}"
            )
            st.success("Voice response details saved to audit log.")

# -------------------------------------------------
# Voice + Live Location
# -------------------------------------------------
elif page == "Voice + Live Location":
    st.subheader("Voice + Live Location Assistant")
    st.write("The system can speak to you, record your voice, request your current location, and show it on a map.")

    selected_prompt = st.selectbox("System Prompt", VOICE_ASSISTANT_PROMPTS)

    st.markdown("### System Message")
    st.info(selected_prompt)

    if st.button("Generate Voice Reply"):
        try:
            speech_audio = text_to_speech_bytes(selected_prompt, lang="en")
            st.audio(speech_audio.read(), format="audio/mp3")
            st.success("System voice reply generated.")
        except Exception as e:
            st.error(f"Unable to generate speech: {e}")

    st.markdown("### Your Voice Response")
    user_audio = st.audio_input("Record your answer to the assistant")

    if user_audio is not None:
        user_audio_bytes = user_audio.getvalue()
        st.success("Voice recorded successfully.")
        st.audio(user_audio_bytes, format="audio/wav")

        saved_path = save_voice_response(user_audio_bytes, selected_prompt)
        st.code(saved_path)

        transcript_note = st.text_area(
            "Optional manual transcript",
            placeholder="Type what you said, if needed..."
        )

        if st.button("Save Voice Interaction"):
            log_action(
                action="VOICE_CHAT",
                appointment_id="N/A",
                doctor_name="",
                department="",
                city="",
                status="",
                note=f"Prompt: {selected_prompt} | Audio file: {saved_path} | Transcript: {transcript_note[:200]}"
            )
            st.success("Voice interaction saved.")

    st.markdown("### Live Location")
    st.caption("Click the location button below and allow browser permission.")

    try:
        location = streamlit_geolocation()

        location_df = get_live_location_df(location)

        if not location_df.empty:
            st.success("Current location received.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Latitude", f"{location.get('latitude', 0):.6f}")
            c2.metric("Longitude", f"{location.get('longitude', 0):.6f}")
            c3.metric("Accuracy", f"{location.get('accuracy', 'N/A')}")

            st.markdown("### Live Location Map")
            st.map(location_df, zoom=12, use_container_width=True)

            st.markdown("### Location Details")
            st.write({
                "latitude": location.get("latitude"),
                "longitude": location.get("longitude"),
                "accuracy": location.get("accuracy"),
                "speed": location.get("speed"),
                "heading": location.get("heading")
            })

            if st.button("Save Live Location Log"):
                log_action(
                    action="LIVE_LOCATION",
                    appointment_id="N/A",
                    doctor_name="",
                    department="",
                    city="",
                    status="",
                    note=f"Lat: {location.get('latitude')}, Lon: {location.get('longitude')}, Accuracy: {location.get('accuracy')}"
                )
                st.success("Live location saved to audit log.")
        else:
            st.info("No live location yet. Allow browser location permission and try again.")
    except Exception as e:
        st.error(f"Location component error: {e}")
