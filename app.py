import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from groq import Groq
from predict import predict_pcos_risk
import pickle

client = Groq(api_key=st.secrets["GROQ_API_KEY"])

# --- Page Configuration ---
st.set_page_config(page_title="PCOS-AI | Risk Assessment", layout="wide")

# --- UI Styles ---
st.markdown("""
    <style>
    .metric-card { background-color: #f0f2f6; padding: 20px; border-radius: 10px; }
    </style>
""", unsafe_allow_html=True)



# --- Main Dashboard ---
st.title("PCOS-AI: Risk Assessment & Tracking")
st.subheader("Accelerating diagnosis through data-driven insight")

# --- Symptom Input Grid ---
with st.expander("📝 Enter Current Symptoms", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        hirsutism = st.checkbox("Hirsutism (Excess hair growth)")
        acne = st.checkbox("Persistent Acne")
        hair_loss = st.checkbox("Scalp Hair Thinning")
    with col2:
        weight_gain = st.checkbox("Unexplained Weight Gain")
        fatigue = st.checkbox("Chronic Fatigue")
        mood_swings = st.checkbox("Mood Swings/Anxiety")

# --- Analysis Logic ---
if st.button("🚀 Generate Clinical Probability Report"):
    # Simulated Model Output
    risk_score = np.random.randint(65, 92)
    
    # --- Results Layout ---
    res1, res2 = st.columns([1, 2])
    
    with res1:
        st.metric("Clinical Risk Probability", f"{risk_score}%", "High Correlation")
        st.warning("Note: This is an AI assessment, not a medical diagnosis. Please consult a specialist.")
    
    with res2:
        # SHAP-style Importance Chart
        feature_data = pd.DataFrame({
            'Symptom': ['Menstrual Irregularity', 'Hormonal Proxy', 'Dermatological', 'Metabolic'],
            'Influence': [0.45, 0.25, 0.15, 0.15]
        })
        fig = px.bar(feature_data, x='Influence', y='Symptom', orientation='h', 
                     title="Feature Drivers (SHAP Explainability)")
        st.plotly_chart(fig, use_container_width=True)

# --- Longitudinal Tracker ---
st.divider()
st.subheader("📈 Longitudinal Symptom Progression")
# Updated freq from 'M' to 'ME' for Pandas compatibility
dates = pd.date_range(start='2026-01-01', periods=6, freq='ME')
symptom_intensity = [2, 3, 4, 4, 5, 6] 
df_track = pd.DataFrame({'Date': dates, 'Intensity': symptom_intensity})

fig_line = px.line(df_track, x='Date', y='Intensity', markers=True, 
                  title="Symptom Progression Trend")
st.plotly_chart(fig_line, use_container_width=True)

# --- Clinical Referral ---
with st.container():
    st.info("### 🏥 Next Steps")
    st.write("Based on your risk profile, we recommend scheduling an appointment with an **Endocrinologist** or **Gynecologist**. "
             "Download your 'AI-Summary Report' below to share with your provider.")
    
    report_data = f"Patient_Risk_Summary_{datetime.now().strftime('%Y%m%d')}"
    st.download_button("📥 Download Clinical PDF Summary", data="Patient Data Placeholder", file_name=f"{report_data}.pdf")

# ================================
# AI Health Assistant (Groq)
# ================================

st.divider()
st.subheader("🤖 PCOS-AI Health Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful PCOS education assistant. "
                "Provide evidence-based information about PCOS, "
                "lifestyle, symptoms, and common medical tests. "
                "Never provide a diagnosis and always encourage "
                "consultation with a healthcare professional for "
                "personal medical decisions."
            ),
        }
    ]

# Display chat history
for message in st.session_state.messages[1:]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask anything about PCOS...")

if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=st.session_state.messages,
                temperature=0.3,
                max_tokens=512,
            )

            reply = response.choices[0].message.content

            st.markdown(reply)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": reply,
                }
            )

# Symptom tracker
if "tracker" not in st.session_state:
    st.session_state.tracker = []

# Risk score
if "risk_score" not in st.session_state:
    st.session_state.risk_score = None

# ------------------------------------------------------------
# Custom CSS
# ------------------------------------------------------------

st.markdown(
    """
    <style>

    .main {
        background-color: #fafafa;
    }

    .stMetric {
        border-radius: 12px;
        padding: 10px;
    }

    div[data-testid="metric-container"] {
        background-color: #f5f5f5;
        border-radius: 10px;
        padding: 15px;
    }

    h1 {
        color: #6A1B9A;
    }

    h2 {
        color: #7B1FA2;
    }

    h3 {
        color: #8E24AA;
    }

    .stButton>button {

        background-color: #7B1FA2;
        color: white;
        border-radius: 10px;
        border: none;
        padding: 0.6em 1.2em;
    }

    .stButton>button:hover {

        background-color: #6A1B9A;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# App Title
# ------------------------------------------------------------

st.title("🩺 PCOS-AI")

st.subheader(
    "AI-Powered PCOS Risk Assessment, Symptom Tracking and Education"
)

st.markdown("---")

# ============================================================
# SECTION 2 - SIDEBAR & PATIENT PROFILE
# ============================================================

with st.sidebar:

    st.image(
        "https://img.icons8.com/color/96/health-book.png",
        width=70
    )

    st.title("PCOS-AI")

    st.markdown("---")

    st.subheader("👤 Patient Profile")

    age = st.slider(
        "Age",
        min_value=13,
        max_value=50,
        value=25,
        key="patient_age"
    )

    height = st.number_input(
        "Height (cm)",
        min_value=120,
        max_value=220,
        value=165
    )

    weight = st.number_input(
        "Current Weight (kg)",
        min_value=30.0,
        max_value=200.0,
        value=65.0,
        step=0.5
    )

    cycle_length = st.number_input(
    "Average Cycle Length (days)",
    min_value=21,
    max_value=90,
    value=28,
    key="cycle_length"
)

    period_length = st.number_input(
        "Average Period Length (days)",
        min_value=1,
        max_value=14,
        value=5
    )

    bmi = round(weight / ((height / 100) ** 2), 1)

    st.metric("BMI", bmi)

    st.markdown("---")

    st.subheader("🧭 Navigation")

    page = st.radio(
        "Go to",
        [
            "🏠 Dashboard",
            "🩺 Risk Assessment",
            "📒 Symptom Tracker",
            "📈 Analytics",
            "🤖 AI Health Assistant",
            "📚 PCOS Education",
            "📄 Reports",
            "🩸 Period Tracker"
        ]
    )

    st.markdown("---")

    st.info(
        "⚠️ This application is designed for educational purposes "
        "and should not replace advice from a qualified healthcare professional."
    )

# ------------------------------------------------------------
# Save profile information
# ------------------------------------------------------------

st.session_state.profile = {
    "Age": age,
    "Height": height,
    "Weight": weight,
    "BMI": bmi,
    "Cycle Length": cycle_length,
    "Period Length": period_length
}

# ============================================================
# SECTION 3 - DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.header("🏠 PCOS Dashboard")
    st.write(
        "Welcome to **PCOS-AI**. This dashboard provides an overview of your "
        "profile, symptom history, and AI-generated insights."
    )

    # --------------------------------------------------------
    # Summary Metrics
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Age", st.session_state.profile["Age"])

    with col2:
        st.metric("BMI", st.session_state.profile["BMI"])

    with col3:
        st.metric(
            "Cycle Length",
            f'{st.session_state.profile["Cycle Length"]} days'
        )

    with col4:

        if st.session_state.risk_score is None:
            st.metric("Risk Score", "Not Calculated")
        else:
            st.metric(
                "Risk Score",
                f"{st.session_state.risk_score}%"
            )

    st.markdown("---")

    # --------------------------------------------------------
    # Latest Symptom Entry
    # --------------------------------------------------------

    st.subheader("📒 Latest Symptom Entry")

    if len(st.session_state.tracker) == 0:

        st.info(
            "No symptom entries recorded yet. "
            "Visit the Symptom Tracker to add your first entry."
        )

    else:

        latest = st.session_state.tracker[-1]

        c1, c2 = st.columns(2)

        with c1:

            st.write(f"**Date:** {latest['Date']}")
            st.write(f"**Pain:** {latest['Pain']}/10")
            st.write(f"**Mood:** {latest['Mood']}")
            st.write(f"**Energy:** {latest['Energy']}/10")

        with c2:

            st.write(f"**Weight:** {latest['Weight']} kg")
            st.write(f"**Sleep:** {latest['Sleep']} hours")
            st.write(f"**Acne:** {latest['Acne']}")
            st.write(f"**Medication:** {latest['Medication']}")

    st.markdown("---")
    # --------------------------------------------------------
# Today's Health Summary
# --------------------------------------------------------

st.subheader("🩺 Today's Health Summary")

if len(st.session_state.tracker) == 0:

    st.info(
        "No symptom data is available yet. Add an entry in the Symptom Tracker to receive a personalised health summary."
    )

else:

    latest = st.session_state.tracker[-1]

    st.write("### 📋 Based on your latest symptom entry:")

    st.write(f"• Pain Level: **{latest['Pain']}/10**")
    st.write(f"• Mood: **{latest['Mood']}**")
    st.write(f"• Energy: **{latest['Energy']}/10**")
    st.write(f"• Sleep: **{latest['Sleep']} hours**")
    st.write(f"• Acne Severity: **{latest['Acne']}**")

    st.markdown("---")

    st.write("### 💡 General Wellbeing Suggestions")

    if latest["Pain"] >= 7:
        st.write("• Your pain level is quite high today. If this is persistent or worsening, consider discussing it with a healthcare professional.")

    if latest["Sleep"] < 7:
        st.write("• You reported less than 7 hours of sleep. A regular sleep routine may support overall wellbeing.")

    if latest["Energy"] <= 4:
        st.write("• Your energy level is low. Gentle activity and adequate rest may help some people.")

    if latest["Mood"] in ["Stressed", "Anxious", "Low"]:
        st.write("• Emotional wellbeing is an important part of health. Relaxation techniques or speaking with someone you trust may be helpful.")

    if latest["Acne"] in ["Moderate", "Severe"]:
        st.write("• Persistent acne can sometimes be associated with hormonal conditions. If it is affecting you, consider discussing it with a healthcare professional.")

    if (
        latest["Pain"] < 7
        and latest["Sleep"] >= 7
        and latest["Energy"] > 4
        and latest["Mood"] in ["Happy", "Normal"]
    ):
        st.success(
            "Your latest symptom entry suggests that you're currently reporting relatively stable symptoms. Continue tracking to monitor any changes over time."
        )

    st.info(
        "These suggestions are general educational guidance and are not a medical diagnosis or personalised treatment plan."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # AI Insights
    # --------------------------------------------------------

    st.subheader("🧠 AI Insights")

    if st.session_state.risk_score is None:

        st.info(
            "Complete the Risk Assessment to receive personalised insights."
        )

    else:

        score = st.session_state.risk_score

        if score < 40:

            st.success(
                "Current assessment suggests a lower likelihood based on the "
                "available information. Continue tracking symptoms over time."
            )

        elif score < 70:

            st.warning(
                "Some features may be consistent with PCOS. Monitoring your "
                "symptoms and discussing concerns with a healthcare "
                "professional may be helpful."
            )

        else:

            st.error(
                "Your assessment indicates a higher level of correlation with "
                "common PCOS features. This is **not a diagnosis**, but it may "
                "be appropriate to discuss your symptoms with a GP, "
                "gynaecologist, or endocrinologist."
            )

    st.markdown("---")

    # --------------------------------------------------------
    # Recent Activity
    # --------------------------------------------------------

    st.subheader("📈 Recent Activity")

    st.write(f"Symptom Entries Recorded: **{len(st.session_state.tracker)}**")

    if len(st.session_state.tracker) > 0:

        last_entry = st.session_state.tracker[-1]["Date"]

        st.write(f"Last Entry: **{last_entry}**")

    else:

        st.write("Last Entry: **None**")

    st.markdown("---")

    # --------------------------------------------------------
    # Educational Reminder
    # --------------------------------------------------------

    st.info(
        """
### 💜 Remember

- PCOS affects everyone differently.
- Tracking symptoms over time can help identify patterns.
- Lifestyle changes may help manage symptoms for some people.
- This application provides educational support only.
- Always consult a qualified healthcare professional for diagnosis
  and treatment decisions.
"""
    )

# ============================================================
# SECTION 4 - PCOS RISK ASSESSMENT
# ============================================================

if page == "🩺 Risk Assessment":

    st.header("🩺 PCOS Risk Assessment")

    st.write(
        """
Complete the symptom assessment below.

The estimated risk score is based on the information you provide and is
intended for educational purposes only. It is **not** a diagnosis.
"""
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        irregular_periods = st.checkbox("Irregular or missed periods")

        hirsutism = st.checkbox("Excess facial/body hair (Hirsutism)")

        acne = st.checkbox("Persistent acne")

        hair_loss = st.checkbox("Scalp hair thinning")

    with col2:

        weight_gain = st.checkbox("Unexplained weight gain")

        fatigue = st.checkbox("Chronic fatigue")

        mood_changes = st.checkbox("Mood changes or anxiety")

        family_history = st.checkbox("Family history of PCOS")

    st.markdown("---")

if st.button("🚀 Generate Risk Assessment"):


    user_data = {

        "Age": 1,

        "Weight_kg": st.session_state.profile["Weight"],

        "Height_ft": st.session_state.profile["Height"],

        "Marital_Status": 0,

        "Family_History_PCOS": int(family_history),

        "Menstrual_Irregularity": int(irregular_periods),

        "Hormonal_Imbalance": int(irregular_periods),

        "Hyperandrogenism": int(hirsutism),

        "Hirsutism": int(hirsutism),

        "Mental_Health": int(mood_changes),

        "Conception_Difficulty": 0,

        "Insulin_Resistance": 0,

        "Diabetes": 0,

        "Childhood_Trauma": 0,

        "Cardiovascular_Disease": 0,

        "Diet_Bread_Cereals": 0,

        "Diet_Milk_Products": 0,

        "Diet_Fruits": 0,

        "Diet_Vegetables": 0,

        "Diet_Starchy_Vegetables": 0,

        "Diet_NonStarchy_Vegetables": 0,

        "Diet_Fats": 0,

        "Diet_Sweets": 0,

        "Diet_Fried_Food": 0,

        "Diet_Tea_Coffee": 0,

        "Diet_Multivitamin": 0,

        "Vegetarian": 0,

        "Exercise_Frequency": 0,

        "Exercise_Type": 0,

        "Exercise_Duration": 0,

        "Sleep_Hours": 0,

        "Stress_Level": int(fatigue),

        "Smoking": 0,

        "Exercise_Benefit": 0,

        "PCOS_Medication": 0

    }


    result = predict_pcos_risk(
        user_data
    )


    score = result["risk_score"]


    st.session_state.risk_score = score


    st.success(
        "Assessment completed."
    )


    st.metric(
        "AI Estimated Risk Score",
        f"{score}%"
    )


    st.subheader(
        "Why did the AI give this result?"
    )


    if len(result["important_factors"]) > 0:

        for factor in result["important_factors"]:

            st.write(
                f"• {factor.replace('_',' ')} contributed to the estimate"
            )

    else:

        st.write(
            "No major contributing factors identified."
        )

        st.markdown("---")
        # --------------------------------------------------------
        # Why this score?
        # --------------------------------------------------------

        st.subheader("🧠 Why did I receive this score?")

        reasons = []

        if irregular_periods:
            reasons.append(
                "• Irregular or missed periods are one of the most common features associated with PCOS."
            )

        if hirsutism:
            reasons.append(
                "• Excess facial or body hair can be associated with increased androgen levels."
            )

        if acne:
            reasons.append(
            "   • Persistent acne may be related to hormonal changes."
        )

        if hair_loss:
            reasons.append(
                "• Scalp hair thinning can occur in some people with elevated androgen levels."
            )

        if weight_gain:
            reasons.append(
                "• Weight changes can occur alongside PCOS, although not everyone with PCOS experiences them."
            )

        if fatigue:
            reasons.append(
                "• Fatigue is sometimes reported by people with PCOS but is not specific to the condition."
            )

        if mood_changes:
            reasons.append(
                "• Mood changes or anxiety may occur alongside PCOS but can have many possible causes."
            )

        if family_history:
            reasons.append(
            "• A family history of PCOS may increase the likelihood of developing the condition."
            )

        if reasons:
            st.write(
                "Your responses included the following features that influenced this educational screening:"
        )

            for reason in reasons:
                st.write(reason)

            else:
                st.write(
                "No major screening features were selected."
        )

        st.info(
    """
This assessment is based only on the information you entered.

Many other conditions can cause similar symptoms, so this result cannot diagnose PCOS.

Healthcare professionals typically consider medical history, examination, blood tests and, when appropriate, ultrasound findings before making a diagnosis.
"""
        )

        st.subheader("📋 Recommendation")

        if score < 40:

            st.info(
                """
Your responses show fewer features commonly associated with PCOS.

If you experience new or persistent symptoms, consider discussing them
with a healthcare professional.
"""
            )

        elif score < 70:

            st.warning(
                """
Some of your responses are consistent with features that can occur in PCOS.

Keeping a symptom diary and speaking with your GP or healthcare provider
may help determine whether further assessment is appropriate.
"""
            )

        else:

            st.error(
                """
Your responses indicate several features commonly associated with PCOS.

This assessment **cannot diagnose PCOS**. If these symptoms are affecting
you, consider arranging an appointment with a GP, gynaecologist, or
endocrinologist for a full clinical evaluation.
"""
            )

        st.markdown("---")

        st.info(
            """
### ⚠️ Important

This assessment is intended for educational purposes only.

The result is **not** a diagnosis and should not replace professional
medical advice.

Diagnosis of PCOS typically involves a healthcare professional reviewing
your medical history, symptoms, physical examination and, where
appropriate, blood tests and ultrasound findings.
"""
        )

# ============================================================
# SECTION 5 - DAILY SYMPTOM TRACKER
# ============================================================

if page == "📒 Symptom Tracker":

    st.header("📒 Daily Symptom Tracker")

    st.write(
        """
Track your symptoms over time. Keeping a record can help identify patterns
that you can discuss with a healthcare professional.

Your information stays within this app session and is not used as a diagnosis.
"""
    )

    st.markdown("---")

    # --------------------------------------------------------
    # Symptom Entry Form
    # --------------------------------------------------------

    with st.form("symptom_tracker_form"):

        st.subheader("🩸 Period Information")

        col1, col2 = st.columns(2)

        with col1:

            period_start = st.date_input(
                "Period Start Date"
            )

        with col2:

            period_end = st.date_input(
                "Period End Date"
            )


        st.subheader("🩺 Symptoms")

        pain = st.slider(
            "Pain Level",
            min_value=0,
            max_value=10,
            value=3,
            help="0 = no pain, 10 = severe pain"
        )


        acne = st.selectbox(
            "Acne Severity",
            [
                "None",
                "Mild",
                "Moderate",
                "Severe"
            ]
        )


        mood = st.selectbox(
            "Mood",
            [
                "Happy",
                "Normal",
                "Stressed",
                "Anxious",
                "Low"
            ]
        )


        energy = st.slider(
            "Energy Level",
            min_value=1,
            max_value=10,
            value=5,
            help="1 = very low energy, 10 = excellent energy"
        )


        st.subheader("📊 Lifestyle Tracking")


        weight = st.number_input(
            "Weight (kg)",
            min_value=30.0,
            max_value=200.0,
            value=float(
                st.session_state.profile["Weight"]
            ),
            step=0.5
        )


        sleep = st.slider(
            "Sleep Duration (hours)",
            min_value=0.0,
            max_value=14.0,
            value=8.0,
            step=0.5
        )


        medication = st.text_input(
            "Medication / Supplements"
        )


        notes = st.text_area(
            "Additional Notes"
        )


        submitted = st.form_submit_button(
            "💾 Save Symptom Entry"
        )


    # --------------------------------------------------------
    # Save Entry
    # --------------------------------------------------------

    if submitted:

        if period_end < period_start:

            st.error(
                "Period end date cannot be before start date."
            )

        else:

            period_duration = (
                period_end - period_start
            ).days + 1


            entry = {

                "Date": datetime.now().date(),

                "Period Start": period_start,

                "Period End": period_end,

                "Period Duration": period_duration,

                "Pain": pain,

                "Acne": acne,

                "Mood": mood,

                "Energy": energy,

                "Weight": weight,

                "Sleep": sleep,

                "Medication": medication,

                "Notes": notes

            }


            st.session_state.tracker.append(entry)


            st.success(
                "✅ Symptom entry saved successfully!"
            )
                    # --------------------------------------------------------
        # Personalised Wellbeing Suggestions
        # --------------------------------------------------------

        st.subheader("🌿 Personalised Wellbeing Suggestions")

        suggestions = []

        # Pain
        if pain >= 7:
            suggestions.append(
                "🩺 You reported a high pain level today. If this continues or worsens, consider discussing it with a healthcare professional."
            )
        elif pain >= 4:
            suggestions.append(
                "🩺 You reported moderate pain. Gentle stretching or rest may help some people."
            )

        # Sleep
        if sleep < 7:
            suggestions.append(
                "😴 You reported less than 7 hours of sleep. Good sleep habits may support overall wellbeing."
            )

        # Energy
        if energy <= 4:
            suggestions.append(
                "⚡ Your energy level is lower today. Consider pacing activities and allowing time to rest."
            )

        # Mood
        if mood in ["Stressed", "Anxious", "Low"]:
            suggestions.append(
                "🧠 Emotional wellbeing is important. Relaxation exercises, mindfulness, or talking with someone you trust may help."
            )

        # Acne
        if acne in ["Moderate", "Severe"]:
            suggestions.append(
                "🧴 Persistent acne can sometimes be linked with hormonal changes. If it is ongoing or concerning, speak with a healthcare professional."
            )

        # Weight
        if weight > st.session_state.profile["Weight"] + 2:
            suggestions.append(
                "⚖️ Your recorded weight has increased compared with your profile. If this trend continues, it may be useful to discuss it with your healthcare professional."
            )

        # Period duration
        if period_duration > 8:
            suggestions.append(
                "🩸 You recorded a longer period than usual. If this pattern continues, consider discussing it with a healthcare professional."
            )

        # If nothing triggered
        if len(suggestions) == 0:
            st.success(
                "Your latest symptom entry does not highlight any obvious concerns based on the information provided. Continue tracking your symptoms over time."
            )
        else:
            for tip in suggestions:
                st.write(tip)

        st.info(
            """
These suggestions are based only on today's symptom entry.

They are intended for education and self-monitoring only and are **not** a diagnosis or personalised medical advice.
"""
        ) 


    st.markdown("---")


    # --------------------------------------------------------
    # Display History
    # --------------------------------------------------------

    st.subheader("📚 Symptom History")


    if len(st.session_state.tracker) == 0:

        st.info(
            "No symptom entries yet. Add your first entry above."
        )

    else:

        tracker_df = pd.DataFrame(
            st.session_state.tracker
        )


        st.dataframe(
            tracker_df,
            use_container_width=True
        )


        st.markdown("---")


        # ----------------------------------------------------
        # Download CSV
        # ----------------------------------------------------

        csv = tracker_df.to_csv(
            index=False
        )


        st.download_button(

            label="📥 Download Symptom History",

            data=csv,

            file_name=
            f"PCOS_Symptom_History_{datetime.now().strftime('%Y%m%d')}.csv",

            mime="text/csv"

        )
# ============================================================
# SECTION 6 - SYMPTOM HISTORY & DATA MANAGEMENT
# ============================================================

if page == "📚 History":

    st.header("📚 Symptom History & Data Management")

    st.write(
        """
Review your previous symptom entries and identify patterns over time.

This information is intended for personal tracking and discussion with
healthcare professionals. It does not provide a diagnosis.
"""
    )

    st.markdown("---")


    # --------------------------------------------------------
    # Check if data exists
    # --------------------------------------------------------

    if len(st.session_state.tracker) == 0:

        st.info(
            "No symptom records available yet. "
            "Add entries in the Symptom Tracker first."
        )


    else:

        tracker_df = pd.DataFrame(
            st.session_state.tracker
        )


        # Convert dates for filtering

        tracker_df["Date"] = pd.to_datetime(
            tracker_df["Date"]
        )


        # ----------------------------------------------------
        # Summary Statistics
        # ----------------------------------------------------

        st.subheader("📊 Summary Statistics")


        col1, col2, col3, col4 = st.columns(4)


        with col1:

            st.metric(
                "Total Entries",
                len(tracker_df)
            )


        with col2:

            avg_pain = round(
                tracker_df["Pain"].mean(),
                1
            )

            st.metric(
                "Average Pain",
                f"{avg_pain}/10"
            )


        with col3:

            avg_sleep = round(
                tracker_df["Sleep"].mean(),
                1
            )

            st.metric(
                "Average Sleep",
                f"{avg_sleep} hrs"
            )


        with col4:

            latest_weight = tracker_df.iloc[-1]["Weight"]

            st.metric(
                "Latest Weight",
                f"{latest_weight} kg"
            )


        st.markdown("---")


        # ----------------------------------------------------
        # Date Filter
        # ----------------------------------------------------

        st.subheader("🔎 Filter Records")


        min_date = tracker_df["Date"].min().date()

        max_date = tracker_df["Date"].max().date()


        start_date, end_date = st.date_input(

            "Select Date Range",

            value=(min_date, max_date)

        )


        filtered_df = tracker_df[

            (tracker_df["Date"].dt.date >= start_date)

            &

            (tracker_df["Date"].dt.date <= end_date)

        ]


        st.dataframe(

            filtered_df,

            use_container_width=True

        )

        st.markdown("---")


        # ----------------------------------------------------
        # Doctor Visit Summary
        # ----------------------------------------------------

        st.subheader("🩺 Doctor Visit Summary")

        st.write(
            """
This summary provides an overview of your tracked symptoms that you can
share with a healthcare professional.

It does not diagnose PCOS, but it may help support discussions during an appointment.
"""
        )


        summary_col1, summary_col2, summary_col3 = st.columns(3)


        with summary_col1:

            st.metric(
                "Total Records",
                len(tracker_df)
            )


        with summary_col2:

            average_pain = round(
                tracker_df["Pain"].mean(),
                1
            )

            st.metric(
                "Average Pain",
                f"{average_pain}/10"
            )


        with summary_col3:

            average_sleep = round(
                tracker_df["Sleep"].mean(),
                1
            )

            st.metric(
                "Average Sleep",
                f"{average_sleep} hrs"
            )


        st.markdown("---")


        st.write("### 📋 Symptom Patterns")


        # Most common mood

        common_mood = (
            tracker_df["Mood"]
            .mode()[0]
        )


        # Most common acne severity

        common_acne = (
            tracker_df["Acne"]
            .mode()[0]
        )


        st.write(
            f"• Most frequently recorded mood: **{common_mood}**"
        )

        st.write(
            f"• Most frequently recorded acne severity: **{common_acne}**"
        )


        # Weight change

        starting_weight = tracker_df.iloc[0]["Weight"]

        latest_weight = tracker_df.iloc[-1]["Weight"]

        weight_difference = round(
            latest_weight - starting_weight,
            1
        )


        if weight_difference > 0:

            st.write(
                f"• Weight change recorded: **+{weight_difference} kg**"
            )

        elif weight_difference < 0:

            st.write(
                f"• Weight change recorded: **{weight_difference} kg**"
            )

        else:

            st.write(
                "• Weight has remained stable during tracking."
            )


        st.markdown("---")


        st.write("### 📝 Symptoms to Discuss")


        discussion_points = []


        if tracker_df["Pain"].mean() >= 7:

            discussion_points.append(
                "Persistent higher pain levels"
            )


        if tracker_df["Sleep"].mean() < 7:

            discussion_points.append(
                "Average sleep duration below 7 hours"
            )


        if "Severe" in tracker_df["Acne"].values:

            discussion_points.append(
                "Episodes of severe acne"
            )


        if len(discussion_points) > 0:

            for item in discussion_points:

                st.write(
                    f"• {item}"
                )

        else:

            st.write(
                "No major patterns identified from the available tracking data."
            )


        st.info(
            """
Bring this summary with you when discussing symptoms with a healthcare professional.

Your healthcare provider will consider your full medical history, examination,
and appropriate tests when making decisions about diagnosis or treatment.
"""
        )


        st.markdown("---")


        # ----------------------------------------------------
        # Latest Entry
        # ----------------------------------------------------
       

        st.subheader("📝 Latest Symptom Entry")


        latest = tracker_df.iloc[-1]


        latest_col1, latest_col2 = st.columns(2)


        with latest_col1:

            st.write(
                f"**Date:** {latest['Date'].date()}"
            )

            st.write(
                f"**Pain:** {latest['Pain']}/10"
            )

            st.write(
                f"**Mood:** {latest['Mood']}"
            )

            st.write(
                f"**Energy:** {latest['Energy']}/10"
            )


        with latest_col2:

            st.write(
                f"**Weight:** {latest['Weight']} kg"
            )

            st.write(
                f"**Sleep:** {latest['Sleep']} hours"
            )

            st.write(
                f"**Acne:** {latest['Acne']}"
            )

            st.write(
                f"**Medication:** {latest['Medication']}"
            )


        st.markdown("---")


        # ----------------------------------------------------
        # Delete Records
        # ----------------------------------------------------

        st.subheader("🗑️ Manage Data")


        delete_index = st.number_input(

            "Enter entry number to delete",

            min_value=0,

            max_value=len(st.session_state.tracker)-1,

            value=0

        )


        if st.button(
            "Delete Selected Entry"
        ):

            del st.session_state.tracker[
                delete_index
            ]

            st.success(
                "Entry deleted."
            )

            st.rerun()



        if st.button(
            "⚠️ Delete All Symptom Data"
        ):

            st.session_state.tracker = []

            st.warning(
                "All symptom records have been deleted."
            )

            st.rerun()



# ============================================================
# SECTION 7 - ANALYTICS DASHBOARD
# ============================================================

if page == "📈 Analytics":

    st.header("📈 Symptom Analytics Dashboard")

    st.write(
        """
Visualise symptom changes over time. These trends can help users recognise
patterns and prepare information to discuss with healthcare professionals.

The charts are for tracking purposes only and do not provide medical
diagnosis.
"""
    )

    st.markdown("---")


    # --------------------------------------------------------
    # Check Data Availability
    # --------------------------------------------------------

    if len(st.session_state.tracker) == 0:

        st.info(
            "No symptom data available yet. "
            "Add entries in the Symptom Tracker first."
        )


    else:

        # Convert tracker data

        analytics_df = pd.DataFrame(
            st.session_state.tracker
        )


        analytics_df["Date"] = pd.to_datetime(
            analytics_df["Date"]
        )


        analytics_df = analytics_df.sort_values(
            "Date"
        )


        # ----------------------------------------------------
        # Summary Metrics
        # ----------------------------------------------------

        st.subheader("📊 Overall Statistics")


        col1, col2, col3, col4 = st.columns(4)


        with col1:

            st.metric(

                "Average Pain",

                f"{analytics_df['Pain'].mean():.1f}/10"

            )


        with col2:

            st.metric(

                "Average Sleep",

                f"{analytics_df['Sleep'].mean():.1f} hrs"

            )


        with col3:

            st.metric(

                "Average Energy",

                f"{analytics_df['Energy'].mean():.1f}/10"

            )


        with col4:

            weight_change = (

                analytics_df["Weight"].iloc[-1]

                -

                analytics_df["Weight"].iloc[0]

            )


            st.metric(

                "Weight Change",

                f"{weight_change:+.1f} kg"

            )


        st.markdown("---")


        # ----------------------------------------------------
        # Pain Trend
        # ----------------------------------------------------

        st.subheader("😣 Pain Trend")


        pain_fig = px.line(

            analytics_df,

            x="Date",

            y="Pain",

            markers=True,

            title="Pain Level Over Time",

            color_discrete_sequence=["#9C27B0"]

        )


        st.plotly_chart(

            pain_fig,

            use_container_width=True

        )


        # ----------------------------------------------------
        # Weight Trend
        # ----------------------------------------------------

        st.subheader("⚖️ Weight Trend")


        weight_fig = px.line(

            analytics_df,

            x="Date",

            y="Weight",

            markers=True,

            title="Weight Changes",

            color_discrete_sequence=["#673AB7"]

        )


        st.plotly_chart(

            weight_fig,

            use_container_width=True

        )


        # ----------------------------------------------------
        # Sleep and Energy
        # ----------------------------------------------------

        col1, col2 = st.columns(2)


        with col1:

            sleep_fig = px.bar(

                analytics_df,

                x="Date",

                y="Sleep",

                title="Sleep Duration",

                color_discrete_sequence=["#3F51B5"]

            )


            st.plotly_chart(

                sleep_fig,

                use_container_width=True

            )


        with col2:

            energy_fig = px.line(

                analytics_df,

                x="Date",

                y="Energy",

                markers=True,

                title="Energy Levels",

                color_discrete_sequence=["#FF9800"]

            )


            st.plotly_chart(

                energy_fig,

                use_container_width=True

            )


        st.markdown("---")


        # ----------------------------------------------------
        # Acne Analysis
        # ----------------------------------------------------

        st.subheader("🧴 Acne Severity")


        acne_map = {

            "None": 0,

            "Mild": 1,

            "Moderate": 2,

            "Severe": 3

        }


        acne_df = analytics_df.copy()


        acne_df["Acne Score"] = acne_df["Acne"].map(
            acne_map
        )


        acne_fig = px.line(

            acne_df,

            x="Date",

            y="Acne Score",

            markers=True,

            title="Acne Severity Trend",

            color_discrete_sequence=["#E91E63"]

        )


        st.plotly_chart(

            acne_fig,

            use_container_width=True

        )


        # ----------------------------------------------------
        # Mood Distribution
        # ----------------------------------------------------

        st.subheader("🙂 Mood Tracking")


        mood_count = (

            analytics_df["Mood"]

            .value_counts()

            .reset_index()

        )


        mood_count.columns = [

            "Mood",

            "Count"

        ]


        mood_fig = px.pie(

            mood_count,

            names="Mood",

            values="Count",

            title="Mood Distribution"

        )


        st.plotly_chart(

            mood_fig,

            use_container_width=True

        )


        # ----------------------------------------------------
        # Period Duration
        # ----------------------------------------------------

        st.subheader("🩸 Period Duration")


        period_fig = px.bar(

            analytics_df,

            x="Date",

            y="Period Duration",

            title="Period Length Tracking",

            color_discrete_sequence=["#795548"]

        )


        st.plotly_chart(

            period_fig,

            use_container_width=True

        )


        st.markdown("---")

        # ----------------------------------------------------
        # Automatic Trend Insights
        # ----------------------------------------------------

        st.subheader("🧠 Automatic Trend Insights")


        insights = []


        # Pain trend

        if len(analytics_df) >= 2:

            first_pain = analytics_df.iloc[0]["Pain"]

            last_pain = analytics_df.iloc[-1]["Pain"]


            if last_pain > first_pain:

                insights.append(
                    "😣 Your recorded pain levels have increased compared with your first entry."
                )

            elif last_pain < first_pain:

                insights.append(
                    "😊 Your recorded pain levels have decreased compared with your first entry."
                )

            else:

                insights.append(
                    "😐 Your pain level has remained similar during tracking."
                )


        # Sleep trend

        if len(analytics_df) >= 2:

            first_sleep = analytics_df.iloc[0]["Sleep"]

            last_sleep = analytics_df.iloc[-1]["Sleep"]


            if last_sleep < first_sleep:

                insights.append(
                    "😴 Your recorded sleep duration has decreased over time."
                )

            elif last_sleep > first_sleep:

                insights.append(
                    "🌙 Your recorded sleep duration has improved over time."
                )

            else:

                insights.append(
                    "😴 Your sleep duration has remained relatively stable."
                )


        # Energy trend

        if len(analytics_df) >= 2:

            first_energy = analytics_df.iloc[0]["Energy"]

            last_energy = analytics_df.iloc[-1]["Energy"]


            if last_energy < first_energy:

                insights.append(
                    "⚡ Your recorded energy levels have decreased over time."
                )

            elif last_energy > first_energy:

                insights.append(
                    "⚡ Your recorded energy levels have improved over time."
                )

            else:

                insights.append(
                    "⚡ Your energy levels have remained consistent."
                )


        # Weight trend

        weight_change = (
            analytics_df["Weight"].iloc[-1]
            -
            analytics_df["Weight"].iloc[0]
        )


        if abs(weight_change) >= 3:

            insights.append(
                f"⚖️ Your recorded weight changed by {weight_change:+.1f} kg during tracking."
            )

        else:

            insights.append(
                "⚖️ Your recorded weight has remained relatively stable."
            )


        # Display insights

        for insight in insights:

            st.write(insight)


        st.markdown("---")


        st.info(
            """
### 💡 Tracking Reminder

These observations describe patterns in your recorded information.

They do not diagnose PCOS or predict future health outcomes.

Sharing symptom history with a healthcare professional may help support medical discussions.
"""
        )
       


# ============================================================
# SECTION 8 - PERIOD TRACKER & CYCLE ANALYSIS
# ============================================================

if page == "🩸 Period Tracker":

    st.header("🩸 Period Tracker")

    st.write(
        """
Track your menstrual cycle history and view patterns over time.

Cycle tracking can help you understand your own patterns and provide useful
information to discuss with a healthcare professional.

This tool provides estimates only and does not diagnose PCOS or any medical
condition.
"""
    )

    st.markdown("---")


    # --------------------------------------------------------
    # Check for Data
    # --------------------------------------------------------

    if len(st.session_state.tracker) == 0:

        st.info(
            "No period data available yet. "
            "Add period information in the Symptom Tracker."
        )


    else:

        period_df = pd.DataFrame(
            st.session_state.tracker
        )


        period_df["Period Start"] = pd.to_datetime(
            period_df["Period Start"]
        )

        period_df["Period End"] = pd.to_datetime(
            period_df["Period End"]
        )


        period_df = period_df.sort_values(
            "Period Start"
        )


        # ----------------------------------------------------
        # Calculate Cycle Length
        # ----------------------------------------------------

        cycle_lengths = []


        for i in range(1, len(period_df)):

            previous_period = period_df.iloc[i-1]["Period Start"]

            current_period = period_df.iloc[i]["Period Start"]


            cycle_length = (

                current_period

                -

                previous_period

            ).days


            cycle_lengths.append(
                cycle_length
            )


        # ----------------------------------------------------
        # Cycle Summary
        # ----------------------------------------------------

        st.subheader("📊 Cycle Summary")


        col1, col2, col3, col4 = st.columns(4)


        if len(cycle_lengths) > 0:


            with col1:

                st.metric(

                    "Average Cycle",

                    f"{np.mean(cycle_lengths):.0f} days"

                )


            with col2:

                st.metric(

                    "Shortest Cycle",

                    f"{min(cycle_lengths)} days"

                )


            with col3:

                st.metric(

                    "Longest Cycle",

                    f"{max(cycle_lengths)} days"

                )


            with col4:

                last_period = period_df.iloc[-1]["Period Start"]


                estimated_next = (

                    last_period

                    +

                    datetime(
                        days=int(np.mean(cycle_lengths))
                    )

                )


                st.metric(

                    "Estimated Next Period",

                    estimated_next.strftime(
                        "%d %b %Y"
                    )

                )


        else:

            st.info(
                "Add at least two period entries to calculate cycle length."
            )


        st.markdown("---")


        # ----------------------------------------------------
        # Period History Table
        # ----------------------------------------------------

        st.subheader("📅 Period History")


        display_df = period_df[
            [
                "Period Start",
                "Period End",
                "Period Duration"
            ]
        ]


        st.dataframe(

            display_df,

            use_container_width=True

        )


        st.markdown("---")


        # ----------------------------------------------------
        # Cycle Chart
        # ----------------------------------------------------

        if len(cycle_lengths) > 0:


            cycle_df = pd.DataFrame(

                {

                    "Cycle Number":
                    range(
                        1,
                        len(cycle_lengths)+1
                    ),

                    "Cycle Length":
                    cycle_lengths

                }

            )


            st.subheader(
                "📈 Cycle Length Trend"
            )


            cycle_fig = px.line(

                cycle_df,

                x="Cycle Number",

                y="Cycle Length",

                markers=True,

                title="Menstrual Cycle Length Changes",

                color_discrete_sequence=[
                    "#9C27B0"
                ]

            )


            st.plotly_chart(

                cycle_fig,

                use_container_width=True

            )


        st.markdown("---")


        # ----------------------------------------------------
        # Irregular Cycle Detection
        # ----------------------------------------------------

        st.subheader(
            "⚠️ Cycle Pattern Information"
        )


        if len(cycle_lengths) > 0:


            irregular_cycles = [

                cycle

                for cycle in cycle_lengths

                if cycle < 21 or cycle > 35

            ]


            if len(irregular_cycles) > 0:


                st.warning(
                    """
Some recorded cycles fall outside the commonly referenced
21–35 day range.

Irregular cycles can occur for many reasons, including stress,
hormonal changes, lifestyle factors, medications, or conditions
such as PCOS.

Consider discussing persistent irregular cycles with a healthcare
professional.
"""
                )


            else:


                st.success(
                    """
Your recorded cycles have been within the commonly referenced
21–35 day range.
"""
                )


        # ----------------------------------------------------
        # Educational Note
        # ----------------------------------------------------

        st.info(
            """
### 🩺 Important

Cycle tracking can help identify patterns, but PCOS diagnosis usually
requires assessment by a healthcare professional.

Healthcare providers may consider:

• Menstrual history  
• Hormone tests  
• Signs of androgen excess  
• Ultrasound findings (when appropriate)

Always seek professional medical advice for diagnosis or treatment.
"""
        )

# ============================================================
# SECTION 9 - PCOS EDUCATION LIBRARY
# ============================================================

if page == "📚 PCOS Education":

    st.header("📚 PCOS Education Library")

    st.write(
        """
Learn about Polycystic Ovary Syndrome (PCOS), symptoms, diagnosis,
management approaches, and lifestyle factors.

This information is educational and should not replace advice from a
qualified healthcare professional.
"""
    )

    st.markdown("---")


    topic = st.selectbox(

        "Choose a topic",

        [

            "What is PCOS?",

            "Common Symptoms",

            "Diagnosis",

            "Lifestyle Management",

            "Nutrition",

            "Exercise",

            "Mental Health",

            "Fertility",

            "Medical Treatments",

            "Supporting Someone With PCOS",

            "Family Support Guide",

            "PCOS Myths and Facts"

        ]

    )


    education = {


"What is PCOS?":

"""
## What is PCOS?

Polycystic Ovary Syndrome (PCOS) is a common hormonal condition that can
affect menstrual cycles, hormone levels, metabolism, and fertility.

Common features may include:

• Irregular menstrual cycles
• Increased androgen activity
• Acne
• Excess hair growth
• Difficulty with weight management

PCOS affects people differently, and not everyone experiences the same
symptoms.
""",


"Common Symptoms":

"""
## Common Symptoms

Possible features of PCOS include:

🩸 Menstrual changes:
- Irregular periods
- Infrequent periods

🧴 Skin and hair changes:
- Acne
- Increased facial/body hair
- Scalp hair thinning

⚖️ Metabolic features:
- Weight changes
- Insulin resistance

🧠 Emotional wellbeing:
- Stress
- Anxiety
- Low mood

Symptoms vary between individuals.
""",


"Diagnosis":

"""
## PCOS Diagnosis

Healthcare professionals usually consider multiple factors.

Assessment may include:

• Medical history
• Menstrual history
• Physical examination
• Blood hormone tests
• Ultrasound when appropriate

There is no single test that confirms PCOS on its own.

A healthcare professional should make the diagnosis.
""",


"Lifestyle Management":

"""
## Lifestyle Management

Lifestyle approaches may help some people manage PCOS symptoms.

Examples include:

• Regular physical activity
• Balanced nutrition
• Good sleep habits
• Stress management
• Monitoring symptoms

The best approach depends on individual circumstances.
""",


"Nutrition":

"""
## Nutrition

There is no single PCOS diet that works for everyone.

Helpful principles may include:

• Eating a balanced diet
• Including fibre-rich foods
• Choosing protein sources
• Limiting highly processed foods
• Maintaining regular meals

Individual nutritional advice can be discussed with a healthcare professional.
""",


"Exercise":

"""
## Exercise

Regular movement may support:

• Metabolic health
• Mood
• Energy levels
• Overall wellbeing

Activities may include:

• Walking
• Strength training
• Cardio exercise
• Yoga or flexibility exercises
""",


"Mental Health":

"""
## Mental Health

PCOS can affect emotional wellbeing.

Some people experience:

• Anxiety
• Depression
• Stress
• Body image concerns

Seeking support from healthcare professionals or mental health services
can be helpful.
""",


"Fertility":

"""
## Fertility

PCOS can affect ovulation, but many people with PCOS can achieve pregnancy.

Healthcare professionals can provide support through:

• Lifestyle approaches
• Ovulation support treatments
• Fertility services when needed

Individual advice is important.
""",


"Medical Treatments":

"""
## Medical Treatments

Treatment depends on symptoms and personal goals.

Healthcare professionals may discuss options such as:

• Hormonal treatments
• Medicines for metabolic features
• Fertility treatments

Medication decisions should always be made with a healthcare professional.
""",

"Supporting Someone With PCOS":

"""
## Supporting Someone With PCOS

PCOS can affect many areas of life, including physical health, emotional
wellbeing, confidence, and daily routines.

Support from family and friends can make a meaningful difference.

Helpful approaches include:

💜 Listening without judgement

- Allow the person to explain their experience.
- Avoid assuming that all symptoms are caused by lifestyle choices.

💜 Being patient

- PCOS symptoms can change over time.
- Treatment and symptom management may require ongoing adjustments.

💜 Supporting healthcare decisions

- Encourage medical appointments when symptoms are concerning.
- Offer practical support, such as helping prepare questions for appointments.

Everyone experiences PCOS differently, so asking what support someone needs
is often the most helpful approach.
""",


"Family Support Guide":

"""
## How Family Members Can Help

Family members can support someone with PCOS by:

### 🥗 Supporting healthy habits

Instead of focusing on weight, encourage balanced meals, enjoyable movement,
and positive routines.

### 🧠 Supporting mental wellbeing

PCOS may affect confidence, mood, and body image.

Helpful statements include:

✅ "How can I support you today?"

✅ "I know this has been difficult, and I'm here for you."

✅ "Your symptoms are real, and I believe you."

### 🩺 Supporting medical care

Family members can help by:

- Encouraging healthcare appointments when needed.
- Helping track symptoms if the person wants support.
- Respecting personal healthcare choices.

The goal is support, not pressure.
""",


"PCOS Myths and Facts":

"""
## PCOS Myths and Facts

### Myth:
"PCOS only affects people who are overweight."

### Fact:
PCOS can affect people of many body sizes.


---

### Myth:
"PCOS means someone cannot have children."

### Fact:
Many people with PCOS can become pregnant, sometimes with medical support.


---

### Myth:
"PCOS is caused by lifestyle choices."

### Fact:
PCOS is a complex hormonal condition influenced by multiple factors.


---

### Myth:
"Everyone with PCOS has the same symptoms."

### Fact:
Symptoms vary greatly between individuals.
"""

}


    st.markdown(
        education[topic]
    )


    st.markdown("---")


    st.info(
        """
### Trusted Information Sources

This educational content is aligned with information from:

• International Evidence-based Guideline for PCOS  
• NHS  
• NICE  
• ACOG  
• Endocrine Society  

Always seek professional advice for personal medical decisions.
"""
    )

# ============================================================
# SECTION 10 - AI HEALTH ASSISTANT
# ============================================================

if page == "🤖 AI Health Assistant":

    st.header("🤖 PCOS-AI Health Assistant")


    st.write(
        """
Ask questions about PCOS symptoms, lifestyle, tracking, and general
education.

The AI assistant provides educational information only and cannot diagnose
conditions or replace medical advice.
"""
    )


    st.markdown("---")


    # --------------------------------------------------------
    # Create User Context
    # --------------------------------------------------------

    user_context = "No symptom data available."


    if len(st.session_state.tracker) > 0:


        tracker_df = pd.DataFrame(
            st.session_state.tracker
        )


        recent_data = tracker_df.tail(5)


        user_context = recent_data.to_string(
            index=False
        )


    # --------------------------------------------------------
    # Display Chat History
    # --------------------------------------------------------

    for message in st.session_state.messages[1:]:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )


    prompt = st.chat_input(
        "Ask about PCOS..."
    )


    if prompt:


        st.session_state.messages.append(

            {

                "role": "user",

                "content": prompt

            }

        )


        with st.chat_message(
            "user"
        ):

            st.markdown(
                prompt
            )


        system_message = {


            "role": "system",

            "content": f"""

You are a PCOS educational AI assistant.

Your knowledge should be based on:

- International Evidence-based Guideline for PCOS
- NHS
- NICE
- ACOG
- WHO
- Endocrine Society

The user's recent symptom tracker data is:

{user_context}


Rules:

1. Provide educational information only.

2. Never diagnose PCOS.

3. Never tell the user they definitely have or do not have PCOS.

4. Explain uncertainty when evidence is limited.

5. Encourage consultation with a healthcare professional
for diagnosis or treatment decisions.

6. Use the user's symptom information only to personalise
educational explanations.

"""


        }


        messages = [

            system_message

        ] + st.session_state.messages[1:]


        with st.chat_message(
            "assistant"
        ):


            with st.spinner(
                "Thinking..."
            ):


                response = client.chat.completions.create(

                    model="llama-3.3-70b-versatile",

                    messages=messages,

                    temperature=0.3,

                    max_tokens=700

                )


                reply = response.choices[0].message.content


                st.markdown(
                    reply
                )


        st.session_state.messages.append(

            {

                "role": "assistant",

                "content": reply

            }

        )

# --- Footer ---
st.divider()
st.caption("PCOS-AI Initiative | Dedicated to ending the diagnostic odyssey | Powered by Random Forest + XGBoost")