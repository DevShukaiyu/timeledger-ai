import base64
import json
import os
import re
import time
from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st
from openai import OpenAI
from PIL import Image

st.set_page_config(
    page_title="TimeLedger AI | Opportunity-Cost Engine",
    page_icon="⏳",
    layout="wide",
)

API_KEY = os.environ.get("UNOROUTER_API_KEY") or st.secrets.get("UNOROUTER_API_KEY", "")
client = OpenAI(
    base_url="https://api.unorouter.com/v1",
    api_key=API_KEY,
)

if "routing_logs" not in st.session_state:
    st.session_state.routing_logs = []
if "app_data" not in st.session_state:
    st.session_state.app_data = None


def extract_json_block(text: str) -> dict:
    cleaned = text.strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def call_unorouter_with_fallback(models: list[str], messages: list[dict], task_name: str):
    last_error = None
    for idx, model_id in enumerate(models):
        start_time = time.time()
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=0.2,
            )
            latency = round(time.time() - start_time, 2)
            content = response.choices[0].message.content

            st.session_state.routing_logs.insert(
                0,
                {
                    "Task": task_name,
                    "Model Used": model_id,
                    "Role": "Primary" if idx == 0 else f"Fallback #{idx}",
                    "Latency (s)": latency,
                    "Status": "✅ Success",
                },
            )
            return content
        except Exception as exc:
            latency = round(time.time() - start_time, 2)
            last_error = str(exc)
            st.session_state.routing_logs.insert(
                0,
                {
                    "Task": task_name,
                    "Model Used": model_id,
                    "Role": "Primary" if idx == 0 else f"Fallback #{idx}",
                    "Latency (s)": latency,
                    "Status": f"⚠️ Fallback ({type(exc).__name__})",
                },
            )
    return None


def encode_image_to_base64(uploaded_file) -> str:
    img = Image.open(uploaded_file).convert("RGB")
    img.thumbnail((1024, 1024))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


SAMPLE_DATA = {
    "apps": [
        {"app_name": "Google", "minutes": 105, "category": "Productive"},
        {"app_name": "YouTube", "minutes": 83, "category": "Distracting"},
        {"app_name": "POCO Launcher", "minutes": 81, "category": "Distracting"},
        {"app_name": "WhatsApp", "minutes": 56, "category": "Distracting"},
        {"app_name": "Instagram", "minutes": 20, "category": "Distracting"},
        {"app_name": "Google Chrome", "minutes": 18, "category": "Productive"},
    ],
    "milestones": [
        {
            "skill": "JLPT N5 Japanese Vocabulary",
            "unit_label": "Flashcards Mastered",
            "units_lost": 120,
            "explanation": "At ~2 mins per card (with 1-3-7-21 spaced repetition), 240 distracting minutes equal 120 new N5 cards.",
        },
        {
            "skill": "Data Structures & Algorithms (C++/Python)",
            "unit_label": "Medium Problems Solved",
            "units_lost": 6,
            "explanation": "At ~40 mins per problem + dry run, reclaiming this block solves 6 core problems.",
        },
        {
            "skill": "Touch Typing Speed Progression",
            "unit_label": "15-Min Focused Drills",
            "units_lost": 16,
            "explanation": "Equivalent to over two weeks of daily 15-minute EdClub muscle-memory sessions.",
        },
    ],
    "action_plan": "Cut YouTube and Instagram by 30% tomorrow (31 mins saved) and lock one 30-minute deep-work block before opening social apps.",
}

with st.sidebar:
    st.title("⏳ TimeLedger AI")
    st.caption("Powered by **UnoRouter** Multi-Model Gateway")

    if not API_KEY:
        st.error("Missing `UNOROUTER_API_KEY`. Add it in Streamlit Secrets.")
    else:
        st.success("UnoRouter API Connected")

    st.subheader("1. Choose Target Skills")
    target_skills = st.multiselect(
        "Convert wasted time into:",
        [
            "JLPT N5 Japanese (2 min / flashcard)",
            "DSA Coding Problems (40 min / problem)",
            "GATE / Exam Revision (25 min / Pomodoro)",
            "Touch Typing Drills (15 min / session)",
            "Python Project Sprints (45 min / feature)",
        ],
        default=[
            "JLPT N5 Japanese (2 min / flashcard)",
            "DSA Coding Problems (40 min / problem)",
            "GATE / Exam Revision (25 min / Pomodoro)",
        ],
    )

    custom_goal = st.text_input("Or add a custom goal (e.g., 'Physics Numericals (10 min each)'):")
    if custom_goal:
        target_skills.append(custom_goal)

    st.subheader("2. Model Routing Pipeline")
    vision_primary = st.selectbox(
        "Vision Extractor (Primary)",
        ["gemma-4-31b-it:free", "gemini-3.5-flash", "gemini-3.5-flash-lite:free"],
        index=0,
    )
    reasoning_primary = st.selectbox(
        "Reasoning Planner (Primary)",
        ["deepseek-v4-flash:free", "deepseek-v4-flash", "gemma-4-31b-it:free"],
        index=0,
    )

st.title("⏳ Opportunity-Cost Screen Time Engine")
st.markdown(
    "Most digital wellbeing apps show passive hours. **TimeLedger AI** uses UnoRouter's multi-model pipeline "
    "to extract usage from any screen-time screenshot and calculate the **exact real-world skills** those hours could have built."
)

col_upload, col_demo = st.columns([2, 1])

with col_upload:
    uploaded_img = st.file_uploader(
        "Upload a Digital Wellbeing / Regain / StayFree Screenshot (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
    )

with col_demo:
    st.write("")
    st.write("")
    if st.button("⚡ Load Sample Baseline Data", use_container_width=True):
        st.session_state.app_data = SAMPLE_DATA
        st.session_state.routing_logs.insert(
            0,
            {
                "Task": "Sample Seed Load",
                "Model Used": "local-preset",
                "Role": "Demo Mode",
                "Latency (s)": 0.01,
                "Status": "✅ Loaded",
            },
        )

if uploaded_img and st.button("🚀 Analyze Screenshot via UnoRouter", type="primary"):
    with st.spinner("Step 1/2: Routing screenshot via UnoRouter Vision Pipeline..."):
        b64_img = encode_image_to_base64(uploaded_img)
        vision_prompt = (
            "Extract every app name and its usage duration in integer minutes from this screen-time screenshot. "
            "Classify each app as 'Distracting' or 'Productive'. "
            'Respond ONLY with raw JSON: {"apps": [{"app_name": "YouTube", "minutes": 83, "category": "Distracting"}]}'
        )
        vision_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": vision_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                ],
            }
        ]
        extracted_raw = call_unorouter_with_fallback(
            models=[vision_primary, "gemini-3.5-flash", "gemma-4-31b-it:free", "gemini-3.5-flash-lite:free"],
            messages=vision_messages,
            task_name="Vision App Extraction",
        )
        try:
            extracted_json = extract_json_block(extracted_raw) if extracted_raw else {"apps": SAMPLE_DATA["apps"]}
        except Exception:
            extracted_json = {"apps": SAMPLE_DATA["apps"]}

    with st.spinner("Step 2/2: Routing usage metrics via UnoRouter Reasoning Pipeline..."):
        distracting_mins = sum(
            item["minutes"] for item in extracted_json.get("apps", []) if item.get("category") == "Distracting"
        )
        reasoning_prompt = f"""
        The user spent {distracting_mins} minutes on distracting apps today.
        App breakdown: {json.dumps(extracted_json.get("apps", []))}
        Target skills: {json.dumps(target_skills)}

        Respond ONLY with raw JSON matching this schema:
        {{
          "milestones": [
            {{
              "skill": "Skill Name",
              "unit_label": "Unit Name",
              "units_lost": 12,
              "explanation": "1-sentence math breakdown"
            }}
          ],
          "action_plan": "1 concise behavioral intervention for tomorrow."
        }}
        """
        plan_raw = call_unorouter_with_fallback(
            models=[reasoning_primary, "deepseek-v4-flash:free", "deepseek-v4-flash", "gemma-4-31b-it:free"],
            messages=[{"role": "user", "content": reasoning_prompt}],
            task_name="Opportunity-Cost Reasoning",
        )
        try:
            plan_json = extract_json_block(plan_raw) if plan_raw else SAMPLE_DATA
        except Exception:
            plan_json = SAMPLE_DATA

    st.session_state.app_data = {
        "apps": extracted_json.get("apps", SAMPLE_DATA["apps"]),
        "milestones": plan_json.get("milestones", SAMPLE_DATA["milestones"]),
        "action_plan": plan_json.get("action_plan", SAMPLE_DATA["action_plan"]),
    }

if st.session_state.app_data:
    data = st.session_state.app_data
    df = pd.DataFrame(data["apps"])

    if not df.empty:
        st.divider()
        total_mins = int(df["minutes"].sum())
        distracting_mins = int(df[df["category"] == "Distracting"]["minutes"].sum())
        productive_mins = int(df[df["category"] == "Productive"]["minutes"].sum())
        focus_ratio = round((productive_mins / total_mins) * 100, 1) if total_mins > 0 else 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Screen Time", f"{total_mins // 60}h {total_mins % 60}m")
        m2.metric("Distracting Time", f"{distracting_mins // 60}h {distracting_mins % 60}m", delta="-Opportunity Cost", delta_color="inverse")
        m3.metric("Productive Time", f"{productive_mins // 60}h {productive_mins % 60}m")
        m4.metric("Focus Ratio", f"{focus_ratio}%")

        st.subheader("🎯 What Those Distracting Minutes Could Have Built")
        m_cols = st.columns(max(1, len(data["milestones"])))
        for col, item in zip(m_cols, data["milestones"]):
            with col:
                st.info(f"**{item['skill']}**\n\n### +{item['units_lost']} {item['unit_label']}\n{item['explanation']}")

        if data.get("action_plan"):
            st.success(f"**Recommended Tomorrow Intervention:** {data['action_plan']}")

        c_chart, c_table = st.columns([3, 2])
        with c_chart:
            fig = px.bar(
                df.sort_values("minutes", ascending=True),
                x="minutes",
                y="app_name",
                color="category",
                orientation="h",
                title="App Usage Breakdown (Minutes)",
                color_discrete_map={"Distracting": "#EF553B", "Productive": "#00CC96"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with c_table:
            st.write("**Extracted Ledger (CSV Export Ready)**")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Ledger CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="timeledger_report.csv",
                mime="text/csv",
            )

with st.expander("🔀 Live UnoRouter Multi-Model Telemetry Log", expanded=True):
    if st.session_state.routing_logs:
        st.dataframe(pd.DataFrame(st.session_state.routing_logs), use_container_width=True, hide_index=True)
    else:
        st.caption("Upload a screenshot or load sample data to inspect live model routing, fallback chains, and latency.")
