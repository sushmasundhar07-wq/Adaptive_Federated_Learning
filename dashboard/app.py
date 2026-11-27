from pathlib import Path

import pandas as pd
import streamlit as st

from auth import register_user, verify_user


# -------------------- Page setup --------------------
st.set_page_config(
    page_title="Adaptive Federated Learning",
    page_icon="🔐",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

TRAINING_FILE = RESULTS / "adaptive_dp_fedavg_results.csv"
PRIVACY_FILE = RESULTS / "adaptive_dp_final_privacy.csv"
PRIVACY_HISTORY_FILE = RESULTS / "adaptive_dp_privacy_history.csv"
ACCOUNTANT_HISTORY_FILE = RESULTS / "adaptive_dp_accountant_history.csv"
COMPARISON_FILE = RESULTS / "all_models_roundwise_comparison.csv"


# -------------------- Theme --------------------
st.markdown(
    """
    <style>
    :root {
        --burgundy: #641b35;
        --emerald: #087f5b;
        --light-bg: #f7f5f6;
    }

    .stApp {
        background-color: var(--light-bg);
    }

    [data-testid="stHeader"] {
        background-color: transparent;
    }

    h1, h2, h3 {
        color: var(--burgundy);
    }

    [data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e7dce1;
        border-radius: 12px;
        padding: 16px;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: var(--burgundy);
        color: white;
        border: none;
        border-radius: 8px;
    }

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: var(--emerald);
        color: white;
    }

    [data-testid="stSidebar"] {
        background-color: #eee5e9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- Login and registration --------------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("Adaptive Federated Learning")
    st.caption("Privacy-aware federated learning dashboard")
    st.subheader("Sign in to continue")

    login_tab, register_tab = st.tabs(["Login", "Create account"])

    with login_tab:
        with st.form("login_form"):
            login_username = st.text_input("Username")
            login_password = st.text_input("Password", type="password")
            login_clicked = st.form_submit_button("Login", use_container_width=True)

        if login_clicked:
            if verify_user(login_username, login_password):
                st.session_state.logged_in = True
                st.session_state.username = login_username.strip()
                st.rerun()
            else:
                st.error("Incorrect username or password.")

    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("Choose a username")
            new_password = st.text_input(
                "Choose a password (at least 8 characters)",
                type="password",
            )
            confirm_password = st.text_input(
                "Confirm password",
                type="password",
            )
            register_clicked = st.form_submit_button(
                "Create account",
                use_container_width=True,
            )

        if register_clicked:
            if new_password != confirm_password:
                st.error("The passwords do not match.")
            else:
                success, message = register_user(new_username, new_password)
                if success:
                    st.success(message)
                else:
                    st.error(message)

    st.stop()


# -------------------- Dashboard helpers --------------------
def read_csv_safely(file_path):
    """Read a CSV file, returning None if it is missing or unreadable."""
    if not file_path.exists():
        return None

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        st.warning(f"Could not read {file_path.name}: {error}")
        return None


def show_csv_table(file_path, description):
    """Display a CSV file in a dashboard section."""
    data = read_csv_safely(file_path)

    if data is None:
        st.info(f"{file_path.name} was not found.")
        return

    st.caption(description)
    if data.empty:
        st.info("This file is empty.")
    else:
        st.dataframe(data, use_container_width=True)


# -------------------- Sidebar --------------------
with st.sidebar:
    st.title("Dashboard")
    st.write(f"Logged in as **{st.session_state.username}**")

    language = st.selectbox(
        "Language",
        [
            "English",
            "தமிழ்",
            "中文",
            "한국어",
            "日本語",
            "Bahasa Melayu",
            "हिन्दी",
        ],
    )

    st.divider()

    if st.button("Log out", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.pop("username", None)
        st.rerun()


# -------------------- Language labels --------------------
LABELS = {
    "English": {
        "title": "Adaptive Federated Learning",
        "subtitle": "Adaptive Differential Privacy with FedAvg",
        "training": "Training Results",
        "privacy": "Final Privacy Results",
        "privacy_history": "Privacy History",
        "accountant": "Accountant History",
        "comparison": "Model Comparison",
        "missing": "No data is available for this section.",
    },
    "தமிழ்": {
        "title": "தகவமைப்பு கூட்டமைப்பு கற்றல்",
        "subtitle": "FedAvg உடன் தகவமைப்பு வேறுபாட்டு தனியுரிமை",
        "training": "பயிற்சி முடிவுகள்",
        "privacy": "இறுதி தனியுரிமை முடிவுகள்",
        "privacy_history": "தனியுரிமை வரலாறு",
        "accountant": "கணக்கீட்டு வரலாறு",
        "comparison": "மாதிரி ஒப்பீடு",
        "missing": "இந்தப் பகுதிக்கு தரவு இல்லை.",
    },
    "中文": {
        "title": "自适应联邦学习",
        "subtitle": "基于 FedAvg 的自适应差分隐私",
        "training": "训练结果",
        "privacy": "最终隐私结果",
        "privacy_history": "隐私历史",
        "accountant": "隐私会计历史",
        "comparison": "模型比较",
        "missing": "此部分没有可用数据。",
    },
    "한국어": {
        "title": "적응형 연합 학습",
        "subtitle": "FedAvg 기반 적응형 차등 프라이버시",
        "training": "학습 결과",
        "privacy": "최종 개인정보 보호 결과",
        "privacy_history": "개인정보 보호 기록",
        "accountant": "회계 기록",
        "comparison": "모델 비교",
        "missing": "이 섹션에 사용할 데이터가 없습니다.",
    },
    "日本語": {
        "title": "適応型連合学習",
        "subtitle": "FedAvgによる適応型差分プライバシー",
        "training": "学習結果",
        "privacy": "最終プライバシー結果",
        "privacy_history": "プライバシー履歴",
        "accountant": "会計履歴",
        "comparison": "モデル比較",
        "missing": "このセクションにデータがありません。",
    },
    "Bahasa Melayu": {
        "title": "Pembelajaran Federasi Adaptif",
        "subtitle": "Privasi Pembezaan Adaptif dengan FedAvg",
        "training": "Keputusan Latihan",
        "privacy": "Keputusan Privasi Akhir",
        "privacy_history": "Sejarah Privasi",
        "accountant": "Sejarah Akauntan",
        "comparison": "Perbandingan Model",
        "missing": "Tiada data tersedia untuk bahagian ini.",
    },
    "हिन्दी": {
        "title": "अनुकूली संघीय शिक्षण",
        "subtitle": "FedAvg के साथ अनुकूली विभेदक गोपनीयता",
        "training": "प्रशिक्षण परिणाम",
        "privacy": "अंतिम गोपनीयता परिणाम",
        "privacy_history": "गोपनीयता इतिहास",
        "accountant": "लेखा इतिहास",
        "comparison": "मॉडल तुलना",
        "missing": "इस अनुभाग के लिए कोई डेटा उपलब्ध नहीं है।",
    },
}

labels = LABELS[language]


# -------------------- Main dashboard --------------------
st.title(labels["title"])
st.caption(labels["subtitle"])

st.info(
    "This dashboard presents results from a software simulation. "
    "Privacy values are experimental outputs, not a production privacy guarantee."
)

training_data = read_csv_safely(TRAINING_FILE)
privacy_data = read_csv_safely(PRIVACY_FILE)

tab_training, tab_privacy, tab_history, tab_comparison = st.tabs(
    [
        labels["training"],
        labels["privacy"],
        labels["privacy_history"],
        labels["comparison"],
    ]
)

with tab_training:
    if training_data is None or training_data.empty:
        st.info(labels["missing"])
    else:
        st.subheader(labels["training"])
        st.dataframe(training_data, use_container_width=True)

        numeric_columns = training_data.select_dtypes(include="number").columns.tolist()

        if numeric_columns:
            chart_column = st.selectbox(
                "Select a metric to chart",
                numeric_columns,
                key="training_chart_column",
            )

            chart_data = training_data[[chart_column]].copy()
            chart_data.index = chart_data.index + 1
            st.line_chart(chart_data)

with tab_privacy:
    if privacy_data is None or privacy_data.empty:
        st.info(labels["missing"])
    else:
        st.subheader(labels["privacy"])
        st.dataframe(privacy_data, use_container_width=True)

with tab_history:
    st.subheader(labels["privacy_history"])
    show_csv_table(
        PRIVACY_HISTORY_FILE,
        "Privacy values recorded across training rounds.",
    )

    st.divider()

    st.subheader(labels["accountant"])
    show_csv_table(
        ACCOUNTANT_HISTORY_FILE,
        "Privacy-accounting values recorded during training.",
    )

with tab_comparison:
    st.subheader(labels["comparison"])
    show_csv_table(
        COMPARISON_FILE,
        "Round-wise comparison of the available models.",
    )

st.divider()
st.caption("Adaptive Federated Learning — local project dashboard")