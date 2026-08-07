import streamlit as st
import pandas as pd

from prism import auto_train_model

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prism · AutoML",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0F1629;
    color: #E8EAF6;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 4rem; max-width: 1200px; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #141B35;
    border-right: 1px solid #1E2845;
}
section[data-testid="stSidebar"] .block-container { padding: 2rem 1.5rem; }

/* ── Wordmark ── */
.prism-wordmark {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.5px;
    background: linear-gradient(135deg, #818CF8 0%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
}
.prism-tagline {
    font-size: 0.78rem;
    color: #6B7280;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* ── Section headers ── */
.section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #5B5FEF;
    margin: 1.5rem 0 0.6rem;
}

/* ── Stat cards row ── */
.stat-row {
    display: flex;
    gap: 1rem;
    margin: 1.25rem 0;
}
.stat-card {
    flex: 1;
    background: #141B35;
    border: 1px solid #1E2845;
    border-radius: 12px;
    padding: 1rem 1.25rem;
}
.stat-card .stat-val {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: #C4C6FF;
    line-height: 1;
}
.stat-card .stat-lbl {
    font-size: 0.72rem;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-top: 0.35rem;
}

/* ── Winner card ── */
.winner-card {
    background: linear-gradient(135deg, #1A1F45 0%, #1C163A 100%);
    border: 1px solid #3730A3;
    border-radius: 16px;
    padding: 1.75rem 2rem;
    display: flex;
    align-items: center;
    gap: 2rem;
    margin: 1.25rem 0;
    animation: pulse-border 2s ease-out 1;
}
@keyframes pulse-border {
    0%   { box-shadow: 0 0 0 0 rgba(91, 95, 239, 0.6); }
    70%  { box-shadow: 0 0 0 16px rgba(91, 95, 239, 0); }
    100% { box-shadow: 0 0 0 0 rgba(91, 95, 239, 0); }
}
.winner-trophy { font-size: 2.5rem; }
.winner-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #E8EAF6;
}
.winner-score {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818CF8, #C084FC);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-left: auto;
}

/* ── Train button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #5B5FEF 0%, #7C3AED 100%);
    color: #fff;
    border: none;
    border-radius: 10px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    padding: 0.65rem 1.5rem;
    width: 100%;
    cursor: pointer;
    transition: opacity 0.2s;
}
div[data-testid="stButton"] > button:hover { opacity: 0.88; }

/* ── Selectbox ── */
div[data-testid="stSelectbox"] label {
    font-size: 0.78rem;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

/* ── Dataframe ── */
div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #1E2845;
}

/* ── Divider ── */
hr { border-color: #1E2845; margin: 1.5rem 0; }

/* ── Alert / success ── */
div[data-testid="stAlert"] {
    background: #0D2818;
    border: 1px solid #166534;
    border-radius: 10px;
    color: #86EFAC;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="prism-wordmark">🔷 Prism</div>', unsafe_allow_html=True)
    st.markdown('<div class="prism-tagline">Automated Machine Learning</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label">Dataset</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        label_visibility="collapsed",
    )

    target_column = None
    dataset = None

    if uploaded_file is not None:
        dataset = pd.read_csv(uploaded_file)
        st.markdown('<div class="section-label">Target Column</div>', unsafe_allow_html=True)
        target_column = st.selectbox(
            "Select the column to predict",
            options=dataset.columns,
            label_visibility="collapsed",
        )

        st.markdown("---")
        train_clicked = st.button("🚀 Run AutoML")
    else:
        train_clicked = False

# ── Main panel ────────────────────────────────────────────────────────────────
if dataset is None:
    # Empty state
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;
                height:70vh;gap:1rem;text-align:center;">
        <div style="font-size:3.5rem;">🔷</div>
        <div style="font-family:'Space Grotesk',sans-serif;font-size:2rem;font-weight:700;
                    background:linear-gradient(135deg,#818CF8,#C084FC);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    background-clip:text;">
            Drop a dataset. Get predictions.
        </div>
        <div style="color:#6B7280;font-size:0.95rem;max-width:420px;line-height:1.6;">
            Upload a CSV in the sidebar, pick a target column, and Prism will clean your data,
            engineer features, and benchmark multiple models automatically.
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    # ── Dataset overview ──
    st.markdown('<div class="section-label">Dataset Overview</div>', unsafe_allow_html=True)

    missing = int(dataset.isnull().sum().sum())
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-card">
            <div class="stat-val">{dataset.shape[0]:,}</div>
            <div class="stat-lbl">Rows</div>
        </div>
        <div class="stat-card">
            <div class="stat-val">{dataset.shape[1]}</div>
            <div class="stat-lbl">Columns</div>
        </div>
        <div class="stat-card">
            <div class="stat-val">{missing:,}</div>
            <div class="stat-lbl">Missing Values</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Preview data", expanded=False):
        st.dataframe(dataset.head(10), use_container_width=True)

    st.markdown("---")

    # ── Training ──
    if train_clicked:
        with st.spinner("Prism is training models — this may take a moment…"):
            try:
                results_df, best_model, best_score = auto_train_model(dataset, target_column)

                st.markdown('<div class="section-label">Best Model</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="winner-card">
                    <div class="winner-trophy">🏆</div>
                    <div>
                        <div class="winner-name">{best_model}</div>
                        <div style="font-size:0.78rem;color:#6B7280;margin-top:0.25rem;">Top performer</div>
                    </div>
                    <div class="winner-score">{best_score:.2%}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown('<div class="section-label">Model Leaderboard</div>', unsafe_allow_html=True)
                st.dataframe(results_df, use_container_width=True)

            except Exception as e:
                st.error(f"Training failed: {e}")
    else:
        st.markdown("""
        <div style="background:#141B35;border:1px dashed #1E2845;border-radius:14px;
                    padding:3rem 2rem;text-align:center;color:#4B5563;">
            <div style="font-size:2rem;margin-bottom:0.75rem;">⚡</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1rem;
                        font-weight:600;color:#6B7280;">
                Ready to train
            </div>
            <div style="font-size:0.85rem;margin-top:0.4rem;">
                Hit <strong style="color:#818CF8;">Run AutoML</strong> in the sidebar to start
            </div>
        </div>
        """, unsafe_allow_html=True)