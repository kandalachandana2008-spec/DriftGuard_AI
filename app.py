from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from modules.data_loader import load_csv_bytes, load_sample_datasets
from modules.drift_detection import SIGNIFICANCE_LEVEL, detect_drift
from modules.preprocessing import preprocess_datasets
from modules.report_generator import create_csv_report, create_pdf_report
from modules.statistical_analysis import (
    analyze_dataset,
    compare_statistics,
    distribution_diagnostics,
)
from modules.visualization import (
    correlation_heatmap,
    distribution_comparison,
    risk_bar_chart,
)


PAGES = [
    "Home Dashboard",
    "Dataset Upload",
    "Statistical Analysis",
    "Drift Detection",
    "Data Visualization",
    "Feature Risk Ranking",
    "Reports and Recommendations",
    "About Project",
]

st.set_page_config(
    page_title="DriftGuard AI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
      color-scheme: light;
      --dg-navy: #17365D;
      --dg-text: #263445;
      --dg-muted: #607086;
      --dg-blue: #2563EB;
      --dg-border: #DCE7F3;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
      background: #FFFFFF;
      color: var(--dg-text);
    }
    [data-testid="stHeader"] { background: rgba(255, 255, 255, .96); }
    [data-testid="stSidebar"] {
      background: #F3F7FC;
      border-right: 1px solid var(--dg-border);
    }
    [data-testid="stSidebar"] > div:first-child { background: #F3F7FC; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3, h4 {
      color: var(--dg-navy);
      letter-spacing: -0.025em;
      font-weight: 700;
    }
    p, li, label, [data-testid="stMarkdownContainer"] {
      color: var(--dg-text);
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] p {
      color: var(--dg-muted);
    }
    .hero {
      padding: 1.6rem 1.8rem;
      border: 1px solid var(--dg-border);
      border-radius: 16px;
      background: linear-gradient(120deg, #F3F7FC, #FFFFFF 72%);
      box-shadow: 0 8px 24px rgba(23, 54, 93, .06);
      margin-bottom: 1.25rem;
    }
    .hero-kicker {
      color: var(--dg-blue);
      text-transform: uppercase;
      letter-spacing: .12em;
      font-size: .75rem;
      font-weight: 700;
    }
    .hero h1 { margin-top: .35rem; margin-bottom: .45rem; }
    .hero p { color: var(--dg-muted); margin-bottom: 0; line-height: 1.6; }
    .metric-card {
      background: #FFFFFF;
      border: 1px solid var(--dg-border);
      border-radius: 14px;
      padding: 1.1rem 1.2rem;
      min-height: 108px;
      box-shadow: 0 4px 14px rgba(23, 54, 93, .06);
    }
    .metric-label { color: var(--dg-muted); font-size: .84rem; margin-bottom: .4rem; }
    .metric-value { color: var(--dg-navy); font-size: 1.75rem; font-weight: 750; }
    .small-note { color: var(--dg-muted); font-size: .88rem; }
    .status-pill {
      padding: .2rem .55rem;
      border-radius: 999px;
      font-size: .82rem;
      background: #EFF6FF;
      color: #1D4ED8;
      border: 1px solid #BFDBFE;
    }
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
      border: 1px solid var(--dg-border);
      border-radius: 10px;
      overflow: hidden;
      background: #FFFFFF;
    }
    [data-testid="stExpander"] {
      border: 1px solid var(--dg-border);
      border-radius: 12px;
      background: #FFFFFF;
    }
    [data-testid="stAlert"] { border-radius: 10px; }
    [data-testid="stAlert"][kind="success"] { background: #ECFDF3; }
    [data-testid="stAlert"][kind="warning"] { background: #FFFBEB; }
    .stButton > button,
    [data-testid="stDownloadButton"] > button,
    button[kind="primary"] {
      background: var(--dg-blue);
      color: #FFFFFF;
      border: 1px solid var(--dg-blue);
      border-radius: 8px;
      font-weight: 600;
      transition: background-color .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover,
    button[kind="primary"]:hover {
      background: #1D4ED8;
      border-color: #1D4ED8;
      color: #FFFFFF;
      box-shadow: 0 3px 10px rgba(37, 99, 235, .2);
    }
    .stButton > button:focus,
    [data-testid="stDownloadButton"] > button:focus {
      outline: 3px solid rgba(37, 99, 235, .25);
      outline-offset: 2px;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
      color: var(--dg-navy);
      letter-spacing: -.02em;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
      color: var(--dg-text);
    }
    [data-testid="stSidebar"] hr { border-color: var(--dg-border); }
    [data-baseweb="input"],
    [data-baseweb="select"] > div,
    [data-testid="stFileUploader"] section {
      background: #FFFFFF;
      border-color: #CBD8E6;
      color: var(--dg-text);
    }
    [data-testid="stPlotlyChart"] {
      border: 1px solid #E5ECF4;
      border-radius: 10px;
      background: #FFFFFF;
      padding: .25rem;
    }
    @media (max-width: 700px) {
      .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
      .hero { padding: 1.2rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str, detail: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="small-note">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def display_dataframe(frame: pd.DataFrame | pd.Series, **kwargs: Any) -> None:
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    styled_frame = frame.style.set_table_styles(
        [
            {
                "selector": "tbody tr:nth-child(even)",
                "props": [("background-color", "#F8FAFC")],
            }
        ]
    )
    st.dataframe(styled_frame, **kwargs)


def table_frame(frame: pd.DataFrame, *, height: int = 350) -> None:
    display_dataframe(frame, width="stretch", hide_index=True, height=height)


def show_feature_alignment(processed: dict[str, Any]) -> None:
    incompatible = processed["incompatible_features"]
    if incompatible:
        st.warning("Some shared columns have incompatible types and were excluded.")
        table_frame(pd.DataFrame(incompatible), height=150)
    if processed["training_only"] or processed["incoming_only"]:
        st.info(
            "Only shared, type-compatible features are compared. "
            f"Training-only: {', '.join(processed['training_only']) or 'none'} · "
            f"Incoming-only: {', '.join(processed['incoming_only']) or 'none'}."
        )


def bayes_demo() -> None:
    st.subheader("Bayes' theorem · educational demonstration")
    st.caption(
        "Explore how a prior belief changes after assumed evidence. These user-selected "
        "likelihoods are illustrative and are not inferred from the drift tests."
    )
    left, right = st.columns(2)
    with left:
        prior = st.slider("Prior probability of a condition", 0.01, 0.99, 0.10, 0.01)
        sensitivity = st.slider("P(evidence | condition)", 0.01, 0.99, 0.85, 0.01)
    with right:
        false_positive = st.slider(
            "P(evidence | no condition)", 0.01, 0.99, 0.10, 0.01
        )
        st.markdown(
            r"Posterior: $P(H|E)=\frac{P(E|H)P(H)}{P(E|H)P(H)+P(E|\neg H)P(\neg H)}$"
        )
    denominator = sensitivity * prior + false_positive * (1.0 - prior)
    posterior = sensitivity * prior / denominator if denominator else 0.0
    st.metric("Posterior probability after evidence", f"{posterior:.1%}")


def render_home(
    raw_training: pd.DataFrame,
    raw_incoming: pd.DataFrame,
    processed: dict[str, Any],
    test_results: pd.DataFrame,
    ranking: pd.DataFrame,
    source_label: str,
) -> None:
    st.markdown(
        '<div class="hero"><div class="hero-kicker">Statistical monitoring workspace</div>'
        '<h1>DriftGuard AI</h1><p>Compare a trusted reference population with incoming '
        "data using statistical tests, interpretable effect sizes, and risk-ranked actions.</p></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Active source: {source_label} · Latest analysis: "
        f"{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}"
    )
    significant = int(ranking["statistical_drift"].sum()) if not ranking.empty else 0
    feature_count = len(ranking)
    left, mid_left, mid_right, right = st.columns(4)
    with left:
        metric_card("Comparable features", str(feature_count), "Shared, compatible columns")
    with mid_left:
        metric_card("Features with detected drift", str(significant), f"Primary-test p < {SIGNIFICANCE_LEVEL:.2f}")
    with mid_right:
        metric_card("No significant drift", str(feature_count - significant), "Do not reject H0")
    with right:
        high_risks = int((ranking["risk_category"] == "High").sum()) if not ranking.empty else 0
        metric_card("High-risk features", str(high_risks), "Magnitude-weighted ranking")

    show_feature_alignment(processed)
    if feature_count:
        if significant:
            st.warning(
                f"{significant} of {feature_count} comparable features show statistically "
                "significant evidence of distribution change at alpha=0.05."
            )
        else:
            st.success("No comparable feature shows statistically significant drift at alpha=0.05.")
        chart_col, summary_col = st.columns([1.25, 1])
        with chart_col:
            st.plotly_chart(risk_bar_chart(ranking.head(10)), width="stretch")
        with summary_col:
            st.subheader("Most affected features")
            table_frame(
                ranking[
                    [
                        "feature",
                        "feature_type",
                        "p_value",
                        "drift_magnitude",
                        "risk_score",
                        "risk_category",
                    ]
                ].head(8),
                height=330,
            )
    else:
        st.warning("No features are currently eligible for comparison. Check dataset alignment and row counts.")

    with st.expander("Active data overview"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Training / reference**")
            st.write(f"{raw_training.shape[0]:,} rows × {raw_training.shape[1]} columns")
            display_dataframe(raw_training.head(5), width="stretch", hide_index=True)
        with col_b:
            st.markdown("**Incoming / production**")
            st.write(f"{raw_incoming.shape[0]:,} rows × {raw_incoming.shape[1]} columns")
            display_dataframe(raw_incoming.head(5), width="stretch", hide_index=True)


def render_upload_page() -> None:
    st.title("Dataset Upload")
    st.write(
        "Use the bundled synthetic pair for a quick demonstration, or upload two CSV files. "
        "Uploaded data is analyzed locally in this Streamlit process."
    )
    st.info(
        "Sample data is synthetic and seeded for reproducibility. It intentionally shifts "
        "Income, Transaction_Amount, Gender, City, and Product_Category."
    )
    training_file = st.file_uploader(
        "Training / reference CSV", type=["csv"], key="training_upload"
    )
    incoming_file = st.file_uploader(
        "Incoming / production CSV", type=["csv"], key="incoming_upload"
    )
    if st.button("Load uploaded datasets", type="primary", width="content"):
        if training_file is None or incoming_file is None:
            st.error("Select both CSV files before loading.")
        else:
            try:
                training_frame = load_csv_bytes(
                    training_file.getvalue(), training_file.name
                )
                incoming_frame = load_csv_bytes(
                    incoming_file.getvalue(), incoming_file.name
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["uploaded_training"] = training_frame
                st.session_state["uploaded_incoming"] = incoming_frame
                st.success(
                    f"Loaded {training_frame.shape[0]:,} training rows and "
                    f"{incoming_frame.shape[0]:,} incoming rows. Select “Uploaded datasets” "
                    "in the sidebar to analyze them."
                )

    if "uploaded_training" in st.session_state:
        st.subheader("Currently loaded upload")
        a, b = st.columns(2)
        with a:
            st.write("Training preview")
            display_dataframe(
                st.session_state["uploaded_training"].head(8),
                width="stretch",
                hide_index=True,
            )
        with b:
            st.write("Incoming preview")
            display_dataframe(
                st.session_state["uploaded_incoming"].head(8),
                width="stretch",
                hide_index=True,
            )


def render_statistics(processed: dict[str, Any]) -> None:
    st.title("Statistical Analysis")
    st.write(
        "Descriptive statistics summarize each dataset independently. Imputation values are "
        "learned from the training dataset and applied to both sides."
    )
    show_feature_alignment(processed)
    training = processed["training"]
    incoming = processed["incoming"]
    numeric = processed["numeric_features"]
    categorical = processed["categorical_features"]
    if not numeric and not categorical:
        st.warning("There are no compatible features to analyze.")
        return

    st.subheader("Dataset preview · preprocessed")
    preview_a, preview_b = st.columns(2)
    with preview_a:
        st.caption("Training")
        display_dataframe(training.head(8), width="stretch", hide_index=True)
    with preview_b:
        st.caption("Incoming")
        display_dataframe(incoming.head(8), width="stretch", hide_index=True)

    train_analysis = analyze_dataset(training, numeric, categorical)
    incoming_analysis = analyze_dataset(incoming, numeric, categorical)
    st.subheader("Training vs incoming feature comparison")
    table_frame(compare_statistics(training, incoming, numeric, categorical), height=360)

    if numeric:
        st.subheader("Numerical distribution diagnostics")
        st.caption(
            "Normality p-values use D'Agostino's K-squared test where the sample is large enough. "
            "Uniform ranges and normal fit parameters are descriptive; Poisson is considered only "
            "for non-negative integer-valued features."
        )
        diag_train = distribution_diagnostics(training, numeric).assign(Dataset="Training")
        diag_incoming = distribution_diagnostics(incoming, numeric).assign(Dataset="Incoming")
        table_frame(pd.concat([diag_train, diag_incoming], ignore_index=True), height=320)

        st.subheader("Covariance and correlation")
        matrix_left, matrix_right = st.columns(2)
        with matrix_left:
            st.plotly_chart(
                correlation_heatmap(
                    train_analysis["covariance"],
                    "Training covariance matrix",
                    fixed_range=False,
                ),
                width="stretch",
            )
        with matrix_right:
            st.plotly_chart(
                correlation_heatmap(
                    incoming_analysis["covariance"],
                    "Incoming covariance matrix",
                    fixed_range=False,
                ),
                width="stretch",
            )
        with st.expander("Correlation matrices"):
            col_a, col_b = st.columns(2)
            with col_a:
                st.caption("Training correlation")
                display_dataframe(train_analysis["correlation"], width="stretch")
            with col_b:
                st.caption("Incoming correlation")
                display_dataframe(incoming_analysis["correlation"], width="stretch")

    if categorical:
        selected_category = st.selectbox("Frequency distribution feature", categorical)
        frequency_left, frequency_right = st.columns(2)
        with frequency_left:
            st.caption("Training frequencies")
            display_dataframe(
                train_analysis["frequencies"][selected_category].rename("Count"),
                width="stretch",
            )
        with frequency_right:
            st.caption("Incoming frequencies")
            display_dataframe(
                incoming_analysis["frequencies"][selected_category].rename("Count"),
                width="stretch",
            )

    missing = processed["missing_summary"]
    with st.expander("Missing values before imputation"):
        if missing.empty:
            st.write("No aligned features.")
        else:
            table_frame(missing, height=220)


def render_drift(test_results: pd.DataFrame, ranking: pd.DataFrame) -> None:
    st.title("Drift Detection")
    st.markdown(
        "**H₀:** no significant distribution change.  \n"
        "**H₁:** a significant distribution change exists.  \n"
        f"Significance level: **α = {SIGNIFICANCE_LEVEL:.2f}**. For KS and Chi-Square, "
        "p < α rejects H₀; p ≥ α means do not reject H₀."
    )
    st.caption(
        "PSI, Wasserstein distance, and Jensen–Shannon divergence are magnitude measures, "
        "not p-values. They should not be read as hypothesis-test significance."
    )
    if test_results.empty:
        st.warning("No feature had enough valid observations to run the selected tests.")
        return
    test_names = ["All tests"] + sorted(test_results["test_name"].unique().tolist())
    selected_test = st.selectbox("Filter by statistical method", test_names)
    visible = test_results if selected_test == "All tests" else test_results[
        test_results["test_name"] == selected_test
    ]
    display = visible.rename(
        columns={
            "feature": "Feature",
            "test_name": "Statistical test",
            "statistic": "Test statistic",
            "p_value": "P-value",
            "drift_status": "Drift status",
            "explanation": "Interpretation",
            "drift_magnitude": "Magnitude value",
            "magnitude_metric": "Magnitude metric",
        }
    )
    table_frame(display, height=430)
    st.subheader("Primary-test feature decisions")
    if not ranking.empty:
        table_frame(
            ranking[
                [
                    "feature",
                    "primary_test",
                    "test_statistic",
                    "p_value",
                    "statistical_drift",
                    "drift_magnitude",
                    "magnitude_metric",
                ]
            ].rename(
                columns={
                    "feature": "Feature",
                    "primary_test": "Primary test",
                    "test_statistic": "Test statistic",
                    "p_value": "P-value",
                    "statistical_drift": "Reject H0",
                    "drift_magnitude": "Magnitude",
                    "magnitude_metric": "Magnitude metric",
                }
            ),
            height=330,
        )


def render_visualization(processed: dict[str, Any], ranking: pd.DataFrame) -> None:
    st.title("Data Visualization")
    features = processed["numeric_features"] + processed["categorical_features"]
    if not features:
        st.warning("No compatible features are available to visualize.")
        return
    selected_feature = st.selectbox("Feature to compare", features)
    feature_type = (
        "Numerical"
        if selected_feature in processed["numeric_features"]
        else "Categorical"
    )
    st.plotly_chart(
        distribution_comparison(
            processed["training"],
            processed["incoming"],
            selected_feature,
            feature_type,
        ),
        width="stretch",
    )
    matched = ranking[ranking["feature"] == selected_feature]
    if not matched.empty:
        result = matched.iloc[0]
        label = "statistically significant drift" if result["statistical_drift"] else "no significant drift"
        st.info(
            f"{selected_feature}: {label}; {result['magnitude_metric']} = "
            f"{result['drift_magnitude']:.4g}; risk = {result['risk_score']:.1f}/100 "
            f"({result['risk_category']})."
        )


def render_ranking(ranking: pd.DataFrame) -> None:
    st.title("Feature Risk Ranking")
    st.markdown(
        "Risk score = **50 × significance indicator + 50 × normalized magnitude**. "
        "For numeric features, magnitude is normalized as `1 − exp(−PSI)`; for categorical "
        "features, Jensen–Shannon divergence is already on a 0–1 scale. The score does not "
        "collapse p-value and effect size into one drift claim: both remain visible."
    )
    st.caption("Low < 30 · Medium 30–69.9 · High ≥ 70")
    if ranking.empty:
        st.warning("No comparable features have sufficient observations for ranking.")
        return
    st.plotly_chart(risk_bar_chart(ranking), width="stretch")
    display = ranking.rename(
        columns={
            "feature": "Feature",
            "feature_type": "Feature type",
            "primary_test": "Statistical test",
            "test_statistic": "Test statistic",
            "p_value": "P-value",
            "statistical_drift": "Significant drift",
            "drift_magnitude": "Drift magnitude",
            "magnitude_metric": "Magnitude metric",
            "wasserstein_distance": "Wasserstein distance",
            "risk_score": "Risk score",
            "risk_category": "Risk category",
            "recommended_action": "Recommended action",
        }
    )
    table_frame(display, height=450)


def render_reports(
    ranking: pd.DataFrame,
    test_results: pd.DataFrame,
    raw_training: pd.DataFrame,
    raw_incoming: pd.DataFrame,
    source_label: str,
) -> None:
    st.title("Reports and Recommendations")
    if ranking.empty:
        st.warning("No feature results are available to report.")
        return
    significant = int(ranking["statistical_drift"].sum())
    high = int((ranking["risk_category"] == "High").sum())
    if high:
        st.error(
            f"{high} feature(s) are in the High risk band. Review the ranked actions below "
            "before relying on the incoming data."
        )
    elif significant:
        st.warning(
            f"{significant} feature(s) show statistically significant drift. Validate their "
            "business impact and monitor downstream model performance."
        )
    else:
        st.success(
            "No statistically significant drift was detected. Continue routine monitoring; "
            "this is not proof that model quality is unchanged."
        )
    st.subheader("Decision support")
    for row in ranking.itertuples(index=False):
        with st.container(border=True):
            st.markdown(
                f"**{row.feature}** · {row.risk_category} risk · "
                f"score {row.risk_score:.1f}/100"
            )
            st.write(row.recommended_action)
            st.caption(
                f"{'Significant' if row.statistical_drift else 'Not significant'} by "
                f"{row.primary_test} (p={row.p_value:.4g}); magnitude "
                f"{row.drift_magnitude:.4g} {row.magnitude_metric}."
            )
    st.subheader("Download analysis")
    col_csv, col_pdf = st.columns(2)
    with col_csv:
        st.download_button(
            "Download feature report (CSV)",
            data=create_csv_report(ranking),
            file_name="driftguard_feature_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_pdf:
        st.download_button(
            "Download analysis report (PDF)",
            data=create_pdf_report(
                ranking,
                test_results,
                len(raw_training),
                len(raw_incoming),
                source_label,
                SIGNIFICANCE_LEVEL,
            ),
            file_name="driftguard_analysis_report.pdf",
            mime="application/pdf",
            width="stretch",
        )


def render_about() -> None:
    st.title("About DriftGuard AI")
    st.markdown(
        """
        ### Project objective
        Detect changes between original training data and incoming production data with
        probability distributions, hypothesis testing, and interpretable effect-size measures.

        ### Statistical methods
        - **Numerical:** two-sample Kolmogorov–Smirnov test, Population Stability Index, and
          Wasserstein distance.
        - **Categorical:** Pearson Chi-Square test and Jensen–Shannon divergence.
        - **Descriptive:** mean, sample variance, standard deviation, frequency counts,
          normality diagnostics, normal/uniform distribution summaries, and Poisson lambda
          where integer-count assumptions apply.

        ### Limitations to explain in a presentation
        1. A significant p-value indicates evidence of distributional difference, not model
           failure or causality.
        2. Practical magnitude and statistical significance are separate signals. The ranked
           risk score combines them for prioritization but preserves both in the tables.
        3. The chi-square approximation can be weak with sparse categories. Consider grouping
           rare categories or collecting more observations when expected counts are small.
        4. Imputation uses reference/training statistics to avoid learning fill values from
           the incoming population. Data quality and missingness should still be reviewed.
        5. This application does not train a model or test model accuracy; it monitors input
           feature distributions.
        """
    )
    with st.expander("Faculty demonstration flow"):
        st.markdown(
            """
            1. Open **Home Dashboard** and introduce the training/reference and incoming datasets.
            2. In **Dataset Upload**, choose the bundled synthetic example or load your own pair.
            3. Use **Statistical Analysis** to show summary statistics, missing-value handling,
               frequency counts, and correlation.
            4. In **Drift Detection**, explain H0/H1 and demonstrate KS and Chi-Square p-values;
               contrast them with PSI, Wasserstein, and Jensen–Shannon magnitude.
            5. Choose a feature in **Data Visualization** and discuss the distribution shift.
            6. Open **Feature Risk Ranking** to explain significance plus normalized magnitude.
            7. Finish in **Reports and Recommendations** and download both report formats.
            8. Use the Bayes demonstration on the Home page to illustrate prior and evidence
               updating; clarify that it is educational and independent from the test pipeline.
            """
        )


st.sidebar.markdown("## ◈ DriftGuard AI")
st.sidebar.caption("Statistical drift monitoring")
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
st.sidebar.divider()
source_choice = st.sidebar.radio(
    "Data source",
    ["Synthetic demo", "Uploaded datasets"],
    key="dataset_source",
    help="The uploaded option is available after loading both CSV files on Dataset Upload.",
)

if source_choice == "Synthetic demo":
    try:
        raw_training, raw_incoming = load_sample_datasets()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    source_label = "Synthetic demonstration data"
else:
    if "uploaded_training" not in st.session_state or "uploaded_incoming" not in st.session_state:
        raw_training = pd.DataFrame()
        raw_incoming = pd.DataFrame()
        source_label = "Uploaded datasets (not loaded)"
    else:
        raw_training = st.session_state["uploaded_training"]
        raw_incoming = st.session_state["uploaded_incoming"]
        source_label = "User-uploaded datasets"

if page == "Dataset Upload":
    render_upload_page()
    st.stop()

if raw_training.empty or raw_incoming.empty:
    st.title(page)
    st.warning(
        "No uploaded dataset pair is active. Load both CSV files on the Dataset Upload page, "
        "or switch the sidebar to Synthetic demo."
    )
    st.stop()

try:
    processed = preprocess_datasets(raw_training, raw_incoming)
except (ValueError, TypeError) as exc:
    st.error(f"Could not preprocess these datasets: {exc}")
    st.stop()

if processed["numeric_features"] or processed["categorical_features"]:
    test_results, ranking = detect_drift(
        processed["training"],
        processed["incoming"],
        processed["numeric_features"],
        processed["categorical_features"],
        alpha=SIGNIFICANCE_LEVEL,
    )
else:
    test_results = pd.DataFrame()
    ranking = pd.DataFrame()

if page == "Home Dashboard":
    render_home(raw_training, raw_incoming, processed, test_results, ranking, source_label)
    st.divider()
    bayes_demo()
elif page == "Statistical Analysis":
    render_statistics(processed)
elif page == "Drift Detection":
    render_drift(test_results, ranking)
elif page == "Data Visualization":
    render_visualization(processed, ranking)
elif page == "Feature Risk Ranking":
    render_ranking(ranking)
elif page == "Reports and Recommendations":
    render_reports(ranking, test_results, raw_training, raw_incoming, source_label)
elif page == "About Project":
    render_about()
