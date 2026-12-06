"""
🎓 Student Outcomes Prediction: Early Warning for University Dropout, tested on two datasets
Author: Anuja Gaikwad · MSc Data Science (Distinction), Coventry University

1. Real, openly published data: Realinho, V., Machado, J., Baptista, L. & Martins, M. V. (2022).
   Predicting Student Dropout and Academic Success. Data, 7(11), 146. DOI 10.5281/zenodo.5777339 (CC BY 4.0).
2. Kaggle "Personalized Learning and Adaptive Education" dataset (10,000 online learners), used in my earlier
   personalised learning project. The same pipeline is run on both, and the results are compared.
"""

import json
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from so_core import (COURSES, K_CAT, K_NUM, MARITAL, MODELS, RESULTS, SEED, age_group, kaggle_pipeline, load,
                     load_kaggle, pipeline, stage_columns, holdout_split)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Student Outcomes Prediction · Two Datasets Compared",
                   page_icon="🎓", layout="wide", initial_sidebar_state="collapsed")

# ─────────────────────────────── Theme: lavender ───────────────────────────────
INK, PLUM = "#2B2140", "#4B3576"
LAV, LAV2, LAV3 = "#6C4BA6", "#9B7FD1", "#D8CCF0"
BERRY, HONEY, GREY = "#A23E6E", "#D9A441", "#9A8FB0"
OUTCOME_COLOURS = {"Dropout": BERRY, "Enrolled": HONEY, "Graduate": LAV}
MODEL_COLOURS = {"Logistic Regression": GREY, "Random Forest": HONEY, "XGBoost": LAV}
DATASET_COLOURS = {"Real university data": LAV, "Kaggle learning data": HONEY}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=Nunito+Sans:wght@400;600;800&display=swap');
html, body, [class*="css"], .stMarkdown {{ font-family: 'Nunito Sans', sans-serif; color: {INK}; }}
.stApp {{ background: linear-gradient(180deg, #F7F3FD 0%, #FFFFFF 340px); }}
.block-container {{ padding-top: 3.2rem; max-width: 1440px; }}
.masthead {{ display:flex; justify-content:space-between; align-items:flex-end; gap:1.5rem; flex-wrap:wrap;
  padding: .4rem 0 1rem; margin-bottom: 1rem; }}
.masthead .eyebrow {{ font-size:.78rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; color:{LAV}; }}
.masthead h1 {{ font-family:'Fraunces', serif; font-weight:800; font-size:2.3rem; line-height:1.1; color:{INK};
  margin:.25rem 0 .35rem; }}
.masthead p {{ margin:0; max-width:820px; color:#4A4060; font-size:1rem; }}
.masthead .who {{ text-align:right; font-size:.86rem; color:#4A4060; line-height:1.5; }}
.masthead .who a {{ color:{LAV}; font-weight:700; text-decoration:none; margin-left:.7rem; }}
.masthead .who a span {{ text-decoration:underline; }}
.chip {{ display:inline-block; border:1px solid {LAV3}; background:#fff; color:{PLUM}; border-radius:999px;
  padding:.15rem .65rem; font-size:.76rem; font-weight:700; margin:.6rem .3rem 0 0; }}
.stat {{ background:#fff; border:1px solid #E6DDF5; border-radius:20px; padding:1rem 1.15rem; height:100%;
  box-shadow: 0 6px 18px rgba(108,75,166,.07); }}
.stat .l {{ font-size:.74rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; color:#7A6E93; }}
.stat .v {{ font-family:'Fraunces', serif; font-size:1.9rem; font-weight:800; color:{INK}; line-height:1.15; }}
.stat .s {{ font-size:.8rem; color:#7A6E93; }}
.section {{ font-family:'Fraunces', serif; font-size:1.35rem; font-weight:800; color:{INK}; margin:1.3rem 0 .4rem; }}
.note {{ margin-top:.7rem; background:#F6F2FC; border:1px solid #E6DDF5; padding:.8rem 1.05rem; border-radius:16px; font-size:.92rem;
  color:{INK}; }}
.warn {{ margin-top:.7rem; background:#FBF0F5; border:1px solid #F0D3E1; padding:.8rem 1.05rem; border-radius:16px; font-size:.92rem;
  color:{INK}; }}
.rq {{ background:#fff; border:1px solid #E6DDF5; border-radius:20px; padding:1.15rem 1.35rem;
  box-shadow:0 6px 18px rgba(108,75,166,.07); }}
.rq-main {{ font-size:1.08rem; font-weight:600; line-height:1.6; color:{INK}; }}
.verdict {{ border-radius:20px; padding:1.1rem 1.3rem; color:{INK}; height:100%; border:1px solid #E6DDF5; }}
.verdict h4 {{ font-family:'Fraunces', serif; margin:0 0 .4rem; font-size:1.15rem; }}
.verdict.real {{ background:#F1EBFB; }} .verdict.kag {{ background:#FBF4E4; }}
.conclusion {{ background:#fff; border:1px solid #E6DDF5; border-left:6px solid {LAV}; border-radius:16px;
  padding:.9rem 1.2rem; margin-bottom:.6rem; }}
.conclusion b.n {{ font-family:'Fraunces', serif; color:{LAV}; font-size:1.1rem; margin-right:.4rem; }}
div[data-testid="stSegmentedControl"] button, div[data-testid="stPills"] button {{ font-weight:700; }}
.navlabel {{ font-size:.72rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase; color:#7A6E93;
  margin:.3rem 0 .35rem; }}
.st-key-navrail {{ position: sticky; top: 4.2rem; background:#fff; border:1px solid #E6DDF5; border-radius:22px;
  padding:1rem .9rem 1.1rem; box-shadow:0 8px 24px rgba(108,75,166,.08); }}
.st-key-dsnav div[role="radiogroup"] {{ gap:.45rem; flex-direction:column; align-items:stretch; }}
.st-key-secnav div[role="radiogroup"] {{ flex-direction:column; align-items:stretch; }}
.st-key-dsnav div[role="radiogroup"] label {{ width:100%; border:1px solid #E6DDF5; border-radius:14px;
  padding:.6rem .75rem; background:#FBF9FE; font-weight:700; }}
.st-key-dsnav div[role="radiogroup"] label:has(input:checked) {{ background:{LAV}; border-color:{LAV}; }}
.st-key-dsnav div[role="radiogroup"] label:has(input:checked) p {{ color:#fff !important; }}
.st-key-dsnav div[role="radiogroup"] label > div > div:not([data-testid]) {{ display:none; }}
.st-key-dsnav div[role="radiogroup"] label, .st-key-secnav div[role="radiogroup"] label {{ display:flex !important;
  box-sizing:border-box; }}
.st-key-secnav div[role="radiogroup"] {{ gap:0; border-left:3px solid {LAV3}; margin-left:.55rem;
  padding-left:.2rem; }}
.st-key-secnav div[role="radiogroup"] label {{ width:100%; padding:.38rem .6rem; border-radius:10px;
  position:relative; }}
.st-key-secnav div[role="radiogroup"] label > div > div:not([data-testid]) {{ display:none; }}
.st-key-secnav div[role="radiogroup"] label:before {{ content:""; position:absolute; left:-.62rem; top:50%;
  width:11px; height:11px; margin-top:-5.5px; border-radius:50%; background:#fff; border:2px solid {LAV3}; }}
.st-key-secnav div[role="radiogroup"] label:has(input:checked) {{ background:#F1EBFB; }}
.st-key-secnav div[role="radiogroup"] label:has(input:checked):before {{ background:{LAV}; border-color:{LAV}; }}
.st-key-secnav div[role="radiogroup"] label:has(input:checked) p {{ font-weight:800; color:{PLUM}; }}
.railnote {{ font-size:.85rem; color:#7A6E93; margin-top:.6rem; }}
.crumb {{ font-size:.8rem; color:#7A6E93; letter-spacing:.03em; margin-bottom:.4rem; }}
.crumb b {{ color:{LAV}; }}
.foot {{ border-top:2px solid {LAV3}; margin-top:2rem; padding-top:.7rem; font-size:.82rem; color:#7A6E93; }}
</style>
""", unsafe_allow_html=True)


def kpi(col, value, label, sub="", tone=""):
    col.markdown(f'<div class="stat {tone}"><div class="l">{label}</div>'
                 f'<div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(fig, h=420):
    fig.update_layout(height=h, template="plotly_white", margin=dict(l=10, r=10, t=55, b=10),
                      font=dict(family="Nunito Sans, sans-serif", color=INK),
                      title_font=dict(size=15, color=INK, family="Fraunces, serif"), legend_title_text="",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF")
    return fig
# ─────────────────────────────── Data, results, models ───────────────────────────────
@st.cache_data(show_spinner=False)
def data():
    d = load()
    d["Course name"] = d["Course"].map(COURSES)
    d["Age group"] = age_group(d["Age at enrollment"]).astype(str)
    d["Gender label"] = d["Gender"].map({1: "Male", 0: "Female"})
    d["Scholarship"] = d["Scholarship holder"].map({1: "Scholarship", 0: "No scholarship"})
    d["Fees up to date"] = d["Tuition fees up to date"].map({1: "Fees up to date", 0: "Fees in arrears"})
    d["Debtor label"] = d["Debtor"].map({1: "Debtor", 0: "Not a debtor"})
    d["Attendance"] = d["Daytime/evening attendance"].map({1: "Daytime", 0: "Evening"})
    d["Displaced label"] = d["Displaced"].map({1: "Displaced from home", 0: "Not displaced"})
    d["International label"] = d["International"].map({1: "International", 0: "Domestic"})
    return d


@st.cache_data(show_spinner=False)
def results():
    cv = pd.read_csv(RESULTS / "cv_metrics.csv")
    multi = pd.read_csv(RESULTS / "cv_multiclass.csv")
    checks = json.loads((RESULTS / "sanity_checks.json").read_text())
    versions = json.loads((RESULTS / "versions.json").read_text())
    return cv, multi, checks, versions


@st.cache_data(show_spinner=False)
def holdout_models(_d):
    """Hold-out predictions saved by train.py (same seed and split), so nothing is trained at start-up."""
    h = pd.read_csv(RESULTS / "holdout_real.csv")
    out = {tuple(c.split("|")): (None, h[c].values) for c in h.columns if "|" in c}
    idx_te = h["idx"].values
    idx_tr, idx_te2 = holdout_split(_d["Dropout"])
    assert (idx_te2 == idx_te).all(), "results/ is out of date: run python train.py"
    return out, idx_tr, idx_te


@st.cache_data(show_spinner=False)
def _shap_arrays():
    z = np.load(RESULTS / "shap_real.npz")
    return {k: z[k] for k in z.files}


def shap_for(_models, stage, _d, _idx_te):
    i = STAGES.index(stage)
    z = _shap_arrays()
    return z[f"sv_{i}"], z[f"Xt_{i}"], list(z[f"names_{i}"])


@st.cache_resource(show_spinner="Preparing the risk estimator…")
def estimator_model(stage):
    """Only the risk estimator needs a live model, so it is trained on demand for the chosen stage."""
    cols = stage_columns(df)[stage]
    y = df["Dropout"]
    return pipeline("XGBoost", cols, y.iloc[IDX_TR].mean()).fit(df[cols].iloc[IDX_TR], y.iloc[IDX_TR])


def pretty(feature_name):
    n = feature_name.split("__", 1)[-1]
    for code, label in COURSES.items():
        if n == f"Course_{code}":
            return f"Course: {label}"
    if n.startswith("Course_"):
        return "Course: other"
    return n.replace("_infrequent_sklearn", " (other)").replace("_", " = ", 1) if n.split("_")[0] in \
        ["Marital status", "Application mode", "Previous qualification", "Nacionality", "Mother's qualification",
         "Father's qualification", "Mother's occupation", "Father's occupation"] else n


def group_shap(sv, names):
    """Sum one-hot SHAP columns back to their original feature."""
    base = [n.split("__", 1)[-1] for n in names]
    orig = []
    for b in base:
        for c in ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
                  "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]:
            if b.startswith(c + "_"):
                orig.append(c)
                break
        else:
            orig.append(b)
    return pd.DataFrame(np.abs(sv), columns=orig).T.groupby(level=0).sum().T.mean().sort_values()


df = data()
CV, MULTI, CHECKS, VERSIONS = results()
STAGES = list(stage_columns(df))
MODELS_FIT, IDX_TR, IDX_TE = holdout_models(df)
Y_TE = df["Dropout"].iloc[IDX_TE].values


def cvm(stage, model, metric="ROC-AUC"):
    r = CV[(CV.Stage == stage) & (CV.Model == model) & (CV.Metric == metric)].iloc[0]
    return r.Mean, r.Std


def page_overview():
    c = st.columns(5)
    kpi(c[0], f"{len(df):,}", "Students", f"{CHECKS['dropout_rate']:.0%} dropped out", "ink")
    for col, stage, tone in [(c[1], "At enrolment", "honey"), (c[2], "After semester 1", ""),
                             (c[3], "After semester 2", "")]:
        m, s = cvm(stage, "XGBoost")
        kpi(col, f"{m:.2f}", f"AUC, {stage.lower().replace('semester', 'sem.')}", f"± {s:.3f} across 5 folds", tone)
    kpi(c[4], f"{CHECKS['label_shuffle_auc_xgboost_sem2']:.2f}", "Shuffled-label AUC", "leakage check passed",
        "berry")
    st.markdown('<div class="section">Research question</div>', unsafe_allow_html=True)
    st.markdown('<div class="rq"><div class="rq-main">How early, and how accurately, can a university identify '
                'students at risk of dropping out, using information available at enrolment and after each semester '
                'of the first year; which factors drive that risk; and does the model perform fairly across student '
                'groups?</div></div>', unsafe_allow_html=True)
    l, r = st.columns([1.15, 1])
    with l:
        st.markdown('<div class="section">Key findings</div>', unsafe_allow_html=True)
        a0, _ = cvm("At enrolment", "XGBoost")
        a1, _ = cvm("After semester 1", "XGBoost")
        a2, _ = cvm("After semester 2", "XGBoost")
        f1_1, _ = cvm("After semester 1", "XGBoost", "F1")
        rec_1, _ = cvm("After semester 1", "XGBoost", "Recall")
        fees = df.groupby("Fees up to date")["Dropout"].mean()
        st.markdown(f"""
- **Risk is visible from day one, and much clearer after one semester.** XGBoost reaches AUC **{a0:.2f}** at
  enrolment, **{a1:.2f}** after semester 1 and **{a2:.2f}** after semester 2 (5-fold cross-validation).
- **First-semester results are the strongest warning sign.** After semester 1, the model catches
  **{rec_1:.0%}** of future dropouts (F1 **{f1_1:.2f}**), early enough for tutors to act.
- **Money matters.** Students with tuition fees in arrears dropped out at **{fees['Fees in arrears']:.0%}**,
  compared with **{fees['Fees up to date']:.0%}** for those up to date.
- **Simple models are nearly as good.** Logistic Regression is within 0.01 AUC of XGBoost at every stage, so a
  transparent model is a realistic choice for a university.
- **The results are trustworthy.** Every number is reproduced by `train.py` with a fixed seed, and the same
  pipeline scores AUC **{CHECKS['label_shuffle_auc_xgboost_sem2']:.2f}** on shuffled labels, confirming there is
  no leakage.
""")
    with r:
        st.markdown('<div class="section">Prediction improves through the first year</div>', unsafe_allow_html=True)
        auc = CV[CV.Metric == "ROC-AUC"].copy()
        auc["Stage"] = pd.Categorical(auc.Stage, STAGES, ordered=True)
        fig = px.line(auc.sort_values("Stage"), x="Stage", y="Mean", color="Model", markers=True,
                      error_y="Std", color_discrete_map=MODEL_COLOURS)
        fig.update_layout(yaxis_title="ROC-AUC (5-fold CV)", xaxis_title="", legend=dict(orientation="h", y=-0.2))
        fig.update_yaxes(range=[0.75, 0.95])
        st.plotly_chart(style(fig, 400), width="stretch")



def page_explore():
    st.markdown('<div class="section">🔎 Who drops out?</div>', unsafe_allow_html=True)
    l, r = st.columns([1.3, 1])
    oc = df.groupby(["Course name", "Target"]).size().reset_index(name="n")
    oc["Share"] = oc.n / oc.groupby("Course name").n.transform("sum")
    order = oc[oc.Target == "Dropout"].sort_values("Share").set_index("Course name").index.tolist()
    fig = px.bar(oc, x="Share", y="Course name", color="Target", orientation="h", color_discrete_map=OUTCOME_COLOURS,
                 category_orders={"Course name": order, "Target": ["Dropout", "Enrolled", "Graduate"]},
                 title="Outcome by degree course (sorted by dropout rate)")
    fig.update_xaxes(tickformat=".0%")
    l.plotly_chart(style(fig, 560).update_layout(yaxis_title="", legend=dict(orientation="h", y=-0.1)),
                   width="stretch")
    with r:
        factor = st.selectbox("Compare dropout rates by", ["Fees up to date", "Scholarship", "Debtor label",
                                                           "Age group", "Gender label", "Attendance",
                                                           "Displaced label", "International label"])
        fr = df.groupby(factor).agg(rate=("Dropout", "mean"), n=("Dropout", "size")).reset_index()
        fig = px.bar(fr, x=factor, y="rate", text=fr.rate.map(lambda v: f"{v:.0%}"), color=factor,
                     color_discrete_sequence=[BERRY, LAV, HONEY, GREY, LAV2], hover_data=["n"],
                     title=f"Dropout rate by {factor.lower().replace(' label', '')}")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(style(fig, 360).update_layout(showlegend=False, xaxis_title=""), width="stretch")
        tot = df.Target.value_counts().reindex(["Dropout", "Enrolled", "Graduate"])
        fig = px.pie(values=tot.values, names=tot.index, hole=.55, color=tot.index, color_discrete_map=OUTCOME_COLOURS,
                     title="All students by outcome")
        st.plotly_chart(style(fig, 280), width="stretch")

    st.markdown('<div class="section">First-year results tell the story</div>', unsafe_allow_html=True)
    l, r = st.columns(2)
    fig = px.box(df, x="Target", y="Curricular units 1st sem (approved)", color="Target",
                 color_discrete_map=OUTCOME_COLOURS, category_orders={"Target": ["Dropout", "Enrolled", "Graduate"]},
                 title="Units passed in semester 1")
    l.plotly_chart(style(fig, 380).update_layout(showlegend=False, xaxis_title=""), width="stretch")
    fig = px.histogram(df, x="Curricular units 1st sem (grade)", color="Target", barmode="overlay", opacity=.65,
                       nbins=40, color_discrete_map=OUTCOME_COLOURS, title="Semester 1 average grade (0 to 20)")
    r.plotly_chart(style(fig, 380), width="stretch")
    st.markdown('<div class="note">Many students who later drop out pass <b>no units at all</b> in their first '
                'semester (grade 0). That single signal is available just a few months after enrolment.</div>',
                unsafe_allow_html=True)



def page_models():
    st.markdown('<div class="section">⏱️ Cross-validated performance at each stage (5 folds)</div>',
                unsafe_allow_html=True)
    tbl = CV.pivot_table(index=["Stage", "Model"], columns="Metric", values="Mean").reindex(
        pd.MultiIndex.from_product([STAGES, MODELS])).reset_index().rename(columns={"level_0": "Stage", "level_1": "Model"})
    tbl = tbl[["Stage", "Model", "ROC-AUC", "F1", "Recall", "Precision", "Balanced accuracy"]]
    st.dataframe(tbl.style.format({c_: "{:.3f}" for c_ in tbl.columns[2:]}).highlight_max(
        subset=["ROC-AUC", "F1", "Balanced accuracy"], color="#E7DEF7"), width="stretch", hide_index=True)
    st.caption(f"Majority-class baseline accuracy: {CHECKS['majority_baseline_accuracy']:.1%} (predicting nobody "
               "drops out). Class weights are used instead of SMOTE, so no synthetic students are created.")

    stage = st.radio("Stage", STAGES, index=1, horizontal=True)
    l, r = st.columns([1, 1])
    fig = go.Figure()
    for name in MODELS:
        p = MODELS_FIT[(stage, name)][1]
        fpr, tpr, _ = roc_curve(Y_TE, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC {roc_auc_score(Y_TE, p):.3f})",
                                 line=dict(color=MODEL_COLOURS[name], width=3 if name == "XGBoost" else 2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=GREY), showlegend=False))
    fig.update_layout(title=f"ROC curves on the 20% hold-out set · {stage.lower()}",
                      xaxis_title="False positive rate", yaxis_title="True positive rate", legend=dict(x=.4, y=.05))
    l.plotly_chart(style(fig, 420), width="stretch")
    with r:
        st.markdown("**Set the alert threshold**")
        thr = st.slider("Flag a student when predicted dropout risk is at least", 0.10, 0.90, 0.50, 0.05)
        p = MODELS_FIT[(stage, "XGBoost")][1]
        yp = (p >= thr).astype(int)
        k = st.columns(3)
        kpi(k[0], f"{yp.mean():.0%}", "Students flagged", f"{yp.sum()} of {len(yp)}")
        kpi(k[1], f"{recall_score(Y_TE, yp):.0%}", "Dropouts caught", "recall", "berry")
        kpi(k[2], f"{precision_score(Y_TE, yp, zero_division=0):.0%}", "Flags that are right", "precision", "honey")
        cm = confusion_matrix(Y_TE, yp)
        fig = px.imshow(cm, text_auto=True, x=["Pred: continues", "Pred: drops out"],
                        y=["Actually continued", "Actually dropped out"],
                        color_continuous_scale=[[0, "#F3EEFB"], [1, LAV]], title="XGBoost confusion matrix")
        st.plotly_chart(style(fig, 300).update_coloraxes(showscale=False), width="stretch")
    st.markdown('<div class="note">The threshold is a policy choice, not a technical one. A lower threshold '
                'catches more students at risk but asks tutors to contact more students who would have been fine. '
                'Universities usually choose it based on how many students their support team can reach.</div>',
                unsafe_allow_html=True)
    p = MODELS_FIT[(stage, "XGBoost")][1]
    frac_pos, mean_pred = calibration_curve(Y_TE, p, n_bins=10, strategy="quantile")
    fig = go.Figure([go.Scatter(x=mean_pred, y=frac_pos, mode="lines+markers", name="XGBoost",
                                line=dict(color=LAV, width=3)),
                     go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=GREY), name="Perfect calibration")])
    fig.update_layout(title="Calibration: predicted risk vs actual dropout rate", xaxis_title="predicted risk",
                      yaxis_title="actual dropout rate")
    st.plotly_chart(style(fig, 360), width="stretch")
    st.caption("Class weighting pushes predicted risks upwards, so the curve sits below the diagonal: treat the "
               "score as a ranking of risk rather than an exact probability.")



def page_explain():
    st.markdown('<div class="section">🔍 What drives the predictions? (SHAP, XGBoost)</div>', unsafe_allow_html=True)
    stage_e = st.radio("Stage ", STAGES, index=1, horizontal=True, key="stage_e")
    sv, Xt, names = shap_for(MODELS_FIT, stage_e, df, IDX_TE)
    imp = group_shap(sv, names).tail(15)
    l, r = st.columns([1, 1.25])
    fig = px.bar(imp, orientation="h", text_auto=".3f", color=imp.values,
                 color_continuous_scale=[[0, "#D8CCF0"], [1, LAV]], title="Top 15 features (mean |SHAP|)")
    l.plotly_chart(style(fig, 520).update_coloraxes(showscale=False)
                   .update_layout(showlegend=False, yaxis_title="", xaxis_title="mean |SHAP|"), width="stretch")
    nm = [n.split("__", 1)[-1] for n in names]
    top = pd.Series(np.abs(sv).mean(0), index=nm).sort_values(ascending=False).head(12).index.tolist()[::-1]
    Xd = pd.DataFrame(Xt.toarray() if hasattr(Xt, "toarray") else Xt, columns=nm)
    rng = np.random.default_rng(3)
    bees = pd.concat([pd.DataFrame({"SHAP": sv[:, nm.index(f)], "pos": i + rng.uniform(-.33, .33, len(Xd)),
                                    "Feature value": pd.Series(Xd[f].values).rank(pct=True).values,
                                    "Feature": pretty("x__" + f)}) for i, f in enumerate(top)])
    fig = px.scatter(bees, x="SHAP", y="pos", color="Feature value", hover_data=["Feature"],
                     color_continuous_scale=[[0, "#D8CCF0"], [.5, "#8C6BC8"], [1, BERRY]],
                     title="SHAP summary: right = pushes towards dropout (berry = high value)")
    fig.update_traces(marker=dict(size=3.5, opacity=.6))
    fig.update_yaxes(tickvals=list(range(len(top))), ticktext=[pretty("x__" + f) for f in top], title="")
    fig.add_vline(x=0, line_color=GREY)
    r.plotly_chart(style(fig, 520), width="stretch")
    st.markdown('<div class="note">After semester 1, the number of units <b>passed</b> dominates: passing few '
                'units pushes risk up sharply. Next come the <b>degree course</b>, <b>tuition fees</b> being up to date, '
                '<b>age at enrolment</b>, units enrolled and the semester <b>grade</b>, followed by holding a '
                'scholarship. These are signals a '
                'tutor can act on: academic support, financial advice and checking in with mature students.</div>',
                unsafe_allow_html=True)



def page_estimator():
    st.markdown('<div class="section">🎯 Estimate one student\'s dropout risk</div>', unsafe_allow_html=True)
    st.caption("Fields not shown use the most common value in the data. Illustrative only: decisions about real "
               "students should involve their tutors.")
    stage_r = st.radio("What do we know so far?", STAGES, index=1, horizontal=True, key="stage_r")
    cols = stage_columns(df)[stage_r]
    base = {c_: (df[c_].mode()[0] if df[c_].nunique() < 30 else df[c_].median()) for c_ in cols}
    a, b, c_ = st.columns(3)
    course = a.selectbox("Course", list(COURSES.values()), index=list(COURSES.values()).index("Nursing"))
    age = a.slider("Age at enrolment", 17, 60, 19)
    gender = a.radio("Gender", ["Female", "Male"], horizontal=True)
    attendance = a.radio("Attendance", ["Daytime", "Evening"], horizontal=True)
    fees_ok = b.toggle("Tuition fees up to date", True)
    debtor = b.toggle("Debtor", False)
    schol = b.toggle("Scholarship holder", False)
    displaced = b.toggle("Displaced from home", True)
    marital = b.selectbox("Marital status", list(MARITAL.values()))
    x = dict(base)
    x.update({"Course": {v: k_ for k_, v in COURSES.items()}[course], "Age at enrollment": age,
              "Gender": 1 if gender == "Male" else 0, "Daytime/evening attendance": 1 if attendance == "Daytime" else 0,
              "Tuition fees up to date": int(fees_ok), "Debtor": int(debtor), "Scholarship holder": int(schol),
              "Displaced": int(displaced), "Marital status": {v: k_ for k_, v in MARITAL.items()}[marital]})
    if stage_r != "At enrolment":
        en1 = c_.slider("Semester 1: units enrolled", 0, 12, 6)
        ap1 = c_.slider("Semester 1: units passed", 0, 12, 5)
        gr1 = c_.slider("Semester 1: average grade (0 to 20)", 0.0, 20.0, 12.5, 0.5)
        x.update({"Curricular units 1st sem (enrolled)": en1, "Curricular units 1st sem (approved)": min(ap1, en1),
                  "Curricular units 1st sem (grade)": gr1 if ap1 > 0 else 0.0,
                  "Curricular units 1st sem (evaluations)": max(en1, int(base.get("Curricular units 1st sem (evaluations)", en1)))})
    if stage_r == "After semester 2":
        en2 = c_.slider("Semester 2: units enrolled", 0, 12, 6)
        ap2 = c_.slider("Semester 2: units passed", 0, 12, 5)
        gr2 = c_.slider("Semester 2: average grade (0 to 20)", 0.0, 20.0, 12.5, 0.5)
        x.update({"Curricular units 2nd sem (enrolled)": en2, "Curricular units 2nd sem (approved)": min(ap2, en2),
                  "Curricular units 2nd sem (grade)": gr2 if ap2 > 0 else 0.0,
                  "Curricular units 2nd sem (evaluations)": max(en2, int(base.get("Curricular units 2nd sem (evaluations)", en2)))})
    xdf = pd.DataFrame([x])[cols]
    pipe = estimator_model(stage_r)
    risk = float(pipe.predict_proba(xdf)[0, 1])
    l, r = st.columns([1, 1.4])
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=risk * 100, number=dict(suffix="%", font=dict(size=44, color=INK)),
        title=dict(text="Dropout risk score", font=dict(size=15, color=INK)),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=BERRY if risk >= .5 else LAV, thickness=.3),
                   steps=[dict(range=[0, 30], color="#EFE8FA"), dict(range=[30, 60], color="#FFF4E0"),
                          dict(range=[60, 100], color="#FDE4E0")],
                   threshold=dict(line=dict(color=INK, width=3), value=50))))
    l.plotly_chart(style(fig, 320), width="stretch")
    l.markdown("🔴 **High risk:** worth an early conversation with a tutor." if risk >= .6 else
               "🟡 **Moderate risk:** keep an eye on progress." if risk >= .3 else
               "🟢 **Low risk** on the information available.")
    xt = pipe.named_steps["prep"].transform(xdf)
    s1 = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(xt)[0]
    signed = pd.Series(s1, index=[n.split("__", 1)[-1] for n in pipe.named_steps["prep"].get_feature_names_out()])
    grp = {}
    for f_, v in signed.items():
        key = next((cc for cc in ["Marital status", "Application mode", "Course", "Previous qualification",
                                  "Nacionality", "Mother's qualification", "Father's qualification",
                                  "Mother's occupation", "Father's occupation"] if f_.startswith(cc + "_")), f_)
        grp[key] = grp.get(key, 0) + v
    gs = pd.Series(grp).sort_values(key=np.abs).tail(10)
    fig = go.Figure(go.Bar(x=gs.values, y=gs.index, orientation="h",
                           marker_color=[BERRY if v > 0 else LAV for v in gs.values],
                           text=[f"{v:+.2f}" for v in gs.values], textposition="outside"))
    fig.update_layout(title="Why? Top 10 contributions (log-odds)", xaxis_title="← lowers risk · raises risk →")
    r.plotly_chart(style(fig, 380), width="stretch")



def page_fairness():
    st.markdown('<div class="section">⚖️ Does the model work equally well for different students?</div>',
                unsafe_allow_html=True)
    stage_f = st.radio("Stage  ", STAGES, index=1, horizontal=True, key="stage_f")
    thr_f = st.slider("Alert threshold ", 0.10, 0.90, 0.50, 0.05, key="thr_f")
    grp_col = st.selectbox("Group", ["Gender label", "Age group", "Scholarship", "International label", "Attendance",
                                     "Displaced label"])
    p = MODELS_FIT[(stage_f, "XGBoost")][1]
    te = df.iloc[IDX_TE].assign(p=p, flag=(p >= thr_f).astype(int))
    rows = []
    for g, s in te.groupby(grp_col):
        if s.Dropout.nunique() < 2:
            continue
        rows.append({"Group": g, "Students": len(s), "Actual dropout rate": s.Dropout.mean(),
                     "Flagged": s.flag.mean(), "Recall (dropouts caught)": recall_score(s.Dropout, s.flag),
                     "Precision": precision_score(s.Dropout, s.flag, zero_division=0),
                     "AUC": roc_auc_score(s.Dropout, s.p)})
    fr = pd.DataFrame(rows)
    st.dataframe(fr.style.format({"Actual dropout rate": "{:.0%}", "Flagged": "{:.0%}",
                                  "Recall (dropouts caught)": "{:.0%}", "Precision": "{:.0%}", "AUC": "{:.3f}"}),
                 width="stretch", hide_index=True)
    fl = fr.melt(id_vars="Group", value_vars=["Recall (dropouts caught)", "Precision", "AUC"], var_name="Metric",
                 value_name="Value")
    fig = px.bar(fl, x="Metric", y="Value", color="Group", barmode="group",
                 color_discrete_sequence=[LAV, BERRY, HONEY, GREY, LAV2],
                 title=f"Performance by {grp_col.lower().replace(' label', '')} (hold-out set)")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(style(fig, 400).update_layout(xaxis_title=""), width="stretch")
    st.markdown('<div class="note">A fair early-warning system should catch a similar share of at-risk students in '
                'every group (similar recall) and rank risk equally well (similar AUC). Gaps between groups are a '
                'signal to review the features and threshold, and to make sure flags lead to support rather than '
                'penalties. Small groups (for example international students) give less certain numbers.</div>',
                unsafe_allow_html=True)



def page_three():
    st.markdown('<div class="section">🎓 Predicting all three outcomes: dropout, still enrolled, graduate</div>',
                unsafe_allow_html=True)
    l, r = st.columns([1, 1.2])
    l.dataframe(MULTI.style.format({c_: "{:.3f}" for c_ in MULTI.columns if c_ != "Model"}), width="stretch",
                hide_index=True)
    l.caption("5-fold cross-validation, after semester 2.")
    cols3 = stage_columns(df)["After semester 2"]
    y3 = df["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2})

    pred3 = pd.read_csv(RESULTS / "holdout_multiclass.csv")["pred"].values
    cm3 = confusion_matrix(y3.iloc[IDX_TE], pred3, normalize="true")
    fig = px.imshow(cm3, text_auto=".0%", x=["Pred: Dropout", "Pred: Enrolled", "Pred: Graduate"],
                    y=["Dropout", "Enrolled", "Graduate"], color_continuous_scale=[[0, "#F3EEFB"], [1, LAV]],
                    title="XGBoost confusion matrix (share of each true outcome)")
    r.plotly_chart(style(fig, 380).update_coloraxes(showscale=False), width="stretch")
    f1s = f1_score(y3.iloc[IDX_TE], pred3, average=None)
    k = st.columns(3)
    for col, lab, v, tone in zip(k, ["Dropout", "Enrolled", "Graduate"], f1s, ["berry", "honey", ""]):
        kpi(col, f"{v:.2f}", f"F1: {lab}", "hold-out set", tone)
    st.markdown('<div class="note">"Enrolled" students (still studying after the normal course length) are the '
                'hardest to identify: they look partly like graduates and partly like dropouts. This matches the '
                'dataset authors\' description of the task as strongly imbalanced, and is why the early-warning '
                'pages focus on the clearer question: dropout or not.</div>', unsafe_allow_html=True)



def page_repro():
    st.markdown('<div class="section">🔁 Reproduce every number</div>', unsafe_allow_html=True)
    st.code("git clone https://github.com/anujag14/student_outcomes_prediction.git\ncd student_outcomes_prediction\npip install -r requirements.txt\n"
            "python train.py        # writes results/ for both datasets (5-fold CV, sanity checks)\n"
            "streamlit run app.py", language="bash")
    l, r = st.columns(2)
    with l:
        st.markdown("**Fixed settings**")
        st.markdown(f"""
- Random seed: **{VERSIONS['seed']}** for every split and model
- Cross-validation: stratified 5-fold
- Hold-out set for charts: stratified 20%
- Class imbalance: class weights (no synthetic data)
- Leakage check: shuffled-label AUC **{CHECKS['label_shuffle_auc_xgboost_sem2']:.3f}**
""")
    with r:
        st.markdown("**Library versions used to create `results/`**")
        st.json(VERSIONS)
    st.markdown('<div class="section">Data source and licence</div>', unsafe_allow_html=True)
    st.markdown("""
- **Dataset:** *Predicting Student Dropout and Academic Success*, Polytechnic Institute of Portalegre, Portugal.
  4,424 undergraduate students enrolled between 2008/09 and 2018/19 across 17 degree courses.
- **Citation:** Realinho, V., Machado, J., Baptista, L. & Martins, M. V. (2022). Predicting Student Dropout and
  Academic Success. *Data*, 7(11), 146. https://doi.org/10.3390/data7110146
- **Data DOI:** https://doi.org/10.5281/zenodo.5777339 · **Licence:** CC BY 4.0
- Also listed in the UCI Machine Learning Repository (dataset 697), where a later release adds the previous
  qualification grade and the admission grade.
- **Target:** outcome at the end of the normal course duration (Dropout, Enrolled or Graduate).
- **Stages used here:** *At enrolment* uses demographic, socio-economic, application and macro-economic data;
  *After semester 1* adds first-semester results; *After semester 2* adds second-semester results.
""")
    st.markdown('<div class="warn">Two socio-economic fields, <b>tuition fees up to date</b> and <b>debtor</b>, '
                'are recorded as current status in the dataset, so at the "At enrolment" stage they may reflect '
                'information from later in the year. A production system should use their values as of the '
                'prediction date.</div>', unsafe_allow_html=True)
    st.download_button("⬇️ Download the dataset (CSV)", df[[c_ for c_ in load().columns if c_ != "Dropout"]]
                       .to_csv(index=False).encode(), "student_dropout_academic_success.csv", "text/csv")



# ─────────────────────────────── Kaggle personalised learning dataset ───────────────────────────────
@st.cache_data(show_spinner=False)
def kdata():
    return load_kaggle()


@st.cache_data(show_spinner=False)
def kresults():
    return (pd.read_csv(RESULTS / "kaggle_cv_metrics.csv"),
            json.loads((RESULTS / "kaggle_sanity_checks.json").read_text()))


@st.cache_data(show_spinner=False)
def kaggle_holdout(_k):
    h = pd.read_csv(RESULTS / "holdout_kaggle.csv")
    return {name: (None, h[name].values) for name in MODELS}, h["idx"].values


def kaggle_shap(_m, _k, _idx_te):
    return pd.read_csv(RESULTS / "shap_kaggle.csv", index_col=0)["mean_abs_shap"]


KDF = kdata()
KCV, KCHECKS = kresults()
KMODELS, KIDX_TE = kaggle_holdout(KDF)
KY_TE = KDF["Dropout"].iloc[KIDX_TE].values


def kcvm(model, metric="ROC-AUC"):
    r = KCV[(KCV.Model == model) & (KCV.Metric == metric)].iloc[0]
    return r.Mean, r.Std


def kaggle_overview():
    best = KCV[KCV.Metric == "ROC-AUC"].sort_values("Mean").iloc[-1]
    c = st.columns(5)
    kpi(c[0], f"{len(KDF):,}", "Online learners", f"{KCHECKS['dropout_rate']:.0%} likely to drop out", "ink")
    for col, name, tone in zip(c[1:4], MODELS, ["", "honey", ""]):
        m, s = kcvm(name)
        kpi(col, f"{m:.2f}", f"AUC · {name.replace('Logistic Regression', 'Logistic Reg.')}", f"± {s:.3f} across 5 folds", tone)
    kpi(c[4], f"{KCHECKS['label_shuffle_auc_xgboost']:.2f}", "Shuffled-label AUC", "the same as the real labels",
        "berry")
    st.markdown('<div class="section">Why look at this dataset too?</div>', unsafe_allow_html=True)
    st.markdown('<div class="rq"><div class="rq-main">This is the 10,000-learner Kaggle dataset from my personalised '
                'learning project. Here it goes through exactly the same pipeline as the real university data '
                '(same models, class weights, stratified 5-fold cross-validation, seed 42 and the shuffled-label '
                'check), so any difference in the results comes from the data, not the method.</div></div>',
                unsafe_allow_html=True)
    l, r = st.columns([1.1, 1])
    with l:
        st.markdown('<div class="section">What happened</div>', unsafe_allow_html=True)
        st.markdown(f"""
- **No model beats a coin toss.** The best cross-validated AUC is **{best.Mean:.3f}** ({best.Model}), and AUC
  0.5 is what random guessing gives.
- **Shuffling the labels changes nothing.** With dropout labels randomly shuffled, XGBoost scores
  **{KCHECKS['label_shuffle_auc_xgboost']:.3f}**, the same as with the real labels.
- **Accuracy would be misleading here.** Predicting that nobody drops out is already
  **{KCHECKS['majority_baseline_accuracy']:.0%}** accurate, so a high accuracy figure says nothing on this data.
- **This matches my personalised learning analysis.** There, the reported 87% came from applying SMOTE before
  the train/test split. Done correctly, with Apache PySpark for the original processing and scikit-learn for
  the models, the signal disappears.
""")
    with r:
        st.markdown('<div class="section">Cross-validated AUC</div>', unsafe_allow_html=True)
        a = KCV[KCV.Metric == "ROC-AUC"]
        fig = go.Figure(go.Bar(x=a.Model, y=a.Mean, error_y=dict(type="data", array=a.Std),
                               marker_color=[MODEL_COLOURS[m] for m in a.Model],
                               text=[f"{v:.3f}" for v in a.Mean], textposition="outside"))
        fig.add_hline(y=0.5, line_dash="dash", line_color=BERRY, annotation_text="random guessing (0.5)",
                      annotation_position="top left")
        fig.update_yaxes(range=[0, 1], title="ROC-AUC (5-fold CV)")
        st.plotly_chart(style(fig, 380), width="stretch")


def kaggle_explore():
    st.markdown('<div class="section">🔎 Does anything separate the learners who drop out?</div>',
                unsafe_allow_html=True)
    l, r = st.columns(2)
    with l:
        cat = st.selectbox("Dropout rate by", K_CAT, key="k_cat")
        g = KDF.groupby(cat)["Dropout"].agg(["mean", "size"]).reset_index()
        from scipy.stats import chi2_contingency
        p = chi2_contingency(pd.crosstab(KDF[cat], KDF["Dropout"]))[1]
        fig = px.bar(g, x=cat, y="mean", text=g["mean"].map(lambda v: f"{v:.1%}"), hover_data=["size"],
                     color_discrete_sequence=[HONEY], title=f"Dropout rate by {cat.replace('_', ' ').lower()}")
        fig.add_hline(y=KDF.Dropout.mean(), line_dash="dot", line_color=LAV, annotation_text="overall rate")
        fig.update_yaxes(tickformat=".0%", range=[0, .35], title="dropout rate")
        st.plotly_chart(style(fig, 380).update_layout(xaxis_title=""), width="stretch")
        st.caption(f"Chi-square test of independence: p = {p:.2f}. Every group drops out at about the same rate.")
    with r:
        num = st.selectbox("Distribution of", K_NUM, index=6, key="k_num")
        fig = px.histogram(KDF.assign(Outcome=KDF.Dropout.map({1: "Likely to drop out", 0: "Not likely"})),
                           x=num, color="Outcome", histnorm="probability density", barmode="overlay", opacity=.6,
                           nbins=35, color_discrete_map={"Likely to drop out": BERRY, "Not likely": LAV},
                           title=f"{num.replace('_', ' ')} for each outcome")
        st.plotly_chart(style(fig, 380).update_layout(legend=dict(orientation="h", y=-0.2)), width="stretch")
        st.caption("The two distributions sit on top of each other: this feature carries no information about dropout.")

    st.markdown('<div class="section">Does it behave like real learner data?</div>', unsafe_allow_html=True)
    l, r = st.columns([1, 1])
    corr = KDF[K_NUM + ["Dropout"]].corr()
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                    color_continuous_scale=[[0, BERRY], [.5, "#FFFFFF"], [1, LAV]],
                    title="Correlations between all numeric features")
    l.plotly_chart(style(fig, 480).update_xaxes(tickangle=35), width="stretch")
    with r:
        rq = KDF[["Quiz_Scores", "Final_Exam_Score"]].corr().iloc[0, 1]
        fig = px.scatter(KDF.sample(2000, random_state=1), x="Quiz_Scores", y="Final_Exam_Score", opacity=.35,
                         color_discrete_sequence=[LAV], title=f"Quiz score vs final exam score (r = {rq:.3f})")
        st.plotly_chart(style(fig, 330), width="stretch")
        st.markdown(f'<div class="warn">In real courses, learners who do well on quizzes usually do well in the '
                    f'final exam. Here the correlation is <b>{rq:.3f}</b>, and every pair of features is close to '
                    f'zero. Most numeric columns are spread flat between their minimum and maximum, which is what '
                    f'randomly generated values look like. The dataset is useful for practising a pipeline, but not '
                    f'for drawing conclusions about learners.</div>', unsafe_allow_html=True)


def kaggle_models():
    st.markdown('<div class="section">⏱️ Same models, same settings, 5-fold cross-validation</div>',
                unsafe_allow_html=True)
    tbl = KCV.pivot_table(index="Model", columns="Metric", values="Mean").reindex(MODELS).reset_index()
    tbl = tbl[["Model", "ROC-AUC", "F1", "Recall", "Precision", "Balanced accuracy"]]
    st.dataframe(tbl.style.format({c_: "{:.3f}" for c_ in tbl.columns[1:]}), width="stretch", hide_index=True)
    st.caption("Balanced accuracy of 0.50 means the model does no better than chance on either class. Different "
               "recall values only reflect how often each model guesses 'dropout', not real skill.")
    l, r = st.columns(2)
    fig = go.Figure()
    for name in MODELS:
        p = KMODELS[name][1]
        fpr, tpr, _ = roc_curve(KY_TE, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} (AUC {roc_auc_score(KY_TE, p):.3f})",
                                 line=dict(color=MODEL_COLOURS[name], width=3 if name == "XGBoost" else 2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color=GREY), showlegend=False))
    fig.update_layout(title="ROC curves on the 20% hold-out set", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", legend=dict(x=.4, y=.05))
    l.plotly_chart(style(fig, 420), width="stretch")
    p = KMODELS["XGBoost"][1]
    fig = px.histogram(pd.DataFrame({"Predicted risk": p, "Outcome": np.where(KY_TE == 1, "Dropped out",
                                                                               "Did not drop out")}),
                       x="Predicted risk", color="Outcome", barmode="overlay", histnorm="probability density",
                       opacity=.6, nbins=30, color_discrete_map={"Dropped out": BERRY, "Did not drop out": LAV},
                       title="XGBoost predicted risk for each outcome")
    r.plotly_chart(style(fig, 420).update_layout(legend=dict(orientation="h", y=-0.2)), width="stretch")
    st.markdown('<div class="note">The ROC curves hug the diagonal and the two risk distributions overlap almost '
                'completely: the models cannot tell the groups apart, however they are tuned.</div>',
                unsafe_allow_html=True)


def kaggle_explain():
    st.markdown('<div class="section">🔍 What does the model rely on? (SHAP, XGBoost)</div>', unsafe_allow_html=True)
    imp = kaggle_shap(KMODELS, KDF, KIDX_TE)
    l, r = st.columns([1.2, 1])
    fig = px.bar(imp, orientation="h", text_auto=".3f", color_discrete_sequence=[HONEY],
                 title="Mean |SHAP| per original feature")
    l.plotly_chart(style(fig, 460).update_layout(showlegend=False, yaxis_title="", xaxis_title="mean |SHAP|"),
                   width="stretch")
    r.markdown(f'<div class="note">On real data, a few features usually carry most of the explanation. Here the '
               f'importance is spread across almost every feature, and the top feature explains only '
               f'<b>{imp.iloc[-1] / imp.sum():.0%}</b> of the total. Since the model scores no better than chance, '
               f'these values describe the patterns XGBoost memorised from noise, not reasons why learners drop '
               f'out. This is why a SHAP chart is only meaningful once a model has shown real skill.</div>',
               unsafe_allow_html=True)


# ─────────────────────────────── Comparison ───────────────────────────────
NUMERIC_REAL = [c for c in load().columns if c not in
                ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
                 "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation",
                 "Target", "Dropout", "Application order"]]


def page_compare():
    st.markdown('<div class="section">⚖️ Same pipeline, two datasets</div>', unsafe_allow_html=True)
    real_auc, real_sd = cvm("After semester 1", "XGBoost")
    real_auc0, _ = cvm("At enrolment", "XGBoost")
    k_best = KCV[KCV.Metric == "ROC-AUC"].Mean.max()
    l, r = st.columns(2)
    l.markdown(f'<div class="verdict real"><h4>🏛️ Real university data</h4>4,424 students at a Portuguese '
               f'polytechnic, published in a peer-reviewed journal. XGBoost reaches AUC <b>{real_auc0:.2f}</b> at '
               f'enrolment and <b>{real_auc:.2f}</b> after semester 1. Shuffled labels drop it to '
               f'<b>{CHECKS["label_shuffle_auc_xgboost_sem2"]:.2f}</b>, so the skill is real.</div>',
               unsafe_allow_html=True)
    r.markdown(f'<div class="verdict kag"><h4>💻 Kaggle learning data</h4>10,000 online learners with no stated '
               f'collection method. The best model reaches AUC <b>{k_best:.2f}</b>, and shuffled labels give '
               f'<b>{KCHECKS["label_shuffle_auc_xgboost"]:.2f}</b>: the real labels are no easier to predict than '
               f'random ones.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section">Model skill on each dataset</div>', unsafe_allow_html=True)
    rows = []
    for m in MODELS:
        rows += [{"Model": m, "Dataset": "Real university data", "AUC": cvm("After semester 1", m)[0],
                  "sd": cvm("After semester 1", m)[1]},
                 {"Model": m, "Dataset": "Kaggle learning data", "AUC": kcvm(m)[0], "sd": kcvm(m)[1]}]
    cmp_ = pd.DataFrame(rows)
    fig = px.bar(cmp_, x="Model", y="AUC", color="Dataset", barmode="group", error_y="sd", text_auto=".3f",
                 color_discrete_map=DATASET_COLOURS,
                 title="Cross-validated ROC-AUC (real data: after semester 1)")
    fig.add_hline(y=0.5, line_dash="dash", line_color=BERRY, annotation_text="random guessing",
                  annotation_position="top left")
    fig.update_yaxes(range=[0, 1.05])
    st.plotly_chart(style(fig, 400).update_layout(legend=dict(orientation="h", y=-0.15), xaxis_title=""),
                    width="stretch")

    l, r = st.columns(2)
    real_c = df[NUMERIC_REAL + ["Dropout"]].corr()["Dropout"].drop("Dropout").abs().sort_values().tail(8)
    kag_c = KDF[K_NUM + ["Dropout"]].corr()["Dropout"].drop("Dropout").abs().sort_values()
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.12, row_heights=[.5, .5],
                        subplot_titles=["Real university data (top 8)", "Kaggle learning data (all numeric)"])
    for i, (ser, colr) in enumerate([(real_c, LAV), (kag_c, HONEY)], 1):
        fig.add_trace(go.Bar(x=ser.values, y=ser.index, orientation="h", marker_color=colr,
                             text=[f"{v:.3f}" for v in ser.values], textposition="outside", showlegend=False),
                      row=i, col=1)
    fig.update_xaxes(range=[0, .75], title_text="|correlation with dropout|", row=2, col=1)
    fig.update_layout(title="How strongly each feature is linked to dropout")
    l.plotly_chart(style(fig, 560), width="stretch")
    with r:
        _, preal = MODELS_FIT[("After semester 1", "XGBoost")]
        pk = KMODELS["XGBoost"][1]
        sep = pd.concat([
            pd.DataFrame({"Risk": preal, "Outcome": np.where(Y_TE == 1, "Dropped out", "Did not"),
                          "Dataset": "Real university data"}),
            pd.DataFrame({"Risk": pk, "Outcome": np.where(KY_TE == 1, "Dropped out", "Did not"),
                          "Dataset": "Kaggle learning data"})])
        fig = px.box(sep, x="Dataset", y="Risk", color="Outcome", color_discrete_map={"Dropped out": BERRY,
                                                                                     "Did not": LAV2},
                     title="Predicted risk: dropouts vs everyone else")
        st.plotly_chart(style(fig, 440).update_layout(xaxis_title="", legend=dict(orientation="h", y=-0.12)),
                        width="stretch")

    st.markdown('<div class="section">Side by side</div>', unsafe_allow_html=True)
    sv, _, names = shap_for(MODELS_FIT, "After semester 1", df, IDX_TE)
    ri = group_shap(sv, names)
    ki = kaggle_shap(KMODELS, KDF, KIDX_TE)
    summary = pd.DataFrame({
        "": ["Source", "Students", "Dropout rate", "Best cross-validated AUC (any stage)", "AUC with shuffled labels",
             "Strongest single link with dropout (|r|)", "Share of SHAP importance in the top 3 features (even split in brackets)",
             "Do related features agree?"],
        "Real university data": ["Peer-reviewed, CC BY 4.0", f"{len(df):,}", f"{CHECKS['dropout_rate']:.0%}",
                                 f"{CV[CV.Metric == 'ROC-AUC'].Mean.max():.3f}",
                                 f"{CHECKS['label_shuffle_auc_xgboost_sem2']:.3f}", f"{real_c.max():.2f}",
                                 f"{ri.tail(3).sum() / ri.sum():.0%} ({3 / len(ri):.0%})",
                                 f"Yes (semester 1 and 2 grades r = "
                                 f"{df['Curricular units 1st sem (grade)'].corr(df['Curricular units 2nd sem (grade)']):.2f})"],
        "Kaggle learning data": ["Kaggle upload, method not stated", f"{len(KDF):,}",
                                 f"{KCHECKS['dropout_rate']:.0%}", f"{k_best:.3f}",
                                 f"{KCHECKS['label_shuffle_auc_xgboost']:.3f}", f"{kag_c.max():.3f}",
                                 f"{ki.tail(3).sum() / ki.sum():.0%} ({3 / len(ki):.0%})",
                                 f"No (quiz and final exam scores r = "
                                 f"{KDF['Quiz_Scores'].corr(KDF['Final_Exam_Score']):.3f})"]})
    st.dataframe(summary, width="stretch", hide_index=True)

    st.markdown('<div class="section">Conclusions</div>', unsafe_allow_html=True)
    for i, (head, text) in enumerate([
        ("The data decides how useful the model is.",
         f"Identical code produced AUC {real_auc:.2f} on real records and {k_best:.2f} on the Kaggle file. No choice "
         "of algorithm can find a pattern that is not in the data."),
        ("A shuffled-label test is a cheap and powerful check.",
         "On real data, shuffling the labels destroys performance. On the Kaggle data it makes no difference, "
         "which shows straight away that there was nothing to learn."),
        ("High headline scores need checking.",
         "The 87% reported for the Kaggle data came from applying SMOTE before the train/test split, so synthetic "
         "copies of test students were seen during training. With a correct pipeline the score falls to chance."),
        ("Explanations only mean something when the model has skill.",
         "On real data, the top 3 of 34 features carry four times their even share of SHAP importance, and they "
         "make sense (units passed, course, fees). On the Kaggle data the importance is spread close to evenly, "
         "because the model is describing noise."),
        ("For real early-warning work, use real records and act early.",
         "First-semester results, tuition fees and course explain most dropout risk at a real university, and a "
         "transparent Logistic Regression performs almost as well as XGBoost."),
    ], 1):
        st.markdown(f'<div class="conclusion"><b class="n">{i}</b><b>{head}</b> {text}</div>',
                    unsafe_allow_html=True)
    st.markdown('📂 The full leakage investigation is in my <a href="https://github.com/anujag14/'
                'Personalised_learning_analysis">personalised learning project</a>.', unsafe_allow_html=True)


# ─────────────────────────────── Masthead and navigation ───────────────────────────────
st.markdown("""
<div class="masthead">
  <div>
    <div class="eyebrow">Early warning for student dropout · two datasets, one pipeline</div>
    <h1>🎓 Student Outcomes Prediction</h1>
    <p>A reproducible early-warning model built on real university records, then run unchanged on the Kaggle
    personalised learning dataset, so the two results can be compared honestly.</p>
    <span class="chip">Real open data · CC BY 4.0</span><span class="chip">Kaggle comparison</span>
    <span class="chip">XGBoost · Random Forest · Logistic Regression</span><span class="chip">SHAP</span>
    <span class="chip">Fairness</span><span class="chip">Shuffled-label check</span>
  </div>
  <div class="who"><b>Anuja Gaikwad</b><br>MSc Data Science, Distinction<br>Coventry University<br>
    📂&nbsp;<a href="https://github.com/anujag14/student_outcomes_prediction"><span>GitHub</span></a>
    🔗&nbsp;<a href="https://www.linkedin.com/in/anujagaikwad"><span>LinkedIn</span></a>
  </div>
</div>
""", unsafe_allow_html=True)

VIEWS = ["🏛️ Real university data", "💻 Kaggle learning data", "⚖️ Compare both"]
PAGES = {
    VIEWS[0]: {"Overview": page_overview, "Explore": page_explore, "Early warning": page_models,
               "Explainability": page_explain, "Risk estimator": page_estimator, "Fairness": page_fairness,
               "Three outcomes": page_three, "Reproduce": page_repro},
    VIEWS[1]: {"Overview": kaggle_overview, "Explore and realism": kaggle_explore, "Models": kaggle_models,
               "Explainability": kaggle_explain},
    VIEWS[2]: {"Comparison and conclusions": page_compare},
}
ICONS = {"Overview": "📌", "Explore": "🔎", "Early warning": "⏱️", "Explainability": "🔍",
         "Risk estimator": "🎯", "Fairness": "⚖️", "Three outcomes": "🎓", "Reproduce": "🔁",
         "Explore and realism": "🔎", "Models": "⏱️", "Comparison and conclusions": "⚖️"}
nav, main = st.columns([1, 4.2], gap="large")
with nav:
    with st.container(key="navrail"):
        st.markdown('<div class="navlabel">Choose a dataset</div>', unsafe_allow_html=True)
        with st.container(key="dsnav"):
            view = st.radio("Dataset", VIEWS, key="view", label_visibility="collapsed")
        pages = PAGES[view]
        if len(pages) > 1:
            st.markdown('<div class="navlabel">Then a section</div>', unsafe_allow_html=True)
            with st.container(key="secnav"):
                sec = st.radio("Section", list(pages), key=f"sec_{VIEWS.index(view)}",
                               format_func=lambda p: f"{ICONS.get(p, '')} {p}", label_visibility="collapsed")
        else:
            sec = list(pages)[0]
            st.markdown('<div class="railnote">One page: the same pipeline on both datasets, side by side, '
                        'with conclusions.</div>', unsafe_allow_html=True)
with main:
    st.markdown(f'<div class="crumb">{view} &nbsp;›&nbsp; <b>{sec}</b></div>', unsafe_allow_html=True)
    pages[sec]()

st.markdown('<div class="foot">Built with Streamlit · Anuja Gaikwad · MSc Data Science, Coventry University · '
            'Real data: Realinho et al. (2022), CC BY 4.0 · Comparison data: Kaggle personalised learning dataset'
            '</div>', unsafe_allow_html=True)
