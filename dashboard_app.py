"""Dashboard: Explainable & Fair Student Dropout Prediction (EdNet KT2).
Launched by the last cell of EdNet_Dropout_Full_Project.ipynb (streamlit run dashboard_app.py).
Reads the result files that the notebook copies into dashboard_results  (or set EDNET_RESULTS to another folder)."""
import os
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from sklearn.metrics import roc_curve, roc_auc_score

RES = os.environ.get("EDNET_RESULTS", os.path.join(os.path.dirname(__file__), "..", "results"))
P = lambda f: os.path.join(RES, f)
st.set_page_config(page_title="EdNet dropout: explainable and fair", layout="wide")

@st.cache_data
def csv(name): return pd.read_csv(P(name)) if os.path.exists(P(name)) else None
@st.cache_data
def pq(name): return pd.read_parquet(P(name)) if os.path.exists(P(name)) else None
def need(x, name):
    if x is None: st.warning(f"`{name}` not found in `{os.path.abspath(RES)}`. Run the model and explainability cells of the notebook first.")
    return x is not None
def img(name, **kw):
    if os.path.exists(P(name)): st.image(P(name), **kw)
    else: st.warning(f"`{name}` not found.")

st.title("Explainable & Fair Student Dropout Prediction")
st.caption("EdNet KT2: 56.4M interactions, 297,444 students. A student 'drops out' if they have no activity in days 7-36 after their first action, "
           "predicted from the first 7 days only.")
page = st.sidebar.radio("Page", ["Overview", "Model performance", "Explainability (SHAP)", "Fairness audit",
                                 "Scalability", "Student risk explorer"])

if page == "Overview":
    df = pq("ednet_features.parquet")
    if need(df, "ednet_features.parquet"):
        c = st.columns(3)
        c[0].metric("Students in modelling cohort", f"{len(df):,}")
        c[1].metric("Dropout rate", f"{df.dropout.mean():.1%}")
        c[2].metric("Features", df.shape[1] - 3)
        g = df.groupby("platform_group").dropout.agg(students="size", dropout_rate="mean").reset_index()
        l, r = st.columns(2)
        fig = px.bar(g, x="platform_group", y="dropout_rate", text=g.dropout_rate.map("{:.1%}".format),
                     labels={"platform_group": "Platform group", "dropout_rate": "Dropout rate"}, title="Dropout rate by platform group")
        fig.update_yaxes(tickformat=".0%"); l.plotly_chart(fig, width="stretch")
        fig = px.histogram(df, x="active_days", color=df.dropout.map({0: "stays", 1: "drops out"}), barmode="group",
                           labels={"active_days": "Active days in first week", "color": ""}, title="Active days in week 1")
        r.plotly_chart(fig, width="stretch")
        st.dataframe(g.round(3), hide_index=True)

elif page == "Model performance":
    t3, tp = csv("table3_results.csv"), pq("test_predictions.parquet")
    if need(t3, "table3_results.csv"): st.subheader("Baseline vs proposed (test set)"); st.dataframe(t3, hide_index=True)
    if need(tp, "test_predictions.parquet"):
        fig = go.Figure()
        for col, nm in (("p_lr", "Logistic regression"), ("p_gb", "Gradient boosting")):
            f, t, _ = roc_curve(tp.dropout, tp[col]); fig.add_scatter(x=f, y=t, name=f"{nm} (AUC {roc_auc_score(tp.dropout, tp[col]):.3f})")
        fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), showlegend=False)
        fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
        l, r = st.columns(2); l.plotly_chart(fig, width="stretch")
        th = r.slider("Decision threshold (gradient boosting)", 0.05, 0.95, 0.5, 0.05)
        pred = (tp.p_gb >= th).astype(int); y = tp.dropout
        tp_, fp_, fn_, tn_ = ((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum(), ((pred == 0) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
        r.metric("Recall (dropouts caught)", f"{tp_ / max(tp_ + fn_, 1):.3f}")
        r.metric("Precision", f"{tp_ / max(tp_ + fp_, 1):.3f}"); r.metric("Accuracy", f"{(tp_ + tn_) / len(y):.3f}")
        r.dataframe(pd.DataFrame([[tn_, fp_], [fn_, tp_]], index=["actually stays", "actually drops out"], columns=["predicted stays", "predicted drops out"]))

elif page == "Explainability (SHAP)":
    imp = csv("shap_importance.csv")
    if need(imp, "shap_importance.csv"):
        imp = imp.rename(columns={imp.columns[0]: "feature"}).head(15).iloc[::-1]
        st.plotly_chart(px.bar(imp, x="mean_abs_shap", y="feature", orientation="h", title="Mean |SHAP value| (gradient boosting)"), width="stretch")
    l, r = st.columns(2)
    with l: st.caption("Each dot is a student; right = pushes towards dropout."); img("shap_beeswarm.png")
    with r: st.caption("One high-risk student explained."); img("shap_waterfall_example.png")

elif page == "Fairness audit":
    st.write("Sensitive attribute: **platform group** (mobile only / web only / both). EdNet has no demographic data.")
    s = csv("fairness_summary.csv")
    if need(s, "fairness_summary.csv"): st.subheader("Before vs after mitigation (equalized odds)"); st.dataframe(s, hide_index=True)
    b, a = csv("fairness_by_group_before.csv"), csv("fairness_by_group_after.csv")
    if b is not None and a is not None:
        d = pd.concat([b.assign(stage="before"), a.assign(stage="after")])
        m = st.selectbox("Metric", ["TPR", "FPR", "selection_rate", "accuracy"])
        st.plotly_chart(px.bar(d, x="platform_group", y=m, color="stage", barmode="group", title=f"{m} by platform group"), width="stretch")
        l, r = st.columns(2); l.caption("Before"); l.dataframe(b, hide_index=True); r.caption("After"); r.dataframe(a, hide_index=True)
    else: need(None, "fairness_by_group_*.csv")
    tp = pq("test_predictions.parquet")
    if tp is not None:
        th = st.slider("Explore: single threshold for everyone (before mitigation)", 0.1, 0.9, 0.5, 0.05)
        tp = tp.assign(pred=(tp.p_gb >= th).astype(int))
        e = tp.groupby("platform_group").apply(lambda g: pd.Series({"n": len(g), "selection_rate": g.pred.mean(),
              "TPR": g.pred[g.dropout == 1].mean(), "FPR": g.pred[g.dropout == 0].mean()}), include_groups=False).round(3)
        st.dataframe(e)

elif page == "Scalability":
    r = csv("scalability_results.csv")
    if need(r, "scalability_results.csv"):
        sp = r[(r.engine == "spark") & (r.data_pct == 100)].sort_values("cores")
        sp = sp.assign(speedup=(sp.seconds.iloc[0] / sp.seconds).round(2))
        l, c = st.columns(2)
        l.plotly_chart(px.line(sp, x="cores", y="speedup", markers=True, title="Spark speedup vs 1 core (100% of data)"), width="stretch")
        d = r[((r.engine == "spark") & (r.cores == 8)) | (r.engine == "pandas")]
        c.plotly_chart(px.line(d, x="rows", y="seconds", color="engine", markers=True, title="Time vs data size"), width="stretch")
        st.dataframe(r, hide_index=True)
        st.caption("Measured on one laptop (Spark local mode). Extra cores gave no useful speedup; pandas was faster on smaller portions of the data and about level with Spark on all of it. Spark's advantage on data larger than memory was not tested.")

else:
    tp, xt = pq("test_predictions.parquet"), pq("X_test.parquet")
    if need(tp, "test_predictions.parquet") and need(xt, "X_test.parquet"):
        grp = st.selectbox("Platform group", ["all"] + sorted(tp.platform_group.unique()))
        idx = tp.index if grp == "all" else tp.index[tp.platform_group == grp]
        top = tp.loc[idx].sort_values("p_gb", ascending=False)
        st.subheader("Highest-risk students (top 50)")
        st.dataframe(top[["user_id", "platform_group", "p_gb"]].rename(columns={"p_gb": "predicted_risk"}).head(50), hide_index=True)
        pick = st.selectbox("Student (highest risk first)", top.user_id.tolist()[:500])
        i = int(np.where(tp.user_id.values == pick)[0][0]); row = tp.iloc[i]
        c = st.columns(3); c[0].metric("Predicted dropout risk", f"{row.p_gb:.0%}"); c[1].metric("Platform group", row.platform_group)
        c[2].metric("What actually happened", "dropped out" if row.dropout == 1 else "stayed")
        try:
            import shap, joblib
            @st.cache_resource
            def expl(): return shap.TreeExplainer(joblib.load(P("model_gb.joblib")))
            sv = expl()(xt.iloc[[i]]); v = sv.values[0]; v = v[:, 1] if v.ndim == 2 else v
            d = pd.DataFrame({"feature": xt.columns, "contribution": v, "value": xt.iloc[i].values})
            d = d.reindex(d.contribution.abs().sort_values(ascending=False).index).head(10).iloc[::-1]
            st.plotly_chart(px.bar(d, x="contribution", y="feature", orientation="h", hover_data=["value"],
                  title="Why: top feature contributions (log-odds; right = towards dropout)"), width="stretch")
        except Exception as e:
            st.info(f"Per-student explanation unavailable here ({type(e).__name__}). Showing feature values instead.")
            st.dataframe(xt.iloc[[i]].T.rename(columns={xt.index[i]: "value"}))
