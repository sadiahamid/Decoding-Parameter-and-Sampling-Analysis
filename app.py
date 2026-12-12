# Streamlit screen. Run with: streamlit run app.py
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from analysis import add_scores, summarize
from config import MAX_TOKENS, MODELS, RESULTS_DIR, SWEEPS, raw_path
from experiment import run_experiment
from items import FACT_ITEMS, STRUCTURE_ITEMS
from metrics import similarity
from ollama_client import generate, ollama_online

# Main score of each experiment (shown in the chart)
SCORE = {"determinism": "similarity_pct", "hallucination": "hallucination_pct",
         "structure": "structure_pct"}
DEFAULT_PROMPT = "Explain Artificial Intelligence in simple words."

st.set_page_config(page_title="LLM Sampling Lab", layout="wide")


def load(experiment):
    path = raw_path(experiment)
    return pd.read_csv(path) if os.path.exists(path) else None


# ---------- Sidebar ----------
st.sidebar.title("LLM Sampling Lab")
online = ollama_online()
if online:
    st.sidebar.success("Ollama online")
else:
    st.sidebar.error("Ollama offline")
temperature = st.sidebar.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
top_k = st.sidebar.slider("Top-K", 1, 100, 40)
top_p = st.sidebar.slider("Top-P", 0.0, 1.0, 0.9, 0.05)
models = st.sidebar.multiselect("Models", list(MODELS), default=list(MODELS))

tab_try, tab_sweep, tab_results, tab_answers = st.tabs(
    ["Try a prompt", "Run sweep", "Results", "Saved answers"])

# ---------- One setting, any prompt ----------
with tab_try:
    prompt = st.text_area("Prompt", DEFAULT_PROMPT)
    runs = st.number_input("Runs", 1, 10, 3)
    if st.button("Run", disabled=not online):
        try:
            for model in models:
                st.subheader(model)
                outputs = []
                for number in range(1, runs + 1):
                    with st.spinner(f"{model}: run {number} of {runs}, please wait..."):
                        output = generate(MODELS[model], prompt, temperature, top_k, top_p,
                                          MAX_TOKENS["determinism"])
                    outputs.append(output)
                    st.markdown(f"**Run {number}**")
                    st.write(output)
                if runs > 1:
                    st.metric("Similarity between runs", f"{similarity(outputs) * 100:.1f}%")
        except requests.RequestException as error:
            st.error(f"Ollama error: {error}")

# ---------- Full sweep ----------
with tab_sweep:
    st.warning("A new sweep replaces the saved CSV file of that experiment.")
    experiment = st.selectbox("Experiment", list(SCORE), key="run_experiment")
    runs = st.number_input("Runs per setting", 1, 5, 3)
    if experiment == "determinism":
        items = [{"id": "D1", "prompt": st.text_area("Sweep prompt", DEFAULT_PROMPT)}]
    elif experiment == "hallucination":
        items = FACT_ITEMS
    else:
        items = STRUCTURE_ITEMS
    if st.button("Run sweep", disabled=not (online and models)):
        base = {"temperature": temperature, "top_k": top_k, "top_p": top_p}
        try:
            bar = st.progress(0.0, text="Starting...")
            data = run_experiment(experiment, items, models, runs, base, bar)
            bar.progress(1.0, text="Finished")
            st.success(f"{len(data)} answers saved")
        except requests.RequestException as error:
            st.error(f"Ollama error: {error}")

# ---------- Tables and charts ----------
with tab_results:
    experiment = st.selectbox("Experiment", list(SCORE), key="result_experiment")
    data = load(experiment)
    if data is None:
        st.info("Run this experiment first.")
    else:
        table = summarize(data, experiment)
        table.to_csv(os.path.join(RESULTS_DIR, f"{experiment}_summary.csv"), index=False)
        for parameter in SWEEPS:
            part = table[table["sweep"] == parameter]
            chart = px.line(part, x=parameter, y=SCORE[experiment], color="model",
                            markers=True, range_y=[0, 100], title=f"Effect of {parameter}")
            st.plotly_chart(chart, key=f"chart_{parameter}")
        st.dataframe(table.round(2), hide_index=True)

# ---------- Read the real answers ----------
with tab_answers:
    experiment = st.selectbox("Experiment", list(SCORE), key="answer_experiment")
    data = load(experiment)
    if data is None:
        st.info("No saved answers yet.")
    else:
        data = add_scores(data, experiment)
        model = st.selectbox("Model", data["model"].unique())
        item = st.selectbox("Question", data["item_id"].unique())
        parameter = st.radio("Parameter", list(SWEEPS), horizontal=True)
        part = data[(data["model"] == model) & (data["item_id"] == item)
                    & (data["sweep"] == parameter)]
        if not part.empty:
            st.caption(part["prompt"].iloc[0])
        st.dataframe(part.drop(columns=["experiment", "prompt"]), hide_index=True)
        for _, row in part.iterrows():
            with st.expander(f"{parameter} = {row[parameter]}, run {row['run']}"):
                st.write(row["output"])