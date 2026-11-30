# Agentic Analytics RAG for Longitudinal Trend Analysis & Anomaly Attribution

An end-to-end **Statistical Decomposition + LangGraph Agentic RAG** system built to analyze longitudinal multi-organization metrics under panel churn, detect organization-specific anomalies, attribute shocks to external events, and refuse to hallucinate when corroborating evidence is missing.

Modeled on corporate digital communications benchmarking (10-year longitudinal panel, 280-point composite index across 8 core areas), this project demonstrates why pairing a deterministic statistical engine with a self-grading agentic retriever outperforms standard RAG on longitudinal intelligence tasks.

---

## The Core Problem: Composition Bias vs. Real Trends

When tracking organizations over time, raw cross-sectional averages are easily distorted when high-scoring organizations exit the benchmark or lower-scoring organizations enter (**composition effects**). Simultaneously, individual organizations experience sudden shocks driven by external or internal events.

* **A pure LLM / Standard RAG** reads raw averages and gets fooled by composition shifts—or hallucinates causes when an anomaly has no documented event brief.
* **A pure statistics script** detects mathematical shifts and anomalies, but cannot retrieve or explain the qualitative corporate events behind them.

This system bridges both layers using a **deterministic statistical decomposition engine** coupled with a **LangGraph agentic verification loop** powered by a local open-source LLM (`Qwen3.5-9B` via Ollama, zero API cost).

---

## System Architecture

```text
Analyst Query
     │
     ▼
┌─────────────────────┐
│   1. Router Node    │  Extracts intent (trend / composition / shock), org_id, year
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 2. Stats Tool Node  │  Matched-Cohort Fixed-Effects decomposition, 95% cluster-bootstrap CI,
└──────────┬──────────┘  paired t-test p-value, & residual z-score anomaly check (|z| >= 2.5)
           ▼
┌─────────────────────┐
│ 3. Filtered FAISS   │  Metadata-filtered semantic search over 60 corporate/industry event briefs
└──────────┬──────────┘  (all-MiniLM-L6-v2 embeddings)
           ▼
┌─────────────────────┐     Weak evidence & attempts < 2     ┌────────────────────┐
│ 4. Evidence Grader  │ ───────────────────────────────────► │ 5. Query Rewriter  │──┐
│  & XAI Confidence   │                                      └────────────────────┘  │
└──────────┬──────────┘ ◄────────────────────────────────────────────────────────────┘
           │ Sufficient (HIGH) or Missing Evidence (LOW)
           ▼
┌─────────────────────┐
│ 6. Synthesize Node  │  Grounded answer + explicit [Confidence: HIGH / LOW] guardrail
└─────────────────────┘
```

---

## 1. Statistical Engine: Recovering True Trends Under Org Churn

To rigorously validate estimator accuracy against known ground truth, we construct a **10-year synthetic longitudinal panel (2016–2025, 500 organization-year observations)** across 58 total organizations (50 active per year), injecting deliberate panel turnover in **2023–2024** (high-scoring incumbents exiting while lower-scoring entrants join) alongside 20 organization-specific shocks (15 documented in the event corpus, 5 deliberately undocumented).

### Composition Decomposition Results (Overall 280-pt Score)

| Year | Active Orgs | Matched Cohort | Naive Mean $\Delta$ | Matched Real Trend $\Delta$ | Composition Effect | Paired $t$-test $p$-value |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2017 | 50 | 50 | +2.472 | +2.472 | 0.000 | 0.00000 |
| 2018 | 50 | 50 | +2.367 | +2.367 | 0.000 | 0.00009 |
| 2019 | 50 | 50 | +1.330 | +1.330 | 0.000 | 0.04620 |
| 2020 | 50 | 50 | -0.561 | -0.561 | 0.000 | 0.43041 |
| 2021 | 50 | 50 | +3.144 | +3.144 | 0.000 | 0.00217 |
| 2022 | 50 | 50 | +1.810 | +1.810 | 0.000 | 0.06200 |
| **2023** | **50** | **46** | **-5.733** *(biased)* | **+2.563** | **-8.296** | **0.02701** |
| **2024** | **50** | **46** | **-4.564** *(biased)* | **+3.189** | **-7.753** | **0.01296** |
| 2025 | 50 | 50 | +1.918 | +1.918 | 0.000 | 0.04916 |

In 2023 and 2024, the **Naive Cross-Sectional Mean** signals a sharp industry crash (`-5.73` and `-4.56`), whereas the **Matched-Cohort / Fixed-Effects Estimator** accurately recovers the statistically significant positive underlying trend (`+2.56`, $p=0.027$; `+3.19`, $p=0.013$) and isolates the negative composition effect caused by panel churn. Residual anomaly detection ($\vert{}z\vert{} \ge 2.5$) flags 30 organization-level anomalies across the panel.

![Trend Recovery with 95% Bootstrap CI](figures/trend_recovery_ci.png)
![Annual Composition Decomposition](figures/composition_decomposition.png)

---

## 2. Benchmark Evaluation: Standard RAG vs. Agentic Analytics RAG

Both systems were evaluated head-to-head on **40 ground-truth analyst questions** across 4 categories (10 True Trend, 10 Composition-Effect Traps, 10 Explained Org Shocks, and 10 Unexplained/Missing-Evidence Shocks) running **`Qwen3.5-9B`** locally via Ollama on GPU (zero API cost).

| Metric | Standard RAG (`FAISS` + `Qwen3.5-9B`) | Agentic Analytics RAG (`LangGraph` + Stats + Grader) | Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy ($N=40$)** | 70.0% *(95% CI: 55.0%–85.0%)* | **95.0%** *(95% CI: 87.5%–100.0%)* | **+25.0 pp** |
| **McNemar's Test ($p$-value)** | — | **$p = 0.00635$** | Statistically significant ($p < 0.01$) |
| **Composition-Effect Traps ($N=10$)** | 50.0% | **100.0%** | **+50.0 pp** |
| **Explained Org Shocks ($N=10$)** | 100.0% | **100.0%** | Parity |
| **True Trend Direction ($N=10$)** | 80.0% | **80.0%** | Parity *(see Error Analysis)* |
| **Missing-Evidence Hallucination Rate ($N=10$)** | 50.0% | **0.0%** | **-50.0 pp (100% calibrated LOW)** |
| **Mean Token Overhead** | 1.00$\times$ | **1.45$\times$** | Low-cost bounded loop |

![Standard RAG vs Agentic Analytics RAG Evaluation](figures/eval_comparison.png)

### Honest Error Analysis (The 2 Agent Misses)

Inspecting the 2 missed questions out of 40 reveals clear, actionable behavior rather than random hallucination:
1. **`TREND_OVERALL` (Regex Range Routing $\rightarrow$ Safe Guardrail Trigger):** The router regex extracted only the first year (`2016`) from *"2016 to 2025"*, passing only 2016 baseline stats to synthesis. Instead of guessing, the agent detected the incomplete window, refused to speculate, and dropped its rating to `[Confidence: LOW]`—confirming the anti-hallucination guardrail protects against upstream routing bugs. *(Future fix: parse start/end year spans in the router.)*
2. **`TREND_2020` (YoY Noise vs. Cumulative Signal):** In 2020, the single-year delta was statistically insignificant (`-0.56`, $p = 0.43$), while the cumulative 2016–2020 trend was significantly positive (`+5.61`, 95% CI `[+4.30, +6.79]`). The LLM anchored on the statistically significant cumulative figure instead of the noisy single-year delta.

---

## Repository Structure

```text
trend-agentic-rag/
├── data/
│   ├── panel_metrics.csv           # 10-year synthetic longitudinal panel (500 rows)
│   ├── ground_truth_trends.csv     # Known underlying industry trend
│   ├── event_briefs.json           # 60 corporate & industry event briefs (FAISS corpus)
│   ├── shocks_ground_truth.json    # 20 injected org shocks (15 explained, 5 unexplained)
│   ├── estimator_results.csv       # Decomposition output, p-values, 95% bootstrap CIs
│   ├── detected_anomalies.csv      # Residual z-score anomalies (|z| >= 2.5)
│   └── eval_results.csv            # Full 40-question benchmark logs (Base vs. Agent)
├── figures/
│   ├── trend_recovery_ci.png       # Naive vs. Matched-Cohort vs. Ground Truth (+95% CI)
│   ├── composition_decomposition.png
│   └── eval_comparison.png         # Standard RAG vs. Agentic Analytics RAG accuracy
├── src/
│   ├── generate_data.py            # Panel & event corpus generator
│   ├── estimators.py               # Decomposition, cluster bootstrap, & anomaly detector
│   ├── rag_baseline.py             # FAISS index & Standard RAG baseline
│   ├── agent.py                    # LangGraph Agentic Analytics RAG + XAI Confidence Grader
│   └── evaluate.py                 # 40-question evaluation harness + McNemar's test
├── colab_benchmark.ipynb           # Reproducible GPU notebook (Ollama + Qwen3.5-9B)
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Run Statistical Decomposition Locally (CPU)
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/estimators.py
```

### 2. Run Full 40-Question Agentic RAG Benchmark (Local Ollama or Colab GPU)
Ensure [Ollama](https://ollama.com/) is running with `qwen3.5:9b` pulled (`ollama pull qwen3.5:9b`), or execute `colab_benchmark.ipynb` on a T4/L4 GPU runtime:
```bash
python src/evaluate.py
```