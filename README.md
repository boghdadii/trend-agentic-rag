# Explainable Agentic Analytics RAG for Longitudinal Trend & Anomaly Intelligence

An end-to-end **Explainable AI (XAI) Statistical Decomposition + LangGraph Agentic RAG** system built to analyze longitudinal multi-organization metrics under panel churn, detect organization-specific anomalies, attribute shocks to external events, and refuse to hallucinate when corroborating evidence is missing.

Modeled on corporate digital communications benchmarking (10-year longitudinal panel, 280-point composite index across 8 core areas), this project demonstrates why pairing a **glass-box statistical engine** with an **auditable, self-grading agentic retriever** outperforms black-box Standard RAG on longitudinal intelligence tasks.

---

## The Core Problem: Composition Bias, Anomalies & Black-Box Hallucination

When tracking organizations over time, raw cross-sectional averages are easily distorted when high-scoring organizations exit the benchmark or lower-scoring organizations enter (**composition effects**). Simultaneously, individual organizations experience sudden shocks driven by external or internal developments.

* **A pure LLM / Standard RAG** operates as an opaque black box: it reads raw averages, gets fooled by composition shifts, and frequently invents plausible-sounding causes when an anomaly has no documented event brief.
* **A pure statistics script** detects mathematical shifts and anomalies, but cannot retrieve or explain the qualitative corporate events behind them.

This system bridges both layers by coupling a **deterministic statistical decomposition engine** with a **transparent LangGraph verification loop** powered by a local open-source LLM (`Qwen3.5-9B` via Ollama, zero API cost).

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
│ 4. XAI Evidence     │ ───────────────────────────────────► │ 5. Query Rewriter  │──┐
│  Grader & Confidence│                                      └────────────────────┘  │
└──────────┬──────────┘ ◄────────────────────────────────────────────────────────────┘
           │ Auditable rule check -> HIGH (grounded) or LOW (abstain)
           ▼
┌─────────────────────┐
│ 6. Synthesize Node  │  Traceable answer citing verified stats + doc_ids + [Confidence: HIGH/LOW]
└─────────────────────┘
```

---

## Explainability & Transparency Design (XAI)

Rather than treating an LLM as an end-to-end oracle, explainability is enforced across **four auditable layers**:

### 1. Mathematical & Decompositional Explainability
Every headline industry shift is explicitly broken down into interpretable components so analysts can see *why* a score changed:
$$\Delta \text{Total (Naive Mean)} = \Delta \text{Real Underlying Trend (Matched Cohort)} + \Delta \text{Composition Effect (Org Churn)}$$
Each estimate is paired with a **95% cluster-bootstrap confidence interval** (resampling organizations with replacement) and a **paired $t$-test $p$-value** to distinguish statistically significant movement from random noise.

### 2. Counterfactual Residual Anomaly Detection
Instead of flagging raw score jumps, organization-level anomalies are defined relative to expected industry movement:
$$\text{Residual}_{i,t} = \Delta \text{Score}_{i,t} - \Delta \text{Real Industry Trend}_{t}$$
Flagging observations where $\vert{}z\text{-score}\vert{} \ge 2.5$ provides a transparent statistical justification for separating broader industry trends from organization-specific shocks.

### 3. Glass-Box Evidence Grader & Linguistic Confidence Rules
In `src/agent.py`, the **Evidence Grader Node** applies explicit, human-inspectable decision rules before the LLM is permitted to synthesize an answer:

| Query Intent | Auditable Grading Condition | Action Taken | Linguistic Confidence | Plain-English Rationale Logged |
| :--- | :--- | :--- | :---: | :--- |
| `trend` / `composition` | Verified by Matched-Cohort decomposition, 95% CI, and paired $t$-test | Route directly to Synthesis | **`HIGH`** | *"Supported by matched-cohort decomposition, 95% bootstrap CI, and paired t-test."* |
| `shock` (Attempt 1 or 2) | Retrieved doc has `category == "org_shock"`, exact `org_id` match, and cosine similarity $\ge 0.35$ | Ground Synthesis in retrieved `doc_id` + anomaly $z$-score | **`HIGH`** | *"Matched anomaly statistics corroborated by event brief `DOC_XXX` (sim=0.XX)."* |
| `shock` (Attempt 1 fails) | No qualifying `org_shock` brief found | Trigger 1 bounded query rewrite & re-retrieve | *Pending* | Re-queries FAISS once to rule out phrasing mismatch |
| `shock` (Attempt 2 fails) | Still no corroborating `org_shock` brief above threshold | Inject hard anti-hallucination guardrail | **`LOW`** | *"Anomaly confirmed statistically, but no corroborating event brief exists in the corpus (missing external evidence)."* |

### 4. End-to-End Traceability & Safe Abstention
Every output separates **verified numerical facts** (computed deterministically by `estimators.py`) from **documentary evidence** (cited by `doc_id`, `org_id`, and `year`). When evidence is missing or incomplete, the system explicitly abstains instead of fabricating a cause—achieving a **0.0% hallucination rate** across all 10 unexplained-shock benchmark queries (vs. 50.0% for Standard RAG).

> **Example Safe Abstention Trace (`TREND_OVERALL`):**  
> When an upstream router regex passed only 2016 baseline stats for a 2016–2025 query, the agent refused to guess and replied:  
> *"The provided verified statistics only cover the Year 2016 panel decomposition, which shows a cumulative real trend of +0.00 for that specific baseline year; there is no data available to determine the trend over the full 2016 to 2025 period. Consequently, it is impossible to answer whether the cumulative real industry trend was positive or negative based strictly on the supplied information. **[Confidence: LOW]**"*

---

## 1. Statistical Engine Results: Recovering True Trends Under Org Churn

To validate estimator accuracy against known ground truth, we construct a **10-year synthetic longitudinal panel (2016–2025, 500 organization-year observations)** across 58 total organizations (50 active per year), injecting deliberate panel turnover in **2023–2024** (high-scoring incumbents exiting while lower-scoring entrants join) alongside 20 organization-specific shocks (15 documented in the event corpus, 5 deliberately undocumented).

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

In 2023 and 2024, the **Naive Cross-Sectional Mean** signals a sharp industry crash (`-5.73` and `-4.56`), whereas the **Matched-Cohort / Fixed-Effects Estimator** recovers the statistically significant positive underlying trend (`+2.56`, $p=0.027$; `+3.19`, $p=0.013$) and isolates the negative composition effect caused by panel churn. Residual anomaly detection ($\vert{}z\vert{} \ge 2.5$) flags 30 organization-level anomalies across the panel.

![Trend Recovery with 95% Bootstrap CI](figures/trend_recovery_ci.png)
![Annual Composition Decomposition](figures/composition_decomposition.png)

---

## 2. Benchmark Evaluation: Standard RAG vs. Agentic Analytics RAG

Both systems were evaluated head-to-head on **40 ground-truth analyst questions** across 4 categories (10 True Trend, 10 Composition-Effect Traps, 10 Explained Org Shocks, and 10 Unexplained/Missing-Evidence Shocks) running **`Qwen3.5-9B`** locally via Ollama on GPU (zero API cost).

| Metric | Standard RAG (`FAISS` + `Qwen3.5-9B`) | Agentic Analytics RAG (`LangGraph` + Stats + XAI Grader) | Improvement |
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

Inspecting the 2 missed questions out of 40 reveals transparent, fixable edge cases rather than random hallucination:
1. **`TREND_OVERALL` (Regex Range Routing $\rightarrow$ Safe Guardrail Trigger):** The router regex extracted only the first year (`2016`) from *"2016 to 2025"*, passing only baseline 2016 stats to synthesis. Instead of guessing, the agent flagged incomplete data and abstained with `[Confidence: LOW]`, validating that the safety guardrail protects against upstream routing errors.
2. **`TREND_2020` (YoY Noise vs. Cumulative Signal):** In 2020, the single-year delta was statistically insignificant (`-0.56`, $p = 0.43$), while the cumulative 2016–2020 trend was significantly positive (`+5.61`, 95% CI `[+4.30, +6.79]`). The LLM anchored on the statistically significant cumulative figure instead of the noisy single-year delta.

---

## Planned Extensions (XAI & Longitudinal Research)

* **Fuzzy Linguistic Confidence Scoring:** Upgrade the current crisp threshold rules in `_grade_evidence_node` to a **Type-1 / Interval Type-2 Fuzzy Inference System** combining continuous statistical significance ($p$-value), cohort retention rate (`n_matched / n_orgs`), and FAISS cosine similarity into smooth linguistic confidence ratings (`HIGH` / `MEDIUM` / `LOW`) with firing-strength explanations.
* **Multi-Year Span Routing & Sub-Metric Attribution:** Parse arbitrary date ranges (e.g., `2016–2025`) and automatically attribute overall index shocks down to the 8 underlying corporate digital areas (`construction`, `message`, `serving_investors`, `serving_society`, etc.).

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