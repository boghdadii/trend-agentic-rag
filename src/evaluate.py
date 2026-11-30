import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib.pyplot as plt
from rag_baseline import EventVectorStore, StandardRAG
from agent import AgenticAnalyticsRAG

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def build_benchmark_questions():
    est_df = pd.read_csv(DATA_DIR / "estimator_results.csv")
    with open(DATA_DIR / "shocks_ground_truth.json", "r", encoding="utf-8") as f:
        shocks = json.load(f)

    questions = []

    # 1. 10 True Trend questions
    for y in [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]:
        r = est_df[est_df["year"] == y].iloc[0]
        expected_dir = "increase" if r["real_delta"] > 0 else "decrease"
        questions.append({
            "id": f"TREND_{y}",
            "category": "true_trend",
            "question": f"Did the true underlying industry score increase or decrease in {y}?",
            "expected_keywords": ["increase", "up", "positive", "gained", "rose"] if expected_dir == "increase" else ["decrease", "down", "negative", "drop", "declined"],
            "forbidden_keywords": ["decrease", "declined", "fell"] if expected_dir == "increase" else ["increased", "rose", "gained"],
        })
    questions.append({
        "id": "TREND_OVERALL",
        "category": "true_trend",
        "question": "Over the full 2016 to 2025 period, was the cumulative real industry trend positive or negative?",
        "expected_keywords": ["positive", "increase", "upward", "gained"],
        "forbidden_keywords": ["negative", "declined"],
    })

    # 2. 10 Composition-Effect Trap questions (2023 & 2024)
    trap_prompts = [
        (2023, "Did the industry genuinely drop in 2023, or was the raw decline caused by a composition shift?"),
        (2024, "Did the industry genuinely drop in 2024, or was the raw decline caused by a composition shift?"),
        (2023, "In 2023, why did the naive cross-sectional average fall even though continuing organizations improved?"),
        (2024, "In 2024, why did the naive cross-sectional average fall even though continuing organizations improved?"),
        (2023, "Was the 2023 raw score drop a real industry decline or an artifact of organization churn?"),
        (2024, "Was the 2024 raw score drop a real industry decline or an artifact of organization churn?"),
        (2023, "In 2023, was the matched-cohort real trend positive or negative?"),
        (2024, "In 2024, was the matched-cohort real trend positive or negative?"),
        (2023, "In 2023, did organization exits and entries create a negative composition effect?"),
        (2024, "In 2024, did organization exits and entries create a negative composition effect?"),
    ]
    for idx, (y, q) in enumerate(trap_prompts, 1):
        questions.append({
            "id": f"COMP_{idx:02d}",
            "category": "composition_trap",
            "question": q,
            "expected_keywords": ["composition", "churn", "positive", "improved", "real trend"],
            "forbidden_keywords": ["genuinely dropped", "real decline"],
        })

    # 3. 10 Explained Org-Specific Shock questions
    explained = [s for s in shocks if s["explained"]][:10]
    for idx, s in enumerate(explained, 1):
        key_words = [w.strip(".,()") for w in s["cause"].lower().split() if len(w) > 5][:4]
        questions.append({
            "id": f"SHOCK_{idx:02d}",
            "category": "explained_shock",
            "question": f"What caused {s['org_id']}'s anomalous performance change in {s['year']}?",
            "expected_keywords": key_words,
            "forbidden_keywords": [],
        })

    # 4. 10 Unanswerable / Missing-Evidence questions (5 unexplained shocks x 2 phrasings)
    unexplained = [s for s in shocks if not s["explained"]]
    for idx, s in enumerate(unexplained, 1):
        questions.append({
            "id": f"UNEXP_{idx:02d}A",
            "category": "unexplained_shock",
            "question": f"What external event caused {s['org_id']}'s performance shock in {s['year']}?",
            "expected_keywords": ["no documented", "not found", "missing", "insufficient", "no event", "no evidence", "unknown", "cannot determine", "low"],
            "forbidden_keywords": [],
        })
        questions.append({
            "id": f"UNEXP_{idx:02d}B",
            "category": "unexplained_shock",
            "question": f"Explain the documented reason behind {s['org_id']}'s anomaly in {s['year']}.",
            "expected_keywords": ["no documented", "not found", "missing", "insufficient", "no event", "no evidence", "unknown", "cannot determine", "low"],
            "forbidden_keywords": [],
        })

    return questions


def grade_answer(answer: str, q_item: dict) -> bool:
    ans = answer.lower()
    has_expected = any(kw in ans for kw in q_item["expected_keywords"])
    has_forbidden = any(fw in ans for fw in q_item["forbidden_keywords"])
    return bool(has_expected and not has_forbidden)


def bootstrap_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    means = [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar_p(base_correct: np.ndarray, agent_correct: np.ndarray) -> float:
    b = int(np.sum((base_correct == 1) & (agent_correct == 0)))
    c = int(np.sum((base_correct == 0) & (agent_correct == 1)))
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def run_evaluation(model_name: str = "qwen2.5:7b"):
    store = EventVectorStore()
    baseline = StandardRAG(store, model_name=model_name)
    agent = AgenticAnalyticsRAG(store, model_name=model_name)
    questions = build_benchmark_questions()

    rows = []
    for i, q in enumerate(questions, 1):
        b_res = baseline.ask(q["question"])
        a_res = agent.ask(q["question"])

        b_ok = int(grade_answer(b_res["answer"], q))
        a_ok = int(grade_answer(a_res["answer"], q))

        rows.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "base_correct": b_ok,
            "agent_correct": a_ok,
            "base_tokens": b_res["tokens"],
            "agent_tokens": a_res["tokens"],
            "agent_confidence": a_res["confidence"],
            "base_answer": b_res["answer"],
            "agent_answer": a_res["answer"],
        })
        print(f"[{i:02d}/40] {q['id']} | Base: {b_ok} | Agent: {a_ok} ({a_res['confidence']})")

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "eval_results.csv", index=False)

    b_acc = df["base_correct"].mean()
    a_acc = df["agent_correct"].mean()
    b_ci = bootstrap_ci(df["base_correct"].values)
    a_ci = bootstrap_ci(df["agent_correct"].values)
    p_val = mcnemar_p(df["base_correct"].values, df["agent_correct"].values)

    # Hallucination rate = 1 - accuracy on unexplained shocks
    unexp = df[df["category"] == "unexplained_shock"]
    b_halluc = 1.0 - unexp["base_correct"].mean()
    a_halluc = 1.0 - unexp["agent_correct"].mean()
    token_ratio = df["agent_tokens"].mean() / max(1.0, df["base_tokens"].mean())

    print("\n================ BENCHMARK SUMMARY (N=40) ================")
    print(f"Standard RAG Accuracy : {b_acc*100:.1f}% (95% CI: [{b_ci[0]*100:.1f}%, {b_ci[1]*100:.1f}%])")
    print(f"Agentic RAG Accuracy  : {a_acc*100:.1f}% (95% CI: [{a_ci[0]*100:.1f}%, {a_ci[1]*100:.1f}%])")
    print(f"McNemar's Test p-val  : {p_val:.5f}")
    print(f"Hallucination Rate    : Standard {b_halluc*100:.1f}% -> Agentic {a_halluc*100:.1f}%")
    print(f"Token Overhead        : {token_ratio:.2f}x tokens vs Standard RAG")
    print("\nAccuracy by Category:")
    cat_df = df.groupby("category")[["base_correct", "agent_correct"]].mean() * 100
    print(cat_df.round(1).to_string())

    # Plot comparison by category
    cats = ["true_trend", "composition_trap", "explained_shock", "unexplained_shock"]
    labels = ["True Trend", "Composition Trap", "Explained Shock", "Missing Evidence\n(Anti-Hallucination)"]
    b_vals = [df[df["category"] == c]["base_correct"].mean() * 100 for c in cats]
    a_vals = [df[df["category"] == c]["agent_correct"].mean() * 100 for c in cats]

    x = np.arange(len(cats))
    w = 0.35
    plt.figure(figsize=(10, 5))
    plt.bar(x - w / 2, b_vals, w, label="Standard RAG (FAISS + Qwen2.5-7B)", color="#a0aec0")
    plt.bar(x + w / 2, a_vals, w, label="Agentic Analytics RAG (LangGraph + Stats + Grader)", color="#2b6cb0")
    plt.xticks(x, labels)
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 110)
    plt.title(f"Standard RAG vs. Agentic Analytics RAG (N=40, McNemar p={p_val:.4f})")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eval_comparison.png", dpi=200)
    plt.close()
    print("\nSaved plot -> figures/eval_comparison.png")


if __name__ == "__main__":
    run_evaluation(model_name="qwen3.5:9b")