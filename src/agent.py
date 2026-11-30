import re
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Optional
import pandas as pd
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
from rag_baseline import EventVectorStore, get_token_count

DATA_DIR = Path("data")


class AgentState(TypedDict):
    question: str
    search_query: str
    intent: str
    org_id: Optional[str]
    year: Optional[int]
    stats_context: str
    retrieved_docs: List[Dict[str, Any]]
    attempts: int
    evidence_status: str
    confidence: str
    confidence_reason: str
    answer: str
    tokens: int


class AgenticAnalyticsRAG:
    def __init__(self, store: EventVectorStore, model_name: str = "qwen3.5:9b"):
        self.store = store
        self.llm = ChatOllama(model=model_name, temperature=0, reasoning=False)
        self.est_df = pd.read_csv(DATA_DIR / "estimator_results.csv")
        self.anom_df = pd.read_csv(DATA_DIR / "detected_anomalies.csv")
        self.graph = self._build_graph()

    def _router_node(self, state: AgentState) -> Dict[str, Any]:
        q = state["question"]
        org_match = re.search(r"Org_\d{2}", q)
        year_match = re.search(r"20(1[6-9]|2[0-5])", q)

        org_id = org_match.group(0) if org_match else None
        year = int(year_match.group(0)) if year_match else None

        q_low = q.lower()
        if org_id and any(w in q_low for w in ["why", "cause", "spike", "drop", "shock", "anomaly", "explain"]):
            intent = "shock"
        elif any(w in q_low for w in ["composition", "churn", "fake", "genuinely", "naive", "real trend"]):
            intent = "composition"
        elif org_id:
            intent = "shock"
        else:
            intent = "trend"

        return {
            "search_query": q,
            "intent": intent,
            "org_id": org_id,
            "year": year,
            "attempts": 0,
            "tokens": 0,
        }

    def _stats_tool_node(self, state: AgentState) -> Dict[str, Any]:
        org_id = state.get("org_id")
        year = state.get("year")
        lines = []

        if year and year in self.est_df["year"].values:
            r = self.est_df[self.est_df["year"] == year].iloc[0]
            sig = "statistically significant" if r["p_value"] < 0.05 else "not statistically significant"
            lines.append(
                f"Year {year} Panel Decomposition: Naive raw delta = {r['naive_delta']:+.2f}, "
                f"Matched-Cohort Real Trend delta = {r['real_delta']:+.2f} (p={r['p_value']:.4f}, {sig}), "
                f"Composition Effect (org churn) = {r['composition_effect']:+.2f}, "
                f"Matched orgs = {int(r['n_matched'])}/{int(r['n_orgs'])}, "
                f"Cumulative Real Trend = {r['real_cum']:+.2f} (95% CI: [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}])."
            )
        else:
            r_last = self.est_df.iloc[-1]
            lines.append(
                f"Full 2016–2025 Panel: Cumulative Real Trend = {r_last['real_cum']:+.2f} "
                f"(95% CI: [{r_last['ci_low']:+.2f}, {r_last['ci_high']:+.2f}]), "
                f"vs Naive Cumulative = {r_last['naive_cum']:+.2f}."
            )

        if org_id:
            sub = self.anom_df[self.anom_df["org_id"] == org_id]
            if year:
                sub = sub[sub["year"] == year]
            if len(sub) > 0:
                for _, a in sub.iterrows():
                    direction = "positive spike" if a["residual"] > 0 else "negative drop"
                    lines.append(
                        f"Anomaly Detected for {a['org_id']} in {int(a['year'])}: {direction} "
                        f"(YoY change = {a['yoy_change']:+.2f}, residual = {a['residual']:+.2f}, z-score = {a['z_score']:+.2f})."
                    )
            else:
                lines.append(f"No statistically significant anomaly (|z| >= 2.5) detected for {org_id} in {year or 'panel'}.")

        return {"stats_context": "\n".join(lines)}

    def _retrieve_node(self, state: AgentState) -> Dict[str, Any]:
        docs = self.store.search(
            query=state["search_query"],
            k=3,
            org_id=state.get("org_id"),
            year=state.get("year"),
            exclude_raw_summary=True,
        )
        # Keep only org-specific or industry event docs (ignore routine noise if shock exists)
        return {"retrieved_docs": docs, "attempts": state["attempts"] + 1}

    def _grade_evidence_node(self, state: AgentState) -> Dict[str, Any]:
        intent = state["intent"]
        docs = state["retrieved_docs"]
        org_id = state.get("org_id")
        attempts = state["attempts"]

        # For pure trend / composition questions, statistical engine provides primary ground truth
        if intent in ("trend", "composition"):
            return {
                "evidence_status": "sufficient",
                "confidence": "HIGH",
                "confidence_reason": "Supported by matched-cohort decomposition, 95% bootstrap CI, and paired t-test.",
            }

        # For org-specific shock questions, verify an actual org_shock event brief exists
        org_shock_docs = [
            d for d in docs
            if d["category"] == "org_shock" and (not org_id or d["org_id"] == org_id) and d["score"] >= 0.35
        ]

        if org_shock_docs:
            return {
                "evidence_status": "sufficient",
                "confidence": "HIGH",
                "confidence_reason": f"Matched anomaly statistics corroborated by event brief {org_shock_docs[0]['doc_id']} (sim={org_shock_docs[0]['score']:.2f}).",
            }

        if attempts < 2:
            return {"evidence_status": "rewrite"}

        return {
            "evidence_status": "insufficient",
            "confidence": "LOW",
            "confidence_reason": "Anomaly confirmed statistically, but no corroborating event brief exists in the corpus (missing external evidence).",
        }

    def _rewrite_query_node(self, state: AgentState) -> Dict[str, Any]:
        org_id = state.get("org_id") or ""
        year = state.get("year") or ""
        prompt = (
            f"Rewrite this search query to find corporate event briefs explaining a digital performance shock "
            f"for {org_id} in {year}. Output ONLY the short search query.\nOriginal: {state['question']}"
        )
        resp = self.llm.invoke(prompt)
        return {
            "search_query": resp.content.strip(),
            "tokens": state["tokens"] + get_token_count(resp),
        }

    def _synthesize_node(self, state: AgentState) -> Dict[str, Any]:
        docs = state["retrieved_docs"]
        doc_text = "\n".join(
            [f"- [{d['doc_id']}] ({d['org_id']}, {d['year']}, {d['category']}): {d['text']}" for d in docs]
        ) or "No relevant event briefs found."

        guardrail = ""
        if state["confidence"] == "LOW":
            guardrail = (
                "CRITICAL: Evidence is INSUFFICIENT. Do NOT invent or guess a cause. "
                "Explicitly state that no documented cause or event brief was found in the corpus."
            )

        prompt = (
            "You are an Explainable AI Analytics Agent for Bowen Craggs longitudinal benchmarking.\n"
            "Answer concisely using ONLY the verified statistics and event briefs below.\n"
            f"{guardrail}\n\n"
            f"Verified Statistics:\n{state['stats_context']}\n\n"
            f"Retrieved Event Briefs:\n{doc_text}\n\n"
            f"Confidence Rating: {state['confidence']} ({state['confidence_reason']})\n\n"
            f"Question: {state['question']}\n"
            "Format your answer in 2-3 clear sentences and end with: [Confidence: HIGH/MEDIUM/LOW]"
        )
        resp = self.llm.invoke(prompt)
        return {
            "answer": resp.content.strip(),
            "tokens": state["tokens"] + get_token_count(resp),
        }

    def _route_after_grade(self, state: AgentState) -> str:
        return "rewrite" if state["evidence_status"] == "rewrite" else "synthesize"

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("router", self._router_node)
        builder.add_node("stats_tool", self._stats_tool_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("grade", self._grade_evidence_node)
        builder.add_node("rewrite", self._rewrite_query_node)
        builder.add_node("synthesize", self._synthesize_node)

        builder.add_edge(START, "router")
        builder.add_edge("router", "stats_tool")
        builder.add_edge("stats_tool", "retrieve")
        builder.add_edge("retrieve", "grade")
        builder.add_conditional_edges("grade", self._route_after_grade, {"rewrite": "rewrite", "synthesize": "synthesize"})
        builder.add_edge("rewrite", "retrieve")
        builder.add_edge("synthesize", END)
        return builder.compile()

    def ask(self, question: str) -> Dict[str, Any]:
        result = self.graph.invoke({"question": question})
        return {
            "answer": result["answer"],
            "docs": result["retrieved_docs"],
            "tokens": result["tokens"],
            "confidence": result["confidence"],
            "intent": result["intent"],
        }