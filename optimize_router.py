import os
import json
from typing import List, Dict, Tuple

import dspy
from dspy.teleprompt import MIPROv2 

from agent.dspy_signatures import RouteSignature, RuleBasedRouter


EXAMPLES: List[Dict] = [
    {
        "id": "q1",
        "question": "According to the product policy, what is the return window (days) for unopened Beverages?",
        "format_hint": "int",
        "gold_route": "rag",
    },
    {
        "id": "q2",
        "question": "Top 3 products by total revenue all-time.",
        "format_hint": "list[{product:str, revenue:float}]",
        "gold_route": "sql",
    },
    {
        "id": "q3",
        "question": "Using the AOV definition from the KPI docs, what was the Average Order Value during 'Winter Classics 1997'?",
        "format_hint": "float",
        "gold_route": "hybrid",
    },
]

def accuracy(pred_routes: List[str], gold_routes: List[str]) -> float:
    correct = sum(p == g for p, g in zip(pred_routes, gold_routes))
    return correct / len(gold_routes)

class NaiveRouter:
    """Baseline router that always returns 'sql'."""
    def __call__(self, question: str, format_hint: str) -> str:
        return "sql"

def evaluate_baselines() -> Tuple[float, float, List[Dict]]:
    gold = [ex["gold_route"] for ex in EXAMPLES]

    naive = NaiveRouter()
    naive_preds = [naive(ex["question"], ex["format_hint"]) for ex in EXAMPLES]
    acc_naive = accuracy(naive_preds, gold)

    improved = RuleBasedRouter()
    improved_preds = [
        improved(question=ex["question"], format_hint=ex["format_hint"]).route
        for ex in EXAMPLES
    ]
    acc_improved = accuracy(improved_preds, gold)

    example_report = [
        {
            "id": ex["id"],
            "gold": ex["gold_route"],
            "naive": n,
            "improved": i,
        }
        for ex, n, i in zip(EXAMPLES, naive_preds, improved_preds)
    ]
    return acc_naive, acc_improved, example_report

class LMBasedRouter(dspy.Module):
    """
    LM-based router that uses a DSPy Predictor over RouteSignature.
    This is the 'student' program that MIPROv2 can optimize.
    """
    def __init__(self):
        super().__init__()
        self.predict = dspy.Predict(RouteSignature)

    def forward(self, question: str, format_hint: str):
        return self.predict(question=question, format_hint=format_hint)

def route_metric(example, pred) -> float:
    """
    Metric for MIPROv2: 1.0 if route matches gold, else 0.0.
    """
    return 1.0 if getattr(pred, "route", None) == example["gold_route"] else 0.0

def maybe_run_miprov2():
    """
    If an LM is configured (e.g., via OLLAMA_URL env var), run MIPROv2
    to optimize the LM-based router on the tiny EXAMPLES set.
    Returns a dict or None.
    """
    ollama_url = os.getenv("OLLAMA_URL", "").strip()

    if not ollama_url:
        return None


    lm = dspy.LM(
        "ollama_chat/phi3.5:3.8b-mini-instruct-q4_K_M",
        api_base=ollama_url,
        api_key="",
        model_type="chat",
    )
    dspy.configure(lm=lm)

    trainset = EXAMPLES

    teleprompter = MIPROv2(
        metric=route_metric,
        auto="light",
        num_threads=1,
        verbose=False,
    )

    student_program = LMBasedRouter()
    optimized_program = teleprompter.compile(
        student=student_program,
        trainset=trainset,
        valset=trainset,
        requires_permission_to_run=False,
    )

    gold = [ex["gold_route"] for ex in EXAMPLES]
    lm_preds = [
        optimized_program(question=ex["question"], format_hint=ex["format_hint"]).route
        for ex in EXAMPLES
    ]
    acc_optimized = accuracy(lm_preds, gold)

    return {
        "type": "miprov2_router",
        "accuracy_after_miprov2": acc_optimized,
        "lm_config": "ollama_chat/phi3.5:3.8b-mini-instruct-q4_K_M via OLLAMA_URL",
    }


def main():
    acc_naive, acc_improved, example_report = evaluate_baselines()
    result = {
        "metric": "route_accuracy",
        "baseline": acc_naive,
        "improved_rule_based": acc_improved,
        "examples": example_report,
    }

    miprov2_report = maybe_run_miprov2()
    if miprov2_report is not None:
        result["miprov2"] = miprov2_report

    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
