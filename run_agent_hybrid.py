import json
from typing import Dict, Any
import click

from agent.graph_hybrid import build_graph

@click.command()
@click.option("--batch", type=str, required=True, help="Path to input JSONL file.")
@click.option("--out", type=str, required=True, help="Path to output JSONL file.")
def main(batch: str, out: str):
    graph = build_graph()
    with open(batch, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    with open(out, "w", encoding="utf-8") as fout:
        for line in lines:
            record = json.loads(line)
            qid = record["id"]
            question = record["question"]
            format_hint = record["format_hint"]

            state_in: Dict[str, Any] = {
                "id": qid,
                "question": question,
                "format_hint": format_hint,
            }

            final_state = graph.invoke(state_in, {"recursion_limit": 20})

            final_answer = final_state.get("final_answer", None)
            sql = final_state.get("sql", "")
            explanation = final_state.get("explanation", "")
            citations = final_state.get("citations", [])
            confidence = 1.0 if final_answer is not None else 0.3

            out_record = {
                "id": qid,
                "final_answer": final_answer,
                "sql": sql,
                "confidence": confidence,
                "explanation": explanation,
                "citations": citations,
            }
            fout.write(json.dumps(out_record) + "\n")

if __name__ == "__main__":
    main()
