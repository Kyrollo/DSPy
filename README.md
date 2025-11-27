# Retail Analytics Copilot (DSPy + LangGraph)

This project implements the Northwind Retail Analytics Copilot using a hybrid RAG + SQL LangGraph agent, with DSPy modules and a small optimization experiment for the router. It is designed to run locally (or on Colab CPU) against a SQLite copy of the Northwind database and a small markdown document corpus.  

- **Hybrid LangGraph pipeline:** `router → retriever → planner → nl_to_sql → executor → synthesizer → validator_repair → END`. The router chooses `rag | sql | hybrid`, then the planner extracts simple constraints (date windows, KPIs), NL→SQL builds SQLite queries, and the synthesizer formats typed answers that match `format_hint`.  
- **RAG over local docs:** A TF‑IDF retriever chunks and indexes `marketing_calendar.md`, `kpi_definitions.md`, `catalog.md`, and `product_policy.md` into paragraph‑level pieces, returning top‑k chunks with IDs like `marketing_calendar::chunk0` that are surfaced as citations. [attached_file:1]  
- **SQL over Northwind SQLite:** A `SQLiteTool` wrapper executes queries against `data/northwind.sqlite` using Orders, "Order Details", Products, Categories, and Customers, and infers table names from SQL strings so actual tables used appear in the `citations` array. [attached_file:1][web:3]  
- **Validator + repair + trace:** `validator_repair_node` performs up to 2 bounded “repair” passes (re‑running executor + synthesizer if there is an SQL error or missing `final_answer`) and appends JSONL traces under `traces/trace_<id>.jsonl`, giving a simple replayable execution log. [attached_file:1][web:53]  

## DSPy module optimized + metric delta

- **Module:** Router (maps each question + `format_hint` to one of `rag | sql | hybrid`) implemented as a DSPy `RuleBasedRouter` module over `RouteSignature`. [attached_file:1]  
- **Metric:** `route_accuracy` on a tiny 3‑example dev set with gold routes (`rag`, `sql`, `hybrid`). A naive baseline router that always returns `"sql"` achieves accuracy **0.33**, whereas the improved `RuleBasedRouter` achieves accuracy **1.0** on the same examples. This result is printed by `python DSPy/optimize_router.py`.  
- **Optional DSPy optimizer (MIPROv2):** `optimize_router.py` also contains an LM‑based router plus a `MIPROv2` configuration that can be enabled when a local Phi‑3.5 model is exposed via Ollama (using `OLLAMA_URL` and `ollama_chat/phi3.5:3.8b-mini-instruct-q4_K_M`), illustrating how the router could be optimized automatically with DSPy on a local model. [attached_file:1][web:52]  

## Trade‑offs and assumptions

- **Cost of goods approximation:** The Northwind schema used here does not expose product‑level cost, so gross margin is approximated as `margin ≈ 0.3 * UnitPrice * Quantity * (1 - Discount)`, i.e. `CostOfGoods ≈ 0.7 * UnitPrice`, as allowed by the assignment. This approximation is used in the `hybrid_best_customer_margin_1997` SQL query. [attached_file:1]  
- **Empty‑result handling:** If a date range or filter returns no matching rows (for example in some 1997 windows in the provided SQLite file), the synthesizer returns typed defaults instead of `null`, such as `{category: "Unknown", quantity: 0}` or `{customer: "Unknown", margin: 0.0}`, while still respecting the required output shapes. [attached_file:1]  
- **Local‑only and CPU‑friendly:** The main agent uses deterministic DSPy modules (router, NL→SQL, synthesizer) and a simple TF‑IDF retriever, with no external network calls at inference time. The optional MIPROv2 optimization is configured to run only when a local LM endpoint is available; on Colab CPU, the program runs without loading any large model. [attached_file:1][web:52]  
