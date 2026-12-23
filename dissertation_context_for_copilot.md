# BITS Pilani WILP M.Tech (AI/ML) Dissertation — Full Context & Chat Export for GitHub Copilot

> **Purpose of this file:** Complete handoff context from planning through active implementation so GitHub Copilot can continue building the project immediately with zero lost context.

---

## 1. Project & Student Metadata

- **Student Name:** Kondaveeti Varun
- **BITS ID:** `2024AC05307`
- **Course:** `S1-26_AIMLCZG628T` — Dissertation
- **Program:** M.Tech in Artificial Intelligence and Machine Learning (WILP, BITS Pilani)
- **Organization:** Verizon Data Services India Pvt. Ltd., Hyderabad
- **Role:** Senior Software Developer (in-store retail e-commerce applications)
- **Supervisor:** Sunanda Asam (Sr Mgr - Software Development)
- **Additional Examiner:** Shashi Komarolu (Dist Engr - Software Development)
- **Chosen Dissertation Title (Project 3):**
  > **GRAPH-CONSTRAINED RETRIEVAL-AUGMENTED GENERATION (GRAPH-RAG) WITH FINE-TUNED SMALL LANGUAGE MODELS FOR CUSTOMER VALUE AND RETENTION**
- **Data / NDA Rule:** Strictly **no proprietary Verizon internal code, promo databases, or customer PII**. All data is sourced from public carrier disclosures, public OEM MSRPs, FCC Broadband Facts labels, and programmatic synthetic generation.

---

## 2. Official Timeline (NSP 2 S1-26 Dissertation Calendar)

- **Semester Start:** 24th October 2026
- **Semester End:** 5th March 2027

| Phase | Dates | Key Milestones | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1: Topic Finalization & Proposal** | 24 Oct 2026 – 07 Nov 2026 | Problem formulation, literature survey, Abstract/Outline report submission (`2024AC05307.pdf`) | **Completed** |
| **Phase 2: Abstract Viva & Graph Schema Design** | 08 Nov 2026 – 04 Dec 2026 | Outline Viva (20 Nov – 4 Dec), 5-slide & 10-slide decks, Neo4j local setup & seed script | **Completed** |
| **Phase 3: Baseline Vector RAG & Mid-Sem Report** | 05 Dec 2026 – 25 Dec 2026 | Expand Neo4j graph, index policies in Qdrant, Baseline Dense Vector RAG, dataset generator, plagiarism check (13 Dec), **Mid-Semester Report (18–25 Dec)** | **In Progress (Current)** |
| **Phase 4: Mid-Sem Viva & QLoRA Fine-Tuning** | 26 Dec 2026 – 21 Jan 2027 | Mid-Sem Viva (7–21 Jan), dual-task 4-bit QLoRA fine-tuning on Kaggle T4, Hybrid RRF retriever | Upcoming |
| **Phase 5: Constrained Decoding, Benchmarking & Thesis** | 22 Jan 2027 – 07 Feb 2027 | Outlines JSON decoding, 500-sample 4-way ablations, plagiarism check (26 Jan), **Final Dissertation Report (31 Jan – 7 Feb)** | Upcoming |
| **Phase 6: Final Viva Preparation & Defense** | 08 Feb 2027 – 05 Mar 2027 | Final Viva slot selection (12–15 Feb), Streamlit UI demo, **Final Viva Defense (20 Feb – 5 Mar)** | Upcoming |

---

## 3. Existing Project Files & Current State

The following starter files have already been generated and verified locally:

1. **`docker-compose.yml`** — Starts local Neo4j `5.26.0` (`bolt://localhost:7687`, browser `http://localhost:7474`, auth `neo4j` / `RetailPass123!`, APOC plugin enabled) and Qdrant (`localhost:6333`).
2. **`seed_neo4j.cypher` / `seed_neo4j_expanded.txt`** — Expanded Neo4j seed script containing:
   - **6 uniqueness constraints** & 2 indexes
   - **3 `RatePlan` nodes:** `Unlimited Welcome`, `Unlimited Plus`, `Unlimited Ultimate` (1-, 2-, 3-, and 4-line AutoPay pricing)
   - **16 `Device` nodes:** Public MSRPs & 36-month DPA installments across Apple (`iPhone 14`–`iPhone 16 Pro Max`), Samsung (`Galaxy S24 FE`–`S25 Ultra`, `Z Fold6`, `Z Flip6`), and Google (`Pixel 8a`–`Pixel 9 Pro XL`)
   - **6 `TradeInTier` nodes:** 12 eligible trade-in models across `Good`, `Cracked`, and `BatteryDamage` conditions
   - **8 `Promotion` nodes & 4 `Perk` nodes:** Flagship trade-in credits, no-trade-in Pixel promo, loyalty upgrades, BOGO, switcher credits with `[:STACKABLE_WITH]` and `[:MUTUALLY_EXCLUSIVE_WITH]` edges
   - **6 `PolicyClause` nodes:** Early payoff reversal, battery damage rule, 60-day active rule, 30-day return/restocking fee, AutoPay requirement, `$35` activation fee
3. **`generate_oracle_dataset.py`** — Connects to `bolt://localhost:7687`, runs deterministic 36-month TCO Cypher queries across combinations of `(target_device, trade_in_model, device_condition, tx_type, line_count)`, tags difficulty buckets (`SingleHop_Lookup`, `MultiHop_TCO_TradeOff`, `Adversarial_Policy_Trap`), and writes `oracle_scenarios.jsonl`.
   - *Pending update:* Currently loops over the original 4 devices / 5 trade-in models / `[1, 4]` lines. Update it to loop over all 16 devices, 12 trade-in models, and `[1, 2, 3, 4]` lines (or query them dynamically from Neo4j).
4. **`verbalize_dataset.py`** — Splits `oracle_scenarios.jsonl` 80/20 (Train/Test) before verbalization, calls the Gemini API with `gemini-3.5-flash-lite` by default (configurable with `GEMMA_MODEL`) to generate realistic store-associate queries and grounded Customer-First explanations, applies a numeric guardrail checking dollar figures against the Neo4j oracle, and writes dual-task chat JSONL files (`qlora_train.jsonl` and `qlora_test.jsonl`).

**Confirmed Local Status:**
- Neo4j 5.26 is installed and running on `localhost:7474` / `bolt://localhost:7687`.
- Initial `seed_neo4j.cypher` was loaded and visually verified (connected main cluster + disconnected `TIER2_BATTERY` -> `CLAUSE_BATTERY_DAMAGE` pair).
- Expanded `seed_neo4j_expanded.txt` is ready to be loaded.

---

## 4. Architecture & Technical Specification

### End-to-End Pipeline

**Offline / Training Pipeline (Local + Kaggle T4 GPUs):**
1. Public Seed Corpus (`myPlan` brochures, OEM MSRPs, FCC Broadband Facts base labels, legal trade-in disclosures)
2. Programmatic Oracle (`generate_oracle_dataset.py` + Neo4j computes exact 36-month Net TCO; 3,000 train / 500 test target)
3. Teacher Verbalization (`verbalize_dataset.py` via Gemini API + regex math validation)
4. Dual-Task QLoRA Fine-Tuning (Unsloth + TRL `SFTTrainer` on Kaggle T4 -> export 4-bit `Q4_K_M` GGUF)

**Online / In-Store Inference Pipeline (Local Docker + Ollama):**
1. Store Associate UI (Streamlit terminal accepting natural-language customer scenario)
2. **Task A — SLM via Ollama:** Converts natural-language query into read-only Cypher query + parameters
3. **Parallel Hybrid Retrieval:**
   - **Neo4j Property Graph:** Executes deterministic Cypher for 36-month TCO & promo stackability/exclusions
   - **Qdrant Vector Store:** Dense search (`BAAI/bge-large-en-v1.5`, 1024-d) for top-K legal `PolicyClause` chunks
4. **Hybrid RRF Fusion:** Reciprocal Rank Fusion:
   `Score_RRF(d) = alpha / (k + r_vec(d)) + (1 - alpha) / (k + r_graph(d))`
5. **Task B — SLM via Ollama + Outlines:** Grammar-constrained JSON output recommending the lowest 36-month TCO plan, flagging unprofitable step-ups, and citing governing policy clauses

### Core Customer-First TCO Formula
```
Net 36m TCO = ((MonthlyPlan - AutoPay) * 36) + (DeviceRetail - AppliedTradeInCredit)
```
*Key Example:* Stepping up by `$15/month` costs `$540` over 36 months. If the higher plan only unlocks `$400` extra trade-in credit, stepping up costs the customer `$140` more—the graph surfaces this deterministically.

### QLoRA Fine-Tuning Hyperparameters
- **Base Models:** `Llama-3.2-3B-Instruct` / `Qwen2.5-7B-Instruct`
- **Quantization:** `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`
- **LoRA Config:** `r=32`, `lora_alpha=64`, `use_rslora=True`
- **Target Modules:** `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
- **Loss Masking:** `DataCollatorForCompletionOnlyLM` (`<|im_start|>assistant\n` for Qwen2.5 or `<|start_header_id|>assistant<|end_header_id|>\n\n` for Llama-3.2)
- **Optimizer & Schedule:** `paged_adamw_8bit`, `lr=2e-4`, cosine decay, `warmup_ratio=0.05`, `max_seq_length=2048`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `gradient_checkpointing="unsloth"`
- **Hardware:** Kaggle free tier (30 hrs/week, dual NVIDIA T4 16GB GPUs)

### Technology Stack
- **Graph DB:** Neo4j 5.26 + APOC (`neo4j`, `neo4j-graphrag`)
- **Vector DB:** Qdrant (`qdrant-client`)
- **Orchestration & Embeddings:** LlamaIndex (`PropertyGraphIndex`), `BAAI/bge-large-en-v1.5`, `bge-reranker-large`
- **Fine-Tuning:** Unsloth, PyTorch, Hugging Face `transformers`, `trl`, `peft`, `bitsandbytes`
- **Constrained Decoding & Serving:** Outlines, Ollama (local GGUF `Q4_K_M`)
- **Evaluation & UI:** RAGAS, `datasets` (`netop/TeleQnA`), `tenacity`, Streamlit

---

## 5. Evaluation Metrics & Ablation Table

### Model & Graph-RAG Pipeline Metrics
- **Cypher Execution Accuracy (%):** Valid read-only Cypher syntax and exact record-set match against Neo4j oracle (`>90%` target)
- **RAGAS Faithfulness & Context Recall:** Grounding against retrieved subgraphs/clauses (`>0.94` target)
- **Schema Conformance Rate (%):** Outlines grammar-constrained JSON pass rate (`100%` target)
- **P95 Latency & TTFT (ms):** Live store-terminal speed (`<950 ms` target)
- **Domain Retention (`TeleQnA`):** Zero-shot check before vs. after fine-tuning to detect catastrophic forgetting

### Promo Completion & Customer-Value Metrics
- **36-Month TCO Math Accuracy (%):** Exact match on net monthly bill and 36-month total (`>92%` target vs. `~62%` in Dense RAG)
- **Customer-First Plan Ranking Accuracy (%):** Recommending lowest-TCO plan & flagging unprofitable step-ups (`>92%` target)
- **Promo Stackability & Exclusion F1-Score:** Detecting `[:MUTUALLY_EXCLUSIVE_WITH]` conflicts (`>0.90` target)
- **Eligibility & Policy Trap Detection (%):** Catching 60-day active rule, battery damage disqualification, early DPA payoff forfeiture (`>95%` target)
- **Policy Citation Completeness (%):** Every recommended promo cites its governing `PolicyClause` node

### 4-Way Comparative Ablation Plan (500-Sample Stratified Test Set)
| Configuration | Cypher Exec Acc | Faithfulness (RAGAS) | TCO Math Acc | P95 Latency |
| :--- | :--- | :--- | :--- | :--- |
| Baseline 1: Zero-Shot SLM (`Llama-3.2-3B`) | N/A | ~0.45 | ~35% | ~450 ms |
| Baseline 2: Dense Vector RAG (Qdrant + SLM) | N/A | ~0.72 | ~62% | ~850 ms |
| Baseline 3: Un-tuned Graph-RAG | ~58% | ~0.84 | ~76% | ~1,300 ms |
| **Proposed: QLoRA SLM + Hybrid Graph-RAG + Outlines** | **>90% Target** | **>0.94 Target** | **>92% Target** | **~950 ms** |

---

## 6. Key Literature References

1. P. Lewis et al., *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,"* NeurIPS, vol. 33, pp. 9459–9474, 2020.
2. D. Edge et al., *"From Local to Global: A Graph RAG Approach to Query-Focused Summarization,"* arXiv:2404.16130, 2024.
3. A.-L. Bornea et al., *"Telco-RAG: Navigating the Challenges of Retrieval-Augmented Language Models for Telecommunications,"* IEEE GLOBECOM, 2024 (arXiv:2404.15939).
4. T. Dettmers et al., *"QLoRA: Efficient Finetuning of Quantized LLMs,"* NeurIPS, vol. 36, 2023 (arXiv:2305.14314).
5. E. J. Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models,"* ICLR, 2022.
6. A. Maatouk et al., *"TeleQnA: A Benchmark Dataset to Assess Large Language Models Telecommunications Knowledge,"* arXiv:2310.15051, 2023.
7. S. Es et al., *"RAGAS: Automated Evaluation of Retrieval Augmented Generation,"* EACL System Demonstrations, pp. 150–158, 2024.
8. B. T. Willard & R. Louf, *"Efficient Guided Generation for Large Language Models,"* arXiv:2307.09702, 2023.

---

## 7. Chronological Summary of Prior Chat Decisions

1. **Topic Selection:** Evaluated 5 M.Tech AI/ML dissertation options tailored to Verizon in-store retail e-commerce:
   - Project 1: Edge-Quantized Multimodal Transformer for Device Defect Detection (~130 hrs)
   - Project 2: Heterogeneous GNNs for Next-Best Bundle Recommendation (~150 hrs)
   - **Project 3 (CHOSEN):** Graph-Constrained RAG with Fine-Tuned SLMs (~135 hrs)
   - Project 4: Contextual Bandits with Counterfactual Policy Evaluation (~130 hrs)
   - Project 5: Self-Supervised Temporal Graph Anomaly Detection for POS Fraud (~160 hrs)
2. **Title Refinement:** Iterated to appeal to both customer advocacy and Verizon business stakeholders (churn reduction / recurring revenue): *"...for Customer Value and Retention"*.
3. **Abstract & Outline Submitted:** Finalized `2024AC05307.pdf` (all 9 pages, fixed ToC page numbers, course code `S1-26_AIMLCZG628T`, verified Supervisor/Examiner details and signatures).
4. **Outline Viva Decks Created:**
   - 10-slide expanded deck + later added End-to-End Architecture Diagram & Evaluation Metrics slide (now 12 slides)
   - 5-slide condensed deck labeled strictly around Objectives & Scope, Methodology Adopted, Progress & Key Findings, Future Work + later added Architecture Diagram & Evaluation Metrics slide (now 7 slides)
   - 10-minute talk track with examiner Q&A prep created.
5. **Local Environment Setup:** Installed Neo4j 5.26 + APOC via Docker, loaded initial `seed_neo4j.cypher`, and verified the connected graph visually in `localhost:7474`.
6. **Data Sourcing Clarification:** Confirmed FCC Broadband Consumer Labels (`verizon.com/broadband-facts/consumer/`) provide base plan fees/allowances but **do not** include device MSRPs or promotional offers; combined FCC base plans with public OEM/carrier disclosures.
7. **Key Risks Identified:** Teacher LLM arithmetic hallucinations, SLM Cypher relationship hallucinations, Kaggle T4 VRAM/OOM limits, loss-masking chat-template mismatch, catastrophic forgetting, RAGAS API judge rate limits, and tight Dec–Jan timeline.
8. **AI Coding Tool Selection:** Reviewed 2026 pricing; recommended GitHub Copilot Free (or GitHub Education via `@wilp.bits-pilani.ac.in`), Cursor Start (`₹649/mo`), or GitHub Copilot Pro (`$10/mo`).
9. **Expanded Seed Graph Created:** Wrote `seed_neo4j_expanded.txt` with 16 devices, 12 trade-in models, 8 promotions, 4 perks, and 6 policy clauses.

---

## 8. Immediate Next Tasks for GitHub Copilot

When continuing from this document, please execute/implement in order:

1. **Load expanded graph:** Load `seed_neo4j_expanded.txt` into the running Neo4j container (`neo4j-retail-graphrag`).
2. **Upgrade `generate_oracle_dataset.py`:** Query all `Device` models, `TradeInTier` eligible models, and `line_counts = [1, 2, 3, 4]` dynamically from Neo4j to generate `oracle_scenarios.jsonl` (~1,750+ scenarios, yielding ~3,000 train / ~500 test dual-task pairs). Add unit-test assertions for battery damage (`$0`) and `[:MUTUALLY_EXCLUSIVE_WITH]` traps.
3. **Run `verbalize_dataset.py`:** Generate `qlora_train.jsonl` and `qlora_test.jsonl` using `GEMINI_API_KEY`.
4. **Build Qdrant Policy Indexer (`index_qdrant_policies.py`):** Pull all `PolicyClause` nodes (plus expanded public policy paragraphs), embed with `BAAI/bge-large-en-v1.5` (1024-d cosine), and store in local Qdrant (`localhost:6333`).
5. **Build Baseline Dense Vector RAG (`baseline_vector_rag.py`):** Connect Qdrant + local Ollama (`llama3.2:3b`) to generate Mid-Semester baseline metrics on the test split.
6. **Build Kaggle QLoRA Training Notebook (`train_qlora_kaggle.ipynb`):** Unsloth + TRL `SFTTrainer` with completion-only loss masking, W&B/TensorBoard loss plots, TeleQnA retention check, and GGUF export.
7. **Build Hybrid Graph-RAG + RRF + Outlines Inference & Streamlit UI (`app.py`):** Full interactive store-associate terminal with side-by-side 36-month TCO comparison.
