"""Generate stratified, oracle-grounded QLoRA chat samples with Gemini.

Install dependencies with ``pip install -r requirements.txt``. The script
loads ``GEMINI_API_KEY`` from this folder's ``.env`` or the process environment.
The default model is ``gemini-3.5-flash-lite``; ``GEMMA_MODEL`` can override it.
It processes at most 10 scenarios per invocation by default and resumes from
per-split progress checkpoints and the original train/test batch selection.
"""

import argparse
import hashlib
import json
import os
import random
import re
import tempfile
import time
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from google import genai
from dotenv import load_dotenv

MODEL_NAME = "gemini-3.5-flash-lite"
LEGACY_DEFAULT_MODEL_NAME = "gemma-4-31b-it"
SUPPORTED_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
)
BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
INPUT_FILE = BASE_DIR / "oracle_scenarios.jsonl"
TRAIN_OUT = BASE_DIR / "qlora_train.jsonl"
TEST_OUT = BASE_DIR / "qlora_test.jsonl"
SPLIT_SEED = 42
TRAIN_FRACTION = 0.8
DEFAULT_MAX_SCENARIOS = 10
CHECKPOINT_VERSION = 1
BATCH_PLAN_VERSION = 1
BATCH_PLAN_PATH = BASE_DIR / "verbalize_batch.progress.json"
API_MAX_RETRIES = 2
API_RETRY_BACKOFF_SECONDS = 2
API_RATE_LIMIT_BACKOFF_SECONDS = 20
API_REQUEST_INTERVAL_SECONDS = 8

SCHEMA_HEADER = """Nodes: RatePlan(plan_id, name, monthly_price_1_line, monthly_price_2_lines, monthly_price_3_lines, monthly_price_4_lines, autopay_discount, hotspot_gb, priority_data, source_url), Device(sku, model_name, retail_price), TradeInTier(tier_id, eligible_models, condition, market_value), Promotion(promo_id, name, max_credit_usd, term_months, customer_type), PolicyClause(clause_id, section, rule_text, source_url)
Edges: (:Promotion)-[:REQUIRES_PLAN {min_lines}]->(:RatePlan), (:Promotion)-[:APPLIES_TO_DEVICE]->(:Device), (:Promotion)-[:REQUIRES_TRADE_IN {promo_credit_usd}]->(:TradeInTier), (:Promotion)-[:STACKABLE_WITH]->(:Promotion), (:Promotion)-[:MUTUALLY_EXCLUSIVE_WITH]->(:Promotion), (:Promotion|:TradeInTier|:RatePlan)-[:GOVERNED_BY]->(:PolicyClause)"""

SYSTEM_PROMPT_TASK_A = (
    "You are a telecom retail Graph-RAG query translator. Given the Neo4j schema and a store "
    "associate's question, output a JSON object with `cypher` (read-only) and `params`."
)

SYSTEM_PROMPT_TASK_B = (
    "You are a customer-first telecom retail advisor. Using ONLY the retrieved Neo4j 36-month TCO "
    "table and policy clauses, recommend the plan with the lowest 36-month Net TCO, warn against "
    "unprofitable plan step-ups, and cite any applicable policy rules."
)

REQUIRED_SCENARIO_FIELDS = {
    "scenario_id",
    "bucket",
    "input_params",
    "gold_cypher",
    "oracle_tco_table",
    "customer_first_best_plan",
    "lowest_36m_tco_usd",
}
MONEY_FIELDS = (
    "monthly_plan_net",
    "monthly_device_net",
    "applied_credit",
    "total_36m_tco",
)
MONEY_PATTERN = re.compile(
    r"(?<![\w.])(-\s*)?\$\s*((?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.(\d+))?"
)
TEACHER_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "associate_query": {"type": "STRING"},
        "grounded_answer": {"type": "STRING"},
    },
    "required": ["associate_query", "grounded_answer"],
    "propertyOrdering": ["associate_query", "grounded_answer"],
}


class TeacherOutputError(ValueError):
    """A Gemini response that cannot be used as a training example."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def get_model_name() -> str:
    model_name = os.environ.get("GEMMA_MODEL", MODEL_NAME).strip()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            "GEMMA_MODEL must be one of: " + ", ".join(SUPPORTED_MODELS)
        )
    return model_name


def decimal_value(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("not_numeric")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("not_numeric") from None
    if not result.is_finite():
        raise ValueError("not_finite")
    return result


def validate_oracle_scenario(scenario: Any) -> str | None:
    if not isinstance(scenario, dict):
        return "invalid_scenario_shape"
    if not REQUIRED_SCENARIO_FIELDS.issubset(scenario):
        return "missing_scenario_fields"
    if not isinstance(scenario["scenario_id"], str) or not scenario["scenario_id"].strip():
        return "missing_scenario_id"
    if not isinstance(scenario["bucket"], str) or not scenario["bucket"].strip():
        return "missing_difficulty_bucket"
    if not isinstance(scenario["input_params"], dict) or not isinstance(scenario["gold_cypher"], str):
        return "invalid_oracle_input"

    table = scenario["oracle_tco_table"]
    if not isinstance(table, list) or not table:
        return "empty_oracle_table"

    totals: list[tuple[Decimal, str]] = []
    for row in table:
        if not isinstance(row, dict):
            return "invalid_oracle_row"
        if not isinstance(row.get("plan_name"), str) or not row["plan_name"]:
            return "missing_plan_name"
        try:
            for field in MONEY_FIELDS:
                decimal_value(row[field])
            totals.append((decimal_value(row["total_36m_tco"]), row["plan_name"]))
        except (KeyError, ValueError):
            return "invalid_oracle_amount"

    expected_total, expected_plan = min(totals, key=lambda item: item[0])
    try:
        actual_total = decimal_value(scenario["lowest_36m_tco_usd"])
    except ValueError:
        return "invalid_best_tco"
    if actual_total != expected_total or scenario["customer_first_best_plan"] != expected_plan:
        return "oracle_best_option_mismatch"
    return None


def load_oracle_scenarios(path: Path) -> tuple[list[dict[str, Any]], Counter[str]]:
    scenarios: list[dict[str, Any]] = []
    rejections: Counter[str] = Counter()
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                scenario = json.loads(line)
            except json.JSONDecodeError:
                rejections["invalid_jsonl"] += 1
                print(f"Rejected oracle line {line_number}: invalid_jsonl")
                continue
            reason = validate_oracle_scenario(scenario)
            if reason is None and scenario["scenario_id"] in seen_ids:
                reason = "duplicate_scenario_id"
            if reason:
                rejections[reason] += 1
                print(f"Rejected oracle line {line_number}: {reason}")
                continue
            seen_ids.add(scenario["scenario_id"])
            scenarios.append(scenario)
    return scenarios, rejections


def stratified_split(
    scenarios: list[dict[str, Any]],
    train_fraction: float = TRAIN_FRACTION,
    seed: int = SPLIT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    rng = random.Random(seed)
    train_ids: set[str] = set()
    test_ids: set[str] = set()
    buckets: dict[str, list[dict[str, Any]]] = {}
    for scenario in scenarios:
        buckets.setdefault(scenario["bucket"], []).append(scenario)

    for bucket in sorted(buckets):
        members = sorted(buckets[bucket], key=lambda row: row["scenario_id"])
        rng.shuffle(members)
        if len(members) == 1:
            train_count = 1
        else:
            train_count = min(len(members) - 1, max(1, int(len(members) * train_fraction)))
        train_ids.update(row["scenario_id"] for row in members[:train_count])
        test_ids.update(row["scenario_id"] for row in members[train_count:])

    return (
        [row for row in scenarios if row["scenario_id"] in train_ids],
        [row for row in scenarios if row["scenario_id"] in test_ids],
    )


def stratified_subset(
    scenarios: list[dict[str, Any]], limit: int, seed: int
) -> list[dict[str, Any]]:
    if limit < 0:
        raise ValueError("limit cannot be negative")
    if limit == 0 or limit >= len(scenarios):
        return list(scenarios)
    buckets: dict[str, list[dict[str, Any]]] = {}
    for scenario in scenarios:
        buckets.setdefault(scenario["bucket"], []).append(scenario)

    quotas = {
        bucket: int(limit * len(members) / len(scenarios))
        for bucket, members in buckets.items()
    }
    remaining = limit - sum(quotas.values())
    remainder_order = sorted(
        buckets,
        key=lambda bucket: (
            -(limit * len(buckets[bucket]) / len(scenarios) - quotas[bucket]),
            bucket,
        ),
    )
    for bucket in remainder_order:
        if remaining == 0:
            break
        if quotas[bucket] < len(buckets[bucket]):
            quotas[bucket] += 1
            remaining -= 1

    rng = random.Random(seed)
    selected_ids: set[str] = set()
    for bucket in sorted(buckets):
        members = sorted(buckets[bucket], key=lambda row: row["scenario_id"])
        rng.shuffle(members)
        selected_ids.update(row["scenario_id"] for row in members[:quotas[bucket]])
    return [row for row in scenarios if row["scenario_id"] in selected_ids]


def limit_splits(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    max_scenarios: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if max_scenarios < 0:
        raise ValueError("max_scenarios cannot be negative")
    if max_scenarios == 0 or max_scenarios >= len(train) + len(test):
        return train, test
    train_limit = min(len(train), max(1, int(max_scenarios * TRAIN_FRACTION)))
    test_limit = min(len(test), max_scenarios - train_limit)
    if max_scenarios > 1 and test and test_limit == 0:
        train_limit -= 1
        test_limit = 1
    limited_train = stratified_subset(train, train_limit, SPLIT_SEED + 1)
    limited_test = stratified_subset(test, test_limit, SPLIT_SEED + 2)
    return limited_train, limited_test


def create_batch_plan(
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    max_scenarios: int,
    fingerprint: str,
    model_name: str,
) -> dict[str, Any]:
    selected_train, selected_test = limit_splits(train, test, max_scenarios)
    return {
        "version": BATCH_PLAN_VERSION,
        "status": "active",
        "dataset_fingerprint": fingerprint,
        "model_name": model_name,
        "max_scenarios": max_scenarios,
        "train_scenario_ids": [row["scenario_id"] for row in selected_train],
        "test_scenario_ids": [row["scenario_id"] for row in selected_test],
    }


def save_batch_plan(path: Path, plan: dict[str, Any]) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".partial",
        delete=False,
    ) as temporary:
        temporary.write(json.dumps(plan, ensure_ascii=False) + "\n")
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def load_batch_plan(
    path: Path,
    train: list[dict[str, Any]],
    test: list[dict[str, Any]],
    fingerprint: str,
    model_name: str,
    max_scenarios: int,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Batch plan {path.name} is invalid JSON.") from error
    if not isinstance(plan, dict) or plan.get("version") != BATCH_PLAN_VERSION:
        raise RuntimeError(f"Batch plan {path.name} has an unsupported format.")
    if plan.get("status") == "complete":
        return None
    if plan.get("status") != "active":
        raise RuntimeError(f"Batch plan {path.name} has an invalid status.")
    if plan.get("dataset_fingerprint") != fingerprint:
        raise RuntimeError(
            f"Active batch plan {path.name} belongs to a different oracle dataset."
        )
    if plan.get("model_name") != model_name:
        raise RuntimeError(
            f"Active batch plan {path.name} uses {plan.get('model_name')}; "
            f"resume with {plan.get('model_name')} or finish that batch first."
        )
    if plan.get("max_scenarios") != max_scenarios:
        raise RuntimeError(
            f"Active batch plan {path.name} was created with --max-scenarios "
            f"{plan.get('max_scenarios')}; resume with the same value."
        )

    train_ids = plan.get("train_scenario_ids")
    test_ids = plan.get("test_scenario_ids")
    if (
        not isinstance(train_ids, list)
        or not all(isinstance(value, str) for value in train_ids)
        or len(train_ids) != len(set(train_ids))
        or not isinstance(test_ids, list)
        or not all(isinstance(value, str) for value in test_ids)
        or len(test_ids) != len(set(test_ids))
        or set(train_ids) & set(test_ids)
        or not set(train_ids) <= {row["scenario_id"] for row in train}
        or not set(test_ids) <= {row["scenario_id"] for row in test}
    ):
        raise RuntimeError(f"Batch plan {path.name} has invalid scenario IDs.")
    return plan


def batch_scenarios(
    scenarios: list[dict[str, Any]], scenario_ids: list[str]
) -> list[dict[str, Any]]:
    scenarios_by_id = {row["scenario_id"]: row for row in scenarios}
    if not set(scenario_ids) <= scenarios_by_id.keys():
        raise RuntimeError("Batch plan refers to scenarios outside the current split.")
    return [scenarios_by_id[scenario_id] for scenario_id in scenario_ids]


def complete_batch_plan(path: Path, plan: dict[str, Any]) -> None:
    completed_plan = dict(plan)
    completed_plan["status"] = "complete"
    save_batch_plan(path, completed_plan)


def dataset_fingerprint(scenarios: list[dict[str, Any]]) -> str:
    canonical = json.dumps(scenarios, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def pending_scenarios(
    scenarios: list[dict[str, Any]], completed_ids: set[str]
) -> list[dict[str, Any]]:
    return [row for row in scenarios if row["scenario_id"] not in completed_ids]


def extract_money_amounts(text: str) -> set[Decimal]:
    amounts: set[Decimal] = set()
    for match in MONEY_PATTERN.finditer(text):
        sign, whole, fraction = match.groups()
        amount = Decimal(whole.replace(",", "") + (("." + fraction) if fraction else ""))
        amounts.add(-amount if sign else amount)
    return amounts


def allowed_oracle_amounts(scenario: dict[str, Any]) -> set[Decimal]:
    allowed: set[Decimal] = {decimal_value(scenario["lowest_36m_tco_usd"])}
    rows = scenario["oracle_tco_table"]
    for row in rows:
        allowed.update(decimal_value(row[field]) for field in MONEY_FIELDS)
        for field in ("matched_promo", "policy_warnings"):
            value = row.get(field)
            if isinstance(value, str):
                allowed.update(extract_money_amounts(value))
            elif isinstance(value, list):
                for warning in value:
                    if isinstance(warning, str):
                        allowed.update(extract_money_amounts(warning))
    for index, row_a in enumerate(rows):
        for row_b in rows[index + 1 :]:
            monthly_delta = abs(
                decimal_value(row_a["monthly_plan_net"])
                - decimal_value(row_b["monthly_plan_net"])
            )
            credit_delta = abs(
                decimal_value(row_a["applied_credit"])
                - decimal_value(row_b["applied_credit"])
            )
            tco_delta = abs(
                decimal_value(row_a["total_36m_tco"])
                - decimal_value(row_b["total_36m_tco"])
            )
            allowed.update(
                {
                    monthly_delta,
                    monthly_delta * 36,
                    credit_delta,
                    tco_delta,
                }
            )
    return allowed


def numeric_guardrail_reason(answer: str, scenario: dict[str, Any]) -> str | None:
    answer_amounts = extract_money_amounts(answer)
    best_tco = decimal_value(scenario["lowest_36m_tco_usd"])
    if best_tco not in answer_amounts:
        return "missing_best_tco"
    if answer_amounts - allowed_oracle_amounts(scenario):
        return "numeric_amount_mismatch"
    return None


def passes_numeric_guardrail(answer: str, scenario: dict[str, Any]) -> bool:
    return numeric_guardrail_reason(answer, scenario) is None


def parse_teacher_output(value: Any) -> tuple[str, str]:
    if not isinstance(value, dict):
        raise TeacherOutputError("invalid_output_shape")
    query = value.get("associate_query")
    answer = value.get("grounded_answer")
    if not isinstance(query, str) or not query.strip():
        raise TeacherOutputError("missing_associate_query")
    if not isinstance(answer, str) or not answer.strip():
        raise TeacherOutputError("missing_grounded_answer")
    return query.strip(), answer.strip()


def parse_model_json(response_text: str) -> Any:
    text = response_text.strip()
    fenced_json = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced_json:
        text = fenced_json.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, character in enumerate(text):
            if character != "{":
                continue
            try:
                value, _ = decoder.raw_decode(text, index)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    raise TeacherOutputError("invalid_gemini_json") from None


def call_teacher_llm(client: Any, scenario: dict[str, Any]) -> dict[str, Any]:
    prompt = f"""
You are generating synthetic training data for an in-store telecom retail AI assistant.

Input Scenario Parameters:
{json.dumps(scenario["input_params"], indent=2)}

Verified Neo4j 36-Month TCO Oracle Table (GROUND TRUTH):
{json.dumps(scenario["oracle_tco_table"], indent=2)}

Customer-First Best Plan: {scenario["customer_first_best_plan"]}
Lowest 36-Month TCO: ${scenario["lowest_36m_tco_usd"]}

Tasks:
1. Write ONE realistic, natural-language question a Verizon store associate would ask for this customer scenario (vary phrasing, casual store shorthand, and detail).
2. Write ONE concise, transparent Customer-First recommendation addressed to a Verizon store associate (refer to "the customer", never "your phone") using ONLY the numbers in the Verified Neo4j table above, formatted as $X,XXX.XX. Explicitly state the 36-month TCO of the best option, compare applied_credit strictly using table values (do NOT claim a higher-cost plan has "extra" or "additional" credit unless its applied_credit is strictly higher than the best plan's), and include any policy_warnings from the table.

Return ONLY a JSON object with string values for "associate_query" and
"grounded_answer". Do not wrap it in Markdown or add text before or after it.
"""
    model_name = get_model_name()
    config: dict[str, Any] = {"temperature": 0.7}
    if model_name.startswith("gemini-"):
        config.update(
            {
                "response_mime_type": "application/json",
                "response_schema": TEACHER_RESPONSE_SCHEMA,
            }
        )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )
    response_text = getattr(response, "text", None)
    if not isinstance(response_text, str) or not response_text.strip():
        raise TeacherOutputError("empty_gemini_output")
    result = parse_model_json(response_text)
    if not isinstance(result, dict):
        raise TeacherOutputError("invalid_output_shape")
    return result


def is_rate_limit_error(error: Exception) -> bool:
    if api_status_code(error) == 429:
        return True
    error_label = f"{type(error).__name__} {getattr(error, 'code', '')}".lower()
    return any(
        marker in error_label
        for marker in (
            "resourceexhausted",
            "resource_exhausted",
            "rate limit",
            "ratelimit",
            "too many requests",
        )
    )


def api_status_code(error: Exception) -> int | None:
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(error, "code", None)
        if callable(status_code):
            status_code = status_code()
    try:
        return int(status_code)
    except (TypeError, ValueError):
        return None


def is_transient_api_error(error: Exception) -> bool:
    status_code = api_status_code(error)
    if status_code is not None:
        return status_code == 429 or 500 <= status_code <= 599
    error_label = f"{type(error).__name__} {getattr(error, 'code', '')}".lower()
    return any(
        marker in error_label
        for marker in (
            "resourceexhausted",
            "resource_exhausted",
            "servererror",
            "server error",
            "serviceunavailable",
            "service unavailable",
            "internalservererror",
            "deadlineexceeded",
            "unavailable",
        )
    )


def api_error_reason(error: Exception) -> str:
    if is_rate_limit_error(error):
        return "rate_limit_exhausted"
    status_code = api_status_code(error)
    if status_code == 404:
        return "model_not_found_or_unavailable:404"
    if status_code is not None and 500 <= status_code <= 599:
        return f"server_error:{status_code}"
    suffix = f":{status_code}" if status_code is not None else ""
    return f"api_error:{type(error).__name__}{suffix}"


class RequestPacer:
    def __init__(self, minimum_interval_seconds: float = API_REQUEST_INTERVAL_SECONDS):
        if minimum_interval_seconds <= 0:
            raise ValueError("minimum_interval_seconds must be positive")
        self.minimum_interval_seconds = minimum_interval_seconds
        self.next_request_at: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self.next_request_at is not None:
            delay = self.next_request_at - now
            if delay > 0:
                time.sleep(delay)
        self.next_request_at = time.monotonic() + self.minimum_interval_seconds


def call_teacher_llm_with_transient_error_retry(
    client: Any,
    scenario: dict[str, Any],
    request_pacer: RequestPacer | None = None,
) -> dict[str, Any]:
    for retry_number in range(API_MAX_RETRIES + 1):
        if request_pacer is not None:
            request_pacer.wait()
        try:
            return call_teacher_llm(client, scenario)
        except Exception as error:
            if not is_transient_api_error(error) or retry_number == API_MAX_RETRIES:
                raise
            backoff = (
                API_RATE_LIMIT_BACKOFF_SECONDS
                if is_rate_limit_error(error)
                else API_RETRY_BACKOFF_SECONDS
            )
            delay = backoff * (2**retry_number)
            print(
                f"Transient Gemini API error ({type(error).__name__}) for "
                f"{scenario['scenario_id']}; retry {retry_number + 1}/{API_MAX_RETRIES} "
                f"in {delay}s."
            )
            time.sleep(delay)
    raise RuntimeError("Transient API retry loop ended unexpectedly.")


def format_chat_sample(system_msg: str, user_msg: str, assistant_msg: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def validate_jsonl_output(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            validate_sample_line(line, path.name, line_number)
            count += 1
    return count


def validate_sample_line(line: str, file_name: str, line_number: int) -> None:
    try:
        sample = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"{file_name}:{line_number}: invalid JSON") from error
    messages = sample.get("messages") if isinstance(sample, dict) else None
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError(f"{file_name}:{line_number}: expected three chat messages")
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    if roles != ["system", "user", "assistant"] or any(
        not isinstance(message.get("content"), str) or not message["content"].strip()
        for message in messages
        if isinstance(message, dict)
    ):
        raise ValueError(f"{file_name}:{line_number}: invalid chat message structure")


def checkpoint_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".progress.json")


def save_checkpoint(
    output_path: Path,
    split_name: str,
    fingerprint: str,
    processed_ids: set[str],
    samples_written: int,
    model_name: str,
) -> None:
    state = {
        "version": CHECKPOINT_VERSION,
        "split": split_name,
        "dataset_fingerprint": fingerprint,
        "model_name": model_name,
        "processed_scenario_ids": sorted(processed_ids),
        "samples_written": samples_written,
    }
    state_path = checkpoint_path(output_path)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=state_path.parent,
        prefix=state_path.name + ".",
        suffix=".partial",
        delete=False,
    ) as temporary:
        temporary.write(json.dumps(state, ensure_ascii=False) + "\n")
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    temporary_path.replace(state_path)


def truncate_output(path: Path, expected_samples: int) -> None:
    if not path.exists():
        if expected_samples:
            raise RuntimeError(f"Checkpoint expects missing output file {path.name}.")
        path.touch()
        return
    with path.open("rb") as source:
        lines = []
        for line_number in range(1, expected_samples + 1):
            raw_line = source.readline()
            if not raw_line:
                raise RuntimeError(f"Checkpoint and {path.name} disagree; expected more saved samples.")
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as error:
                raise RuntimeError(f"Checkpointed content in {path.name} is not valid UTF-8.") from error
            validate_sample_line(line, path.name, line_number)
            lines.append(raw_line)
        has_uncommitted_tail = bool(source.read(1))
    if not has_uncommitted_tail:
        return
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".partial",
        delete=False,
    ) as temporary:
        temporary.writelines(lines)
        temporary.flush()
        os.fsync(temporary.fileno())
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def read_checkpoint(
    output_path: Path, split_name: str, fingerprint: str, model_name: str
) -> tuple[set[str], int] | None:
    state_path = checkpoint_path(output_path)
    if not state_path.exists():
        return None

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Progress checkpoint {state_path.name} is invalid JSON.") from error
    processed_values = state.get("processed_scenario_ids") if isinstance(state, dict) else None
    samples_written = state.get("samples_written") if isinstance(state, dict) else None
    if (
        not isinstance(state, dict)
        or state.get("version") != CHECKPOINT_VERSION
        or state.get("split") != split_name
        or state.get("dataset_fingerprint") != fingerprint
        or not isinstance(processed_values, list)
        or not all(isinstance(scenario_id, str) for scenario_id in processed_values)
        or not isinstance(samples_written, int)
        or samples_written != len(processed_values) * 2
    ):
        raise RuntimeError(
            f"Progress checkpoint {state_path.name} does not match the current dataset or split."
        )

    processed_ids = set(processed_values)
    checkpoint_model = state.get("model_name")
    if checkpoint_model is None:
        legacy_model = model_name if not processed_ids else LEGACY_DEFAULT_MODEL_NAME
        if legacy_model != model_name:
            raise RuntimeError(
                f"Progress checkpoint {state_path.name} contains samples from {legacy_model}; "
                f"the current model is {model_name}."
            )
        save_checkpoint(
            output_path, split_name, fingerprint, processed_ids, samples_written, model_name
        )
    elif checkpoint_model != model_name:
        if processed_ids:
            raise RuntimeError(
                f"Progress checkpoint {state_path.name} belongs to {checkpoint_model}; "
                f"the current model is {model_name}."
            )
        save_checkpoint(
            output_path, split_name, fingerprint, processed_ids, samples_written, model_name
        )
    return processed_ids, samples_written


def load_checkpoint(
    output_path: Path, split_name: str, fingerprint: str, model_name: str
) -> tuple[set[str], int]:
    checkpoint = read_checkpoint(output_path, split_name, fingerprint, model_name)
    if checkpoint is None:
        if output_path.exists() and output_path.stat().st_size:
            raise RuntimeError(
                f"{output_path.name} exists without a progress checkpoint. "
                "Move it aside before starting a new generated dataset."
            )
        processed_ids: set[str] = set()
        samples_written = 0
        save_checkpoint(
            output_path, split_name, fingerprint, processed_ids, samples_written, model_name
        )
        truncate_output(output_path, samples_written)
        return processed_ids, samples_written

    processed_ids, samples_written = checkpoint
    truncate_output(output_path, samples_written)
    return processed_ids, samples_written


def checkpointed_scenario_ids(
    output_path: Path, split_name: str, fingerprint: str, model_name: str
) -> set[str]:
    checkpoint = read_checkpoint(output_path, split_name, fingerprint, model_name)
    return checkpoint[0] if checkpoint else set()


def process_split(
    client: Any,
    split_name: str,
    scenarios: list[dict[str, Any]],
    output_path: Path,
    fingerprint: str | None = None,
    request_pacer: RequestPacer | None = None,
) -> tuple[int, bool]:
    rejections: Counter[str] = Counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = fingerprint or dataset_fingerprint(scenarios)
    model_name = get_model_name()
    processed_ids, sample_count = load_checkpoint(
        output_path, split_name, fingerprint, model_name
    )
    interrupted = False

    with output_path.open("a", encoding="utf-8") as out_file:
        for scenario in scenarios:
            scenario_id = scenario["scenario_id"]
            if scenario_id in processed_ids:
                continue
            try:
                generated = call_teacher_llm_with_transient_error_retry(
                    client, scenario, request_pacer
                )
            except TeacherOutputError as error:
                rejections[error.reason] += 1
                print(f"[{split_name}] Rejected {scenario_id}: {error.reason}")
                continue
            except Exception as error:
                reason = api_error_reason(error)
                rejections[reason] += 1
                print(f"[{split_name}] Stopped at {scenario_id}: {reason}; progress checkpoint saved.")
                interrupted = True
                break

            try:
                query, answer = parse_teacher_output(generated)
                reason = numeric_guardrail_reason(answer, scenario)
                if reason:
                    raise TeacherOutputError(reason)
            except TeacherOutputError as error:
                rejections[error.reason] += 1
                print(f"[{split_name}] Rejected {scenario_id}: {error.reason}")
                continue

            task_a_user = f"Schema:\n{SCHEMA_HEADER}\n\nAssociate Query: {query}"
            task_a_answer = json.dumps(
                {"cypher": scenario["gold_cypher"], "params": scenario["input_params"]},
                ensure_ascii=False,
            )
            task_b_user = (
                f"Associate Query: {query}\n\nRetrieved Neo4j 36-Month TCO Table:\n"
                f"{json.dumps(scenario['oracle_tco_table'], ensure_ascii=False)}"
            )
            records = (
                format_chat_sample(SYSTEM_PROMPT_TASK_A, task_a_user, task_a_answer),
                format_chat_sample(SYSTEM_PROMPT_TASK_B, task_b_user, answer),
            )
            out_file.write("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
            out_file.flush()
            os.fsync(out_file.fileno())
            processed_ids.add(scenario_id)
            sample_count += len(records)
            save_checkpoint(
                output_path,
                split_name,
                fingerprint,
                processed_ids,
                sample_count,
                model_name,
            )

    validated_count = validate_jsonl_output(output_path)
    if validated_count != sample_count:
        raise RuntimeError(f"{output_path.name} count does not match its saved checkpoint.")
    print(
        f"[{split_name}] {sample_count} samples saved in {output_path.name}; "
        f"{len(processed_ids)} scenarios checkpointed"
    )
    if rejections:
        print(f"[{split_name}] Rejection counts: {json.dumps(dict(sorted(rejections.items())))}")
    else:
        print(f"[{split_name}] Rejection counts: none")
    return sample_count, interrupted


def load_gemini_api_key(env_path: Path = ENV_FILE) -> str | None:
    load_dotenv(dotenv_path=env_path, override=False)
    api_key = os.environ.get("GEMINI_API_KEY")
    return api_key.strip() if api_key and api_key.strip() else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=SUPPORTED_MODELS,
        help="Model for this run; defaults to GEMMA_MODEL or gemini-3.5-flash-lite",
    )
    parser.add_argument(
        "--max-scenarios",
        type=int,
        default=DEFAULT_MAX_SCENARIOS,
        help=(
            "maximum scenarios in this batch; use 0 for all remaining scenarios. "
            "Resume an active batch with the same value (default: 10)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and show the bounded split without making Gemini API calls",
    )
    args = parser.parse_args(argv)
    if args.max_scenarios < 0:
        parser.error("--max-scenarios cannot be negative")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE.name} not found. Run generate_oracle_dataset.py first.")

    scenarios, oracle_rejections = load_oracle_scenarios(INPUT_FILE)
    print(f"Oracle validation: {len(scenarios)} valid scenarios")
    if oracle_rejections:
        print(f"Oracle rejection counts: {json.dumps(dict(sorted(oracle_rejections.items())))}")
    if not scenarios:
        raise ValueError("No valid oracle scenarios remain; Gemini was not called.")

    api_key = load_gemini_api_key()
    if args.model:
        os.environ["GEMMA_MODEL"] = args.model
    model_name = get_model_name()
    all_train_scenarios, all_test_scenarios = stratified_split(scenarios)
    full_fingerprint = dataset_fingerprint(scenarios)
    train_completed = checkpointed_scenario_ids(
        TRAIN_OUT, "TRAIN", full_fingerprint, model_name
    )
    test_completed = checkpointed_scenario_ids(
        TEST_OUT, "TEST", full_fingerprint, model_name
    )
    pending_train = pending_scenarios(all_train_scenarios, train_completed)
    pending_test = pending_scenarios(all_test_scenarios, test_completed)
    batch_plan = load_batch_plan(
        BATCH_PLAN_PATH,
        all_train_scenarios,
        all_test_scenarios,
        full_fingerprint,
        model_name,
        args.max_scenarios,
    )
    resuming_batch = batch_plan is not None
    if batch_plan is None:
        batch_plan = create_batch_plan(
            pending_train,
            pending_test,
            args.max_scenarios,
            full_fingerprint,
            model_name,
        )
    train_scenarios = pending_scenarios(
        batch_scenarios(all_train_scenarios, batch_plan["train_scenario_ids"]),
        train_completed,
    )
    test_scenarios = pending_scenarios(
        batch_scenarios(all_test_scenarios, batch_plan["test_scenario_ids"]),
        test_completed,
    )
    print(
        f"Stratified split (seed={SPLIT_SEED}, run limit={args.max_scenarios or 'all'}): "
        f"{len(train_scenarios)} train / {len(test_scenarios)} test scenarios "
        f"({len(train_completed) + len(test_completed)} already checkpointed)"
    )
    if resuming_batch:
        print("Resuming the saved batch selection.")
    print(f"Using model: {model_name}")
    if not api_key:
        print(
            "Skipping generation: GEMINI_API_KEY is unset in the environment and .env."
        )
        return
    if args.dry_run:
        print(f"API key is configured; model={model_name}; dry run made no API calls.")
        return

    if not resuming_batch:
        save_batch_plan(BATCH_PLAN_PATH, batch_plan)
    client = genai.Client(api_key=api_key)
    request_pacer = RequestPacer()
    train_count, interrupted = process_split(
        client, "TRAIN", train_scenarios, TRAIN_OUT, full_fingerprint, request_pacer
    )
    if interrupted:
        print(f"Stopped after TRAIN interruption; resume with the same command when the API is available.")
        print(f"Validated {TRAIN_OUT.name}: {train_count} samples")
        return
    test_count, test_interrupted = process_split(
        client, "TEST", test_scenarios, TEST_OUT, full_fingerprint, request_pacer
    )
    if test_interrupted:
        print("Stopped after TEST interruption; resume with the same command when the API is available.")
        print(f"Validated {TEST_OUT.name}: {test_count} samples")
        return
    complete_batch_plan(BATCH_PLAN_PATH, batch_plan)
    print(f"Validated {TRAIN_OUT.name}: {train_count} samples")
    print(f"Validated {TEST_OUT.name}: {test_count} samples")


if __name__ == "__main__":
    main()
