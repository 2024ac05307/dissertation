"""
Programmatic Oracle Dataset Generator for Graph-RAG Dissertation
Connects to local Neo4j, samples combinatorial retail scenarios, computes
deterministic 36-month Total Cost of Ownership (TCO) tables, and exports
stratified JSONL records ready for Teacher LLM verbalization.
"""

import json
import itertools
from pathlib import Path
from neo4j import GraphDatabase

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "RetailPass123!"

# These offers require a second handset or port-in status, neither of which is a scenario input.
TCO_CYPHER = """
MATCH (d:Device {model_name: $target_device})
MATCH (p:RatePlan)
CALL (d) {
  OPTIONAL MATCH (t:TradeInTier)
  WHERE $trade_in_model IN t.eligible_models
    AND t.condition = $device_condition
  OPTIONAL MATCH (t)-[:GOVERNED_BY]->(tc:PolicyClause)
  RETURN collect(DISTINCT tc.rule_text) AS policy_warnings
}
CALL (d, p) {
  OPTIONAL MATCH (promo:Promotion)-[plan_req:REQUIRES_PLAN]->(p),
                 (promo)-[:APPLIES_TO_DEVICE]->(d)
  WHERE promo.customer_type IN [$tx_type, 'Both']
    AND $line_count >= COALESCE(plan_req.min_lines, 1)
    AND NOT promo.promo_id IN ['PROMO_BOGO_700', 'PROMO_SWITCHER_200']
  OPTIONAL MATCH (promo)-[rt:REQUIRES_TRADE_IN]->(trade_tier:TradeInTier)
  WHERE $trade_in_model IN trade_tier.eligible_models
    AND trade_tier.condition = $device_condition
  WITH promo, rt, trade_tier
  WHERE promo IS NOT NULL
    AND (
      NOT EXISTS { MATCH (promo)-[:REQUIRES_TRADE_IN]->() }
      OR trade_tier IS NOT NULL
    )
  WITH promo, rt,
       CASE
         WHEN rt IS NULL THEN COALESCE(promo.max_credit_usd, 0.0)
         ELSE COALESCE(rt.promo_credit_usd, 0.0)
       END AS raw_credit
  ORDER BY raw_credit DESC, promo.promo_id ASC
  RETURN head(collect({promo_name: promo.name, applied_credit: raw_credit})) AS selected_promo
}
WITH d, p, policy_warnings, selected_promo,
     CASE
       WHEN COALESCE(selected_promo.applied_credit, 0.0) > d.retail_price THEN d.retail_price
       ELSE COALESCE(selected_promo.applied_credit, 0.0)
     END AS applied_credit,
     CASE WHEN $line_count >= 4 THEN p.monthly_price_4_lines ELSE p.monthly_price_1_line END AS monthly_plan_net
RETURN p.name AS plan_name,
       monthly_plan_net AS monthly_plan_net,
       ROUND((d.retail_price - applied_credit) / 36.0, 2) AS monthly_device_net,
       applied_credit AS applied_credit,
       ROUND((monthly_plan_net * 36.0) + (d.retail_price - applied_credit), 2) AS total_36m_tco,
       selected_promo.promo_name AS matched_promo,
       policy_warnings AS policy_warnings
ORDER BY total_36m_tco ASC
"""


def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))

    target_devices = [
        "iPhone 16 Pro Max", "iPhone 16 Pro", "iPhone 16 Plus", "iPhone 16",
        "iPhone 15", "iPhone 14", "Galaxy S25 Ultra", "Galaxy S25+",
        "Galaxy S25", "Galaxy Z Fold6", "Galaxy Z Flip6", "Galaxy S24 FE",
        "Pixel 9 Pro XL", "Pixel 9 Pro", "Pixel 9", "Pixel 8a",
    ]
    trade_in_models = [
        "iPhone 15 Pro", "iPhone 14 Pro", "iPhone 13 Pro", "iPhone 13",
        "iPhone 12", "iPhone 11", "Galaxy S24", "Galaxy S23", "Galaxy S22",
        "Galaxy S21", "Pixel 8", "Pixel 7",
    ]
    conditions = ["Good", "Cracked", "BatteryDamage"]
    tx_types = ["Upgrade", "NewLine"]
    line_counts = [1, 4]

    scenarios = []
    try:
        with driver.session() as session:
            for idx, (td, ti, cond, tx, lines) in enumerate(
                itertools.product(target_devices, trade_in_models, conditions, tx_types, line_counts),
                start=1,
            ):
                params = {
                    "target_device": td,
                    "trade_in_model": ti,
                    "device_condition": cond,
                    "tx_type": tx,
                    "line_count": lines,
                }
                result = session.run(TCO_CYPHER, **params)
                tco_table = [dict(record) for record in result]
                if not tco_table:
                    continue

                best_option = tco_table[0]
                if cond == "BatteryDamage":
                    bucket = "Adversarial_Policy_Trap"
                elif len({r["applied_credit"] for r in tco_table}) > 1:
                    bucket = "MultiHop_TCO_TradeOff"
                else:
                    bucket = "SingleHop_Lookup"

                scenarios.append(
                    {
                        "scenario_id": f"SCN_{idx:04d}",
                        "bucket": bucket,
                        "input_params": params,
                        "gold_cypher": TCO_CYPHER.strip(),
                        "oracle_tco_table": tco_table,
                        "customer_first_best_plan": best_option["plan_name"],
                        "lowest_36m_tco_usd": best_option["total_36m_tco"],
                    }
                )
    finally:
        driver.close()

    out_file = Path(__file__).with_name("oracle_scenarios.jsonl")
    with out_file.open("w", encoding="utf-8") as f:
        for row in scenarios:
            f.write(json.dumps(row) + "\n")

    print(f"Generated {len(scenarios)} deterministic oracle scenarios -> {out_file}")


if __name__ == "__main__":
    main()