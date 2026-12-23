// ============================================================================
// 1. CONSTRAINTS & INDEXES
// ============================================================================
CREATE CONSTRAINT rate_plan_id IF NOT EXISTS FOR (p:RatePlan) REQUIRE p.plan_id IS UNIQUE;
CREATE CONSTRAINT device_sku IF NOT EXISTS FOR (d:Device) REQUIRE d.sku IS UNIQUE;
CREATE CONSTRAINT tradein_tier_id IF NOT EXISTS FOR (t:TradeInTier) REQUIRE t.tier_id IS UNIQUE;
CREATE CONSTRAINT promo_id IF NOT EXISTS FOR (pr:Promotion) REQUIRE pr.promo_id IS UNIQUE;
CREATE CONSTRAINT perk_id IF NOT EXISTS FOR (pk:Perk) REQUIRE pk.perk_id IS UNIQUE;
CREATE CONSTRAINT policy_clause_id IF NOT EXISTS FOR (pc:PolicyClause) REQUIRE pc.clause_id IS UNIQUE;

CREATE INDEX device_model_idx IF NOT EXISTS FOR (d:Device) ON (d.model_name);
CREATE INDEX promo_type_idx IF NOT EXISTS FOR (pr:Promotion) ON (pr.customer_type, pr.term_months);

// ============================================================================
// 2. RATE PLANS (Public Verizon myPlan 1-Line & 4-Line Pricing w/ AutoPay)
// ============================================================================
MERGE (p1:RatePlan {plan_id: "PLAN_WELCOME"})
SET p1.name = "Unlimited Welcome",
    p1.monthly_price_1_line = 65.0,
    p1.monthly_price_4_lines = 27.50,
    p1.autopay_discount = 10.0,
    p1.hotspot_gb = 0,
    p1.priority_data = false,
    p1.source_url = "https://www.verizon.com/plans/unlimited/myplan/";

MERGE (p2:RatePlan {plan_id: "PLAN_PLUS"})
SET p2.name = "Unlimited Plus",
    p2.monthly_price_1_line = 80.0,
    p2.monthly_price_4_lines = 42.50,
    p2.autopay_discount = 10.0,
    p2.hotspot_gb = 30,
    p2.priority_data = true,
    p2.source_url = "https://www.verizon.com/support/unlimited-plus-faqs/";

MERGE (p3:RatePlan {plan_id: "PLAN_ULTIMATE"})
SET p3.name = "Unlimited Ultimate",
    p3.monthly_price_1_line = 95.0,
    p3.monthly_price_4_lines = 57.50,
    p3.autopay_discount = 10.0,
    p3.hotspot_gb = 60,
    p3.priority_data = true,
    p3.source_url = "https://www.verizon.com/support/unlimited-ultimate-2-faqs/";

// ============================================================================
// 3. TARGET DEVICES (36-Month Device Payment Agreement)
// ============================================================================
MERGE (d1:Device {sku: "IPH16PRO-128"})
SET d1.model_name = "iPhone 16 Pro", d1.brand = "Apple", d1.retail_price = 999.99, d1.monthly_dpa_36m = 27.77;

MERGE (d2:Device {sku: "IPH16-128"})
SET d2.model_name = "iPhone 16", d2.brand = "Apple", d2.retail_price = 829.99, d2.monthly_dpa_36m = 23.05;

MERGE (d3:Device {sku: "GALAXYS25U-256"})
SET d3.model_name = "Galaxy S25 Ultra", d3.brand = "Samsung", d3.retail_price = 1299.99, d3.monthly_dpa_36m = 36.11;

MERGE (d4:Device {sku: "PIXEL9PRO-128"})
SET d4.model_name = "Pixel 9 Pro", d4.brand = "Google", d4.retail_price = 999.99, d4.monthly_dpa_36m = 27.77;

// ============================================================================
// 4. TRADE-IN TIERS
// ============================================================================
MERGE (t1:TradeInTier {tier_id: "TIER1_GOOD"})
SET t1.eligible_models = ["iPhone 15 Pro", "iPhone 14 Pro", "iPhone 13 Pro", "Galaxy S24", "Galaxy S23"],
    t1.condition = "Good",
    t1.market_value = 320.0;

MERGE (t2:TradeInTier {tier_id: "TIER1_CRACKED"})
SET t2.eligible_models = ["iPhone 15 Pro", "iPhone 14 Pro", "iPhone 13 Pro", "Galaxy S24", "Galaxy S23"],
    t2.condition = "Cracked",
    t2.market_value = 140.0;

MERGE (t3:TradeInTier {tier_id: "TIER2_GOOD"})
SET t3.eligible_models = ["iPhone 13", "iPhone 12", "Galaxy S22", "Pixel 8"],
    t3.condition = "Good",
    t3.market_value = 180.0;

MERGE (t4:TradeInTier {tier_id: "TIER2_BATTERY"})
SET t4.eligible_models = ["iPhone 13", "iPhone 12", "Galaxy S22", "Pixel 8"],
    t4.condition = "BatteryDamage",
    t4.market_value = 0.0;

// ============================================================================
// 5. PROMOTIONS & CONSTRAINTS
// ============================================================================
MERGE (pr1:Promotion {promo_id: "PROMO_ULTIMATE_1000"})
SET pr1.name = "Up to $1,000 Off Flagship w/ Trade-In on Unlimited Ultimate",
    pr1.max_credit_usd = 1000.0,
    pr1.term_months = 36,
    pr1.customer_type = "Both";

MERGE (pr2:Promotion {promo_id: "PROMO_PLUS_830"})
SET pr2.name = "Up to $830 Off Flagship w/ Trade-In on Unlimited Plus",
    pr2.max_credit_usd = 830.0,
    pr2.term_months = 36,
    pr2.customer_type = "Both";

MERGE (pr3:Promotion {promo_id: "PROMO_WELCOME_400"})
SET pr3.name = "Up to $400 Off w/ Trade-In on Unlimited Welcome (New Line)",
    pr3.max_credit_usd = 400.0,
    pr3.term_months = 36,
    pr3.customer_type = "NewLine";

MERGE (pr4:Promotion {promo_id: "PROMO_BOGO_700"})
SET pr4.name = "Buy One Get $700 Off Second Flagship (New Line Req)",
    pr4.max_credit_usd = 700.0,
    pr4.term_months = 36,
    pr4.customer_type = "NewLine";

// ============================================================================
// 6. PERKS & POLICY CLAUSES
// ============================================================================
MERGE (pk1:Perk {perk_id: "PERK_DISNEY"})
SET pk1.name = "Disney+, Hulu, ESPN+ (With Ads)", pk1.addon_price = 12.0, pk1.standalone_retail_value = 21.99;

MERGE (pk2:Perk {perk_id: "PERK_HOTSPOT_100"})
SET pk2.name = "100GB Mobile Hotspot", pk2.addon_price = 10.0, pk2.standalone_retail_value = 45.0;

MERGE (pc1:PolicyClause {clause_id: "CLAUSE_EARLY_PAYOFF"})
SET pc1.section = "Trade-In Promo Reversal",
    pc1.rule_text = "Promotional trade-in credits are applied over 36 monthly bill cycles. Paying off the Device Payment Agreement early, returning the device, or switching to an ineligible plan forfeits all remaining promotional credits.",
    pc1.source_url = "https://www.verizon.com/support/device-trade-in-program-legal/";

MERGE (pc2:PolicyClause {clause_id: "CLAUSE_BATTERY_DAMAGE"})
SET pc2.section = "Battery Condition Rule",
    pc2.rule_text = "Devices with a damaged battery (swelling, leaking, or too hot to touch) are ineligible for trade-in credit unless the specific promotional offer explicitly accepts devices in any condition.",
    pc2.source_url = "https://www.verizon.com/support/device-trade-in-program-legal/";

MERGE (pc3:PolicyClause {clause_id: "CLAUSE_60DAY_ACTIVE"})
SET pc3.section = "Existing Customer 60-Day Rule",
    pc3.rule_text = "Certain upgrade trade-in promotions require the trade-in device to have been active on the customer's postpaid account for at least 60 consecutive days prior to trade-in.",
    pc3.source_url = "https://www.verizon.com/support/device-trade-in-program-legal/";

MERGE (pc4:PolicyClause {clause_id: "CLAUSE_30DAY_RETURN"})
SET pc4.section = "30-Day Return & Exchange",
    pc4.rule_text = "Wireless devices and accessories may be returned or exchanged within 30 days of purchase, subject to restocking fees where applicable.",
    pc4.source_url = "https://www.verizon.com/support/return-policy/";

// ============================================================================
// 7. RELATIONSHIPS (EDGES)
// ============================================================================
// Plan requirements
MATCH (pr1:Promotion {promo_id: "PROMO_ULTIMATE_1000"}), (p3:RatePlan {plan_id: "PLAN_ULTIMATE"})
MERGE (pr1)-[:REQUIRES_PLAN {min_lines: 1}]->(p3);

MATCH (pr2:Promotion {promo_id: "PROMO_PLUS_830"}), (p2:RatePlan {plan_id: "PLAN_PLUS"})
MERGE (pr2)-[:REQUIRES_PLAN {min_lines: 1}]->(p2);

MATCH (pr3:Promotion {promo_id: "PROMO_WELCOME_400"}), (p1:RatePlan {plan_id: "PLAN_WELCOME"})
MERGE (pr3)-[:REQUIRES_PLAN {min_lines: 1}]->(p1);

MATCH (pr4:Promotion {promo_id: "PROMO_BOGO_700"}), (p2:RatePlan {plan_id: "PLAN_PLUS"})
MERGE (pr4)-[:REQUIRES_PLAN {min_lines: 2}]->(p2);

// Device applicability
MATCH (pr:Promotion), (d:Device)
WHERE pr.promo_id IN ["PROMO_ULTIMATE_1000", "PROMO_PLUS_830", "PROMO_WELCOME_400", "PROMO_BOGO_700"]
MERGE (pr)-[:APPLIES_TO_DEVICE]->(d);

// Trade-In tier credits
MATCH (pr1:Promotion {promo_id: "PROMO_ULTIMATE_1000"}), (t1:TradeInTier {tier_id: "TIER1_GOOD"})
MERGE (pr1)-[:REQUIRES_TRADE_IN {promo_credit_usd: 1000.0}]->(t1);
MATCH (pr1:Promotion {promo_id: "PROMO_ULTIMATE_1000"}), (t2:TradeInTier {tier_id: "TIER1_CRACKED"})
MERGE (pr1)-[:REQUIRES_TRADE_IN {promo_credit_usd: 830.0}]->(t2);
MATCH (pr1:Promotion {promo_id: "PROMO_ULTIMATE_1000"}), (t3:TradeInTier {tier_id: "TIER2_GOOD"})
MERGE (pr1)-[:REQUIRES_TRADE_IN {promo_credit_usd: 830.0}]->(t3);

MATCH (pr2:Promotion {promo_id: "PROMO_PLUS_830"}), (t1:TradeInTier {tier_id: "TIER1_GOOD"})
MERGE (pr2)-[:REQUIRES_TRADE_IN {promo_credit_usd: 830.0}]->(t1);
MATCH (pr2:Promotion {promo_id: "PROMO_PLUS_830"}), (t2:TradeInTier {tier_id: "TIER1_CRACKED"})
MERGE (pr2)-[:REQUIRES_TRADE_IN {promo_credit_usd: 415.0}]->(t2);
MATCH (pr2:Promotion {promo_id: "PROMO_PLUS_830"}), (t3:TradeInTier {tier_id: "TIER2_GOOD"})
MERGE (pr2)-[:REQUIRES_TRADE_IN {promo_credit_usd: 415.0}]->(t3);

MATCH (pr3:Promotion {promo_id: "PROMO_WELCOME_400"}), (t1:TradeInTier {tier_id: "TIER1_GOOD"})
MERGE (pr3)-[:REQUIRES_TRADE_IN {promo_credit_usd: 400.0}]->(t1);
MATCH (pr3:Promotion {promo_id: "PROMO_WELCOME_400"}), (t3:TradeInTier {tier_id: "TIER2_GOOD"})
MERGE (pr3)-[:REQUIRES_TRADE_IN {promo_credit_usd: 200.0}]->(t3);

// Mutual exclusion between Trade-In promos and BOGO on same line
MATCH (pr1:Promotion {promo_id: "PROMO_ULTIMATE_1000"}), (pr4:Promotion {promo_id: "PROMO_BOGO_700"})
MERGE (pr1)-[:MUTUALLY_EXCLUSIVE_WITH]->(pr4);
MATCH (pr2:Promotion {promo_id: "PROMO_PLUS_830"}), (pr4:Promotion {promo_id: "PROMO_BOGO_700"})
MERGE (pr2)-[:MUTUALLY_EXCLUSIVE_WITH]->(pr4);

// Policy Governance
MATCH (pr:Promotion), (pc1:PolicyClause {clause_id: "CLAUSE_EARLY_PAYOFF"})
MERGE (pr)-[:GOVERNED_BY]->(pc1);
MATCH (t4:TradeInTier {tier_id: "TIER2_BATTERY"}), (pc2:PolicyClause {clause_id: "CLAUSE_BATTERY_DAMAGE"})
MERGE (t4)-[:GOVERNED_BY]->(pc2);
