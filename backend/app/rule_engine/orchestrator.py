"""
orchestrator.py
---------------
Batch execution orchestrator linking the rule engine to the schema mapping 
and standardized datasets. 1:1 Correlation of rules to columns.
Distinguishes operational policy compliance from ground-truth evaluation oracles.
"""

from typing import List, Dict, Any, Optional
from app.rule_engine.rule_parser import parse_rule
from app.rule_engine.execution_engine import execute_rule
from app.rule_engine.summary import generate_summary


def run_compliance_check(
    dataset: Dict[str, Any], 
    rules_list: List[str], 
    mappings: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Orchestrates the multi-rule evaluation across a standardized dataset using 
    calculated mapping metadata.
    
    Args:
        dataset: Standardized dataset { "dataset_id", "columns", "rows" }
        rules_list: List of literal string rules (e.g., ["amount > 1000", "status == 'OK'"])
        mappings: Output from schema mapping engine (list of mapped column resolutions)
        
    Returns:
        Dict: Final composite evaluation report consisting of global summary and detailed rule reports.
    """
    dataset_rows = dataset.get("rows", [])
    total_rows = len(dataset_rows)
    
    # Use a lookup structure for the mapping engine output for O(1) correlation
    mapping_lookup = { m["rule_field"]: m["mapped_column"] for m in mappings }
    
    rule_results = []
    operational_violated_rows = set()
    operational_unassessed_rows = set()
    ground_truth_rows = set()

    # 1. Loop through each rule for execution
    for rule_str in rules_list:
        # 2. Parse the rule to extract the abstract field name
        parsed_rule = parse_rule(rule_str)
        rule_field = parsed_rule.get("field")
        is_gt = parsed_rule.get("is_ground_truth", False) or (rule_field == "is_laundering")
        
        # 3. Find the Mapped Column in the dataset schema
        mapped_column = mapping_lookup.get(rule_field)
        
        # 4. Skip execution if No Column is mapped for this rule
        if not mapped_column:
             rule_results.append({
                 "rule": rule_str,
                 "mapped_column": None,
                 "status": "skipped",
                 "reason": "Missing column mapping in dataset",
                 "is_ground_truth": is_gt,
                 "violations": [],
                 "unassessed": [],
             })
             continue
        
        # 5. Execute rule logic across the dataset
        result = execute_rule(parsed_rule, mapped_column, dataset_rows, mapping_lookup=mapping_lookup)
        result["is_ground_truth"] = is_gt
        
        # 6. Accumulate global violation metrics
        rule_results.append(result)
        
        # Track which rows violated this rule, separating operational policy from ground truth
        for violation in result.get("violations", []):
            r_idx = violation.get("row_index")
            if is_gt:
                ground_truth_rows.add(r_idx)
            else:
                operational_violated_rows.add(r_idx)

        # Track rows with missing values where compliance could not be assessed
        for item in result.get("unassessed", []):
            r_idx = item.get("row_index")
            if not is_gt:
                operational_unassessed_rows.add(r_idx)

    # Pure unassessed rows: rows with 0 confirmed violations but >= 1 unassessed rule
    pure_unassessed_rows = operational_unassessed_rows - operational_violated_rows

    # 7. Generate consolidated operational summary
    summary = generate_summary(
        total_rows=total_rows,
        total_violations=len(operational_violated_rows),
        unassessed_rows=len(pure_unassessed_rows),
    )
    
    # Attach ground-truth oracle statistics if ground-truth rules were evaluated
    if ground_truth_rows:
        caught = len(ground_truth_rows & operational_violated_rows)
        evaded = len(ground_truth_rows - operational_violated_rows)
        clean_flagged = len(operational_violated_rows - ground_truth_rows)
        clean_compliant = total_rows - len(operational_violated_rows | ground_truth_rows)
        
        summary["ground_truth"] = {
            "total_laundering_records": len(ground_truth_rows),
            "laundering_rate": round((len(ground_truth_rows) / total_rows) * 100, 2) if total_rows > 0 else 0.0,
            "laundering_caught_by_policy": caught,
            "laundering_evaded_policy": evaded,
            "clean_records_flagged": clean_flagged,
            "clean_records_compliant": clean_compliant,
        }
        summary["all_flagged_records"] = len(operational_violated_rows | ground_truth_rows)
    
    return {
        "summary": summary,
        "rule_results": rule_results
    }
