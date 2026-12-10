"""
summary.py
----------
Utility module for summarizing overall compliance metrics and calculating 
the total health of the analyzed data.
"""

from typing import Dict, Any

def generate_summary(total_rows: int, total_violations: int, unassessed_rows: int = 0) -> Dict[str, Any]:
    """
    Generates a high-level summary of policy compliance across the dataset.
    
    Args:
        total_rows: The total number of rows analyzed.
        total_violations: The number of confirmed violation rows.
        unassessed_rows: The number of rows where compliance could not be assessed due to missing data.
        
    Returns:
        Dict: Final summary metrics containing 'total_rows', 'violations', and 'compliance_rate',
              along with 'unable_to_assess' and 'compliant_rows' when unassessed records exist.
    """
    # 1. Calculation - handle edge case of zero rows (no compliance rate)
    if total_rows <= 0:
        return {
            "total_rows": 0,
            "violations": 0,
            "compliance_rate": 0.0
        }
        
    # 2. Formula: compliant rows / total rows
    compliant_rows = max(0, total_rows - total_violations - unassessed_rows)
    compliance_rate = (compliant_rows / total_rows) * 100
    
    # 3. Final Output structure
    res = {
        "total_rows": total_rows,
        "violations": total_violations,
        "compliance_rate": round(compliance_rate, 2)
    }
    if unassessed_rows > 0:
        res["unable_to_assess"] = unassessed_rows
        res["compliant_rows"] = compliant_rows
    return res
