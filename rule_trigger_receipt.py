"""Validate an OKX trigger-order placement acknowledgement against its durable client ID."""
import json


def placement(stdout, client_id, inst, side):
    try:
        body = json.loads(stdout)
    except (ValueError, TypeError):
        return None, False
    if isinstance(body, dict):
        rows = body.get("data")
    else:
        rows = body
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return None, False
    row = rows[0]
    if (row.get("algoClOrdId") != client_id or row.get("instId") not in (None, "", inst)
            or row.get("posSide") not in (None, "", side) or row.get("ordType") not in (None, "", "trigger")):
        return None, False
    code = str(row.get("sCode"))
    algo = str(row.get("algoId") or "")
    if code == "0" and algo.isascii() and algo.isdecimal() and int(algo) > 0:
        if isinstance(body, dict) and str(body.get("code")) != "0":
            return None, False
        return algo, False
    # A duplicate client ID, timeout, malformed or incomplete response is ambiguous.
    return None, not algo and code in {"51000", "51008", "51020", "51121"}
