"""Read-only SQL validator and guardrail layer for LLM-generated analytics queries."""

from __future__ import annotations

import re


class SQLValidationError(ValueError):
    """Raised when generated or supplied SQL violates read-only safety guardrails."""


FORBIDDEN_KEYWORDS = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "COPY",
    "EXPORT",
    "IMPORT",
    "PRAGMA",
    "CALL",
    "EXEC",
    "EXECUTE",
    "MERGE",
    "GRANT",
    "REVOKE",
    "VACUUM",
    "INSTALL",
    "LOAD",
    "READ_CSV",
    "READ_CSV_AUTO",
    "READ_PARQUET",
    "READ_JSON",
    "HTTPFS",
)


def _strip_code_fences_and_comments(raw_sql: str) -> str:
    text = raw_sql.strip()
    fence_match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Remove SQL line comments and block comments before keyword inspection
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    text = re.sub(r"--[^\n]*", " ", text)
    return text.strip()


def validate_readonly_sql(raw_sql: str, max_rows: int = 100) -> str:
    """Validate that SQL is a single read-only SELECT/WITH query and enforce a LIMIT cap."""
    cleaned = _strip_code_fences_and_comments(raw_sql)
    cleaned = cleaned.rstrip(";").strip()

    if not cleaned:
        raise SQLValidationError("SQL query is empty.")

    if ";" in cleaned:
        raise SQLValidationError("Multiple stacked SQL statements are not permitted.")

    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise SQLValidationError("Only read-only SELECT or CTE (WITH) queries are permitted.")

    # Check forbidden keywords outside single-quoted string literals
    without_strings = re.sub(r"'[^']*'", "''", cleaned)
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", without_strings, flags=re.IGNORECASE):
            raise SQLValidationError(f"Forbidden SQL operation detected: {kw}")

    # Enforce or cap LIMIT clause
    limit_match = re.search(r"\bLIMIT\s+(\d+)\s*$", cleaned, flags=re.IGNORECASE)
    if limit_match:
        requested = int(limit_match.group(1))
        if requested > max_rows:
            cleaned = re.sub(
                r"\bLIMIT\s+\d+\s*$",
                f"LIMIT {max_rows}",
                cleaned,
                flags=re.IGNORECASE,
            )
    else:
        cleaned = f"{cleaned}\nLIMIT {max_rows}"

    return cleaned
