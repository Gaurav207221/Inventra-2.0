"""This file has common helper functions for splitting the user request.
Other NLP files in Inventra use these functions."""

import re


REQUEST_START = (
    r"show|check|compare|explain|tell me|find|search|"
    r"get|list|give me|summarize|summarise|"
    r"low[\s-]+stock|out of stock|"
    r"sales summary|sales report|"
    r"inventory summary|stock summary|"
    r"inventory overview|stock overview|"
    r"purchase orders?|stock risk|inventory risk"
)


def split_requests(question: str) -> list[str]:
    """Split independent requests without breaking product names."""

    punctuation_parts = re.split(
        r"[;,\n]+|\?(?=\s|$)",
        question,
    )

    parts = []

    for part in punctuation_parts:
        split_parts = re.split(
            rf"\band\b(?=\s+(?:{REQUEST_START})\b)",
            part,
            flags=re.IGNORECASE,
        )

        parts.extend(split_parts)

    return [
        part.strip(" ,;:.!?\t")
        for part in parts
        if part.strip(" ,;:.!?\t")
    ]