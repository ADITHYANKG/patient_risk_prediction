"""Display helpers for the Streamlit app."""
from __future__ import annotations

import numbers


def display_value(v) -> str:
    """Feature value as text. Feature tables mix numbers with categories ('M', 'Medicare');
    st.dataframe converts columns to Arrow, which fails on such a mixed column, so every
    value is shown as a string. numbers.Real also covers numpy float32 (model inputs)."""
    if isinstance(v, numbers.Real) and not isinstance(v, bool):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    return str(v)
