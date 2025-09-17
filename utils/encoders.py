"""Encoder utilities.

Provides a version-safe factory for scikit-learn OneHotEncoder that works
both with sklearn >= 1.2 (uses `sparse_output`) and older versions (uses `sparse`).
"""

from __future__ import annotations

from sklearn.preprocessing import OneHotEncoder


def get_onehot_encoder(
    *, handle_unknown: str = "ignore", sparse_output: bool = False, **kwargs
) -> OneHotEncoder:
    """Return a OneHotEncoder compatible across sklearn versions.

    Parameters
    - handle_unknown: How to handle unknown categories. Default: "ignore".
    - sparse_output: Desired sparsity for output in sklearn >= 1.2.
      For sklearn < 1.2, this maps to the legacy `sparse` parameter.
    - **kwargs: Forwarded to OneHotEncoder constructor.

    Returns
    - OneHotEncoder instance configured with the appropriate parameter name.
    """
    try:
        # sklearn >= 1.2 supports `sparse_output`
        return OneHotEncoder(
            handle_unknown=handle_unknown, sparse_output=sparse_output, **kwargs
        )
    except TypeError:
        # sklearn < 1.2 expects `sparse`
        return OneHotEncoder(
            handle_unknown=handle_unknown, sparse=sparse_output, **kwargs
        )
