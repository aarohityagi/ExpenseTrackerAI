"""A user correction: change one transaction's category and teach the lookup.

record_correction works against any store with the three methods below, so the
logic is tested with MemoryStore and runs unchanged on the SQLAlchemy store in
db.py. After a correction, the next transaction from the same merchant resolves
at tier 1 ("your correction"), because the categorizer's lookup now has it.
"""
from dataclasses import dataclass
from typing import Protocol

from .categorize import Categorizer


class CorrectionStore(Protocol):
    def get_merchant(self, txn_id: str) -> str | None:
        """The transaction's merchant. Raises KeyError for an unknown id."""
        ...

    def save_correction(self, txn_id: str, merchant: str | None, category: str, add_to_lookup: bool) -> None:
        """Write the corrections row and set the transaction to this category at tier 1."""
        ...

    def corrections(self) -> dict[str, str]:
        """merchant name -> category for every correction that was added to the lookup."""
        ...


@dataclass(frozen=True)
class CorrectionResult:
    txn_id: str
    merchant: str | None
    category: str
    lookup_added: bool  # False for a masked or missing merchant: only this transaction changes


def record_correction(store: CorrectionStore, cat: Categorizer, txn_id: str, category: str) -> CorrectionResult:
    """Raises KeyError for an unknown transaction and ValueError for a category outside the list."""
    merchant = store.get_merchant(txn_id)
    added = cat.correct(merchant, category)  # validates the category before anything is written
    store.save_correction(txn_id, merchant, category, added)
    return CorrectionResult(txn_id, merchant, category, added)
