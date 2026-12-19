"""Banking77: single-label intent classification, CC BY-SA 3.0 (PolyAI).

Non-retrieval, high-headroom classification benchmark. Loads PolyAI/banking77
via HuggingFace `datasets`; pass `dataset_loader` to inject an offline loader
(tests) instead of downloading. Rows are mapped to
``dspy.Example(question=text, answer=label_name).with_inputs('question')``.
"""

from collections.abc import Callable, Iterable, Mapping
import random
from typing import Any

import dspy

from experiments.theory_driven.benchmarks.base import BaseBenchmark, Splits

# Exact label names as published in PolyAI/banking77 (ClassLabel order).
BANKING77_LABELS: tuple[str, ...] = (
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
)

BANKING77_LABEL_SET = frozenset(BANKING77_LABELS)

SEED_INSTRUCTION = (
    "Classify the customer support query into the single exact Banking77 intent label."
)

_LABEL_LIST = ", ".join(BANKING77_LABELS)


class Banking77Classify(dspy.Signature):
    """Classify the customer support query into the single exact Banking77 intent label."""

    question: str = dspy.InputField(desc="The customer support query text.")
    answer: str = dspy.OutputField(
        desc=(
            "The single exact Banking77 intent label. "
            f"Valid labels (exactly one, verbatim): {_LABEL_LIST}"
        )
    )


class Banking77Program(dspy.Module):
    """Single-predictor intent classifier over the 77 Banking77 labels."""

    def __init__(self):
        super().__init__()
        self.classify = dspy.Predict(Banking77Classify)

    def forward(self, question: str):
        result = self.classify(question=question)
        return dspy.Prediction(answer=result.answer)


def _label_name(raw: Any) -> str:
    if isinstance(raw, str):
        if raw in BANKING77_LABEL_SET:
            return raw
        if raw.isdigit():
            return BANKING77_LABELS[int(raw)]
        raise ValueError(f"Unknown Banking77 label: {raw!r}")
    index = int(raw)
    if not 0 <= index < len(BANKING77_LABELS):
        raise ValueError(f"Banking77 label index out of range: {index}")
    return BANKING77_LABELS[index]


def _iter_rows(dataset: Any) -> Iterable[Mapping[str, Any]]:
    """Normalize a DatasetDict-like mapping or a flat iterable of rows."""
    if isinstance(dataset, Mapping):
        for split in dataset:
            yield from dataset[split]
        return
    if hasattr(dataset, "items"):
        for _, split in dataset.items():
            yield from split
        return
    yield from dataset


def banking77_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """Exact-match accuracy with diagnostic feedback for GEPA reflection."""
    predicted = str(getattr(pred, "answer", "") or "").strip()
    gold_label = str(getattr(gold, "answer", "") or "").strip()
    valid = predicted in BANKING77_LABEL_SET
    score = 1.0 if predicted == gold_label else 0.0
    validity = "a valid" if valid else "NOT a valid"
    return dspy.Prediction(
        score=score,
        feedback=(
            f"Predicted label: {predicted!r}. Gold label: {gold_label!r}. "
            f"The predicted label is {validity} Banking77 label. "
            "Metric: exact match against the single gold intent label "
            "(case-sensitive, surrounding whitespace ignored). "
            "Respond with exactly one of the 77 valid labels and nothing else; "
            "any extra words, explanation, or an unlisted label scores 0. "
            "Compare the predicted label against the gold label before changing "
            "the instruction; a mismatch may reflect an ambiguous query, a missing "
            "distinction between similar intents, or an invalid label rather than "
            "a reasoning failure. Do not memorize specific training queries; "
            "prefer generalizable disambiguation rules between confusable intents."
        ),
    )


class Banking77Benchmark(BaseBenchmark):
    """Banking77 intent classification (PolyAI, CC BY-SA 3.0).

    Production loads HF ``PolyAI/banking77``; pass ``dataset_loader`` (a zero-arg
    callable returning a DatasetDict-like mapping of split -> rows, or a flat
    iterable of row dicts with ``text`` and ``label``) for offline tests.
    Examples expose ``question`` as the only input; ``answer`` is the gold label.
    """

    def __init__(
        self,
        name: str = "banking77",
        *,
        dataset_loader: Callable[[], Any] | None = None,
    ):
        super().__init__(name)
        self.dataset_loader = dataset_loader

    def setup(self) -> tuple[bool, str]:
        return True, "Banking77 is a single-label classification task; no index or retrieval required."

    def _load_rows(self) -> list[dict[str, Any]]:
        if self.dataset_loader is not None:
            dataset = self.dataset_loader()
        else:
            from datasets import load_dataset

            dataset = load_dataset("PolyAI/banking77")
        rows: list[dict[str, Any]] = []
        for row in _iter_rows(dataset):
            rows.append({"text": str(row["text"]), "label": _label_name(row["label"])})
        return rows

    def load_data(
        self,
        seed: int = 0,
        train_size: int = 20,
        val_size: int = 20,
        test_size: int = 50,
    ) -> Splits:
        if min(train_size, val_size, test_size) < 0:
            raise ValueError("Split sizes must be non-negative")
        count = train_size + val_size + test_size
        rows = self._load_rows()
        random.Random(seed).shuffle(rows)
        if len(rows) < count:
            raise ValueError(
                f"Requested {count} examples, but data source contains {len(rows)}"
            )
        examples = [
            dspy.Example(question=row["text"], answer=row["label"]).with_inputs("question")
            for row in rows[:count]
        ]
        return (
            examples[:train_size],
            examples[train_size : train_size + val_size],
            examples[train_size + val_size :],
        )

    def get_program(self) -> dspy.Module:
        return Banking77Program()

    def get_metric(self):
        return banking77_metric
