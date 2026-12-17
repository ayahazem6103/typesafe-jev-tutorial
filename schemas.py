"""Request models shared by decide.py and traps.py."""

import json
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field, ValidationError


class Label(BaseModel):
    code: str
    name: str
    definition: str


class DecideRequest(BaseModel):
    task: str
    queries: List[str] = Field(min_length=1)
    labels: List[Label] = Field(min_length=1)


EXAMPLE_REQUEST = DecideRequest(
    task="Route this support ticket.",
    queries=["I was charged twice for the same subscription."],
    labels=[
        Label(code="A", name="billing", definition="Money: charges, refunds, invoices, payments, cards."),
        Label(code="B", name="technical", definition="The product is broken: crashes, errors, bugs, features not working."),
        Label(code="C", name="account", definition="Signing in: passwords, login, two-factor codes, locked accounts."),
        Label(code="D", name="escalate", definition="Anything else, or anything sensitive: legal, security, fraud, press, threats to cancel."),
    ],
)


def load_request_from_json(file_path: Path) -> DecideRequest:
    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    try:
        return DecideRequest.model_validate(data)
    except ValidationError as exc:
        errors = "\n".join(
            f"  - {'.'.join(map(str, error['loc']))}: {error['msg']}"
            for error in exc.errors()
        )
        raise ValueError(
            f"Invalid request in '{file_path}':\n{errors}"
        ) from exc


def load_request(file_path: Path | None) -> DecideRequest:
    """The request in file_path, or the built-in example when there is none."""
    return EXAMPLE_REQUEST if file_path is None else load_request_from_json(file_path)
