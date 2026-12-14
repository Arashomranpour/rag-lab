from __future__ import annotations

from typing import Protocol

from app.context import Context
from app.models import Answer


class Strategy(Protocol):
    name: str

    def run(self, question: str, ctx: Context) -> Answer: ...
