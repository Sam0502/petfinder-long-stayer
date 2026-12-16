"""Pydantic request models (permissive shapes; business rules live in route helpers)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class LoginIn(BaseModel):
    email: str = Field(default='', max_length=254)
    password: str = Field(default='', max_length=200)


class CardIn(BaseModel):
    number: str = ''
    exp: str = ''
    cvc: str = ''
    name: str = ''


class CheckoutIn(BaseModel):
    pet_id: str = ''
    amount_cents: int = 0
    cadence: str = ''
    donor_name: str = ''
    donor_email: str = ''
    donor_message: str | None = ''
    card: CardIn = CardIn()
    challenge_token: str = ''
    challenge_answer: str = ''
    honeypot: str = ''
    idempotency_key: str = ''


class StatusIn(BaseModel):
    status: str = ''


class UpdateIn(BaseModel):
    note: str = ''


class FlagActionIn(BaseModel):
    action: str = ''


class MatchIn(BaseModel):
    amount_cents: int | None = None
