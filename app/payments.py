"""Built-in simulated payment gateway (Stripe-style test cards, no network, no keys).

Card numbers and CVCs are validated in memory and never persisted. Only the last
four digits and an authorisation code are returned to the caller.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from app.errors import now_dt
from app.security import auth_code

TEST_APPROVE_CARD = '4242424242424242'
TEST_DECLINE_CARD = '4000000000000002'
TEST_INSUFFICIENT_CARD = '4000000000009995'


@dataclass
class ChargeResult:
    approved: bool
    last4: str
    auth_code: str | None = None
    decline_code: str | None = None
    message: str | None = None


def _digits(text: str) -> str:
    return re.sub(r'[\s-]', '', str(text or ''))


def luhn_valid(number: str) -> bool:
    total, alt = 0, False
    for ch in reversed(number):
        if not ch.isdigit():
            return False
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def validate_card(card: dict, now: datetime | None = None) -> tuple[dict, dict | None]:
    """Return (field_errors, parsed_card). parsed_card is None when invalid."""
    now = now or now_dt()
    errors: dict[str, str] = {}
    number = _digits(card.get('number', ''))
    if not number:
        errors['card.number'] = 'Enter a card number. Use the test card 4242 4242 4242 4242.'
    elif not number.isdigit() or not (13 <= len(number) <= 19):
        errors['card.number'] = 'Card numbers have 13 to 19 digits. Use test card 4242 4242 4242 4242.'
    elif not luhn_valid(number):
        errors['card.number'] = "That card number doesn't look right. Check it or use the test card 4242 4242 4242 4242."

    exp_raw = str(card.get('exp', '') or '').strip()
    m = re.match(r'^(\d{1,2})\s*/\s*(\d{2}|\d{4})$', exp_raw)
    if not m:
        errors['card.exp'] = 'Enter the expiry date as MM/YY, for example 12/30.'
    else:
        month = int(m.group(1))
        year_txt = m.group(2)
        year = int(year_txt) + (2000 if len(year_txt) == 2 else 0)
        if not (1 <= month <= 12):
            errors['card.exp'] = 'Enter a month between 01 and 12, for example 12/30.'
        elif (year, month) < (now.year, now.month):
            errors['card.exp'] = 'That card has expired. Use a future date such as 12/30.'
        elif year > now.year + 25:
            errors['card.exp'] = 'That expiry date is too far in the future.'

    cvc = str(card.get('cvc', '') or '').strip()
    if not re.fullmatch(r'\d{3,4}', cvc):
        errors['card.cvc'] = 'Enter the 3-digit security code shown on the back of the card (123 on the test card).'

    holder = str(card.get('name', '') or '').strip()
    if len(holder) > 80:
        errors['card.name'] = 'Keep the name on card under 80 characters.'

    if errors:
        return errors, None
    return {}, {'digits': number, 'last4': number[-4:], 'exp': exp_raw, 'cvc': cvc, 'name': holder}


class SimulatedGateway:
    """Approves Luhn-valid test cards except the documented decline cards."""

    name = 'Simulated test-mode gateway'

    def charge(self, parsed_card: dict, amount_cents: int) -> ChargeResult:
        if not isinstance(amount_cents, int) or amount_cents <= 0:
            return ChargeResult(False, parsed_card.get('last4', '0000'), decline_code='invalid_amount',
                                message='The amount could not be charged.')
        number = parsed_card['digits']
        last4 = parsed_card['last4']
        if number == TEST_DECLINE_CARD:
            return ChargeResult(False, last4, decline_code='card_declined',
                                message='The test card was declined (simulated). No money moved. Try 4242 4242 4242 4242 to approve.')
        if number == TEST_INSUFFICIENT_CARD:
            return ChargeResult(False, last4, decline_code='insufficient_funds',
                                message='The test card was declined for insufficient funds (simulated). Try 4242 4242 4242 4242 to approve.')
        return ChargeResult(True, last4, auth_code=auth_code())


gateway = SimulatedGateway()
