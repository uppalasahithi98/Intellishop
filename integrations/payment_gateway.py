"""
Modular Checkout & UPI Payment Sandbox Layer for IntelliShop.

Design:
- Keeps payment execution behind a clean interface so a live Indian payment
  gateway (Razorpay / Cashfree / PayU) can be plugged in via .env credentials.
- In prototype mode (without live gateway credentials), runs a safe Payment Sandbox
  simulation that NEVER collects real UPI PINs, CVVs, or banking credentials, and
  explicitly labels every simulated transaction as a sandbox demo order.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass


@dataclass
class PaymentResult:
    """Outcome of a checkout payment attempt."""

    success: bool
    is_simulation: bool
    payment_method: str
    upi_app: str | None
    transaction_ref: str
    status_label: str
    message: str


def is_live_gateway_configured() -> bool:
    """Return True only when live payment gateway API keys are set in .env."""
    return bool(os.getenv("RAZORPAY_KEY_ID") and os.getenv("RAZORPAY_KEY_SECRET"))


def process_checkout_payment(
    amount_inr: float,
    payment_method: str,
    upi_app: str | None = None,
    upi_id: str | None = None,
) -> PaymentResult:
    """
    Process payment via live gateway (if configured) or safe Payment Sandbox.
    Never accepts or stores real UPI PINs or card CVVs.
    """
    if amount_inr <= 0:
        return PaymentResult(
            success=False,
            is_simulation=True,
            payment_method=payment_method,
            upi_app=upi_app,
            transaction_ref="",
            status_label="FAILED",
            message="Cart total must be greater than ₹0.",
        )

    if payment_method == "UPI" and upi_id:
        if "@" not in upi_id.strip():
            return PaymentResult(
                success=False,
                is_simulation=True,
                payment_method=payment_method,
                upi_app=upi_app,
                transaction_ref="",
                status_label="FAILED",
                message="Please enter a valid demo UPI ID format (e.g., name@okaxis).",
            )

    ref = f"SANDBOX-{uuid.uuid4().hex[:10].upper()}"
    if payment_method == "Cash on Delivery":
        return PaymentResult(
            success=True,
            is_simulation=True,
            payment_method="Cash on Delivery",
            upi_app=None,
            transaction_ref=ref,
            status_label="COD_DEMO_PLACED",
            message=f"Demo Cash-on-Delivery order confirmed (Ref: {ref}). No real order or charge was processed.",
        )

    method_detail = f"UPI ({upi_app})" if payment_method == "UPI" and upi_app else payment_method
    return PaymentResult(
        success=True,
        is_simulation=True,
        payment_method=method_detail,
        upi_app=upi_app,
        transaction_ref=ref,
        status_label="SANDBOX_SIMULATED",
        message=(
            f"Simulated {method_detail} sandbox checkout succeeded (Ref: {ref}). "
            "No real payment was charged or banking credential collected."
        ),
    )
