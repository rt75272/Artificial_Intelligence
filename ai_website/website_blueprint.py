import logging
import smtplib
from email.message import EmailMessage
from typing import Any

from flask import Blueprint, jsonify, redirect, render_template, request, url_for

from website_cart import cart_add, cart_clear, cart_count, cart_items, cart_remove
from website_config import settings
from website_models import PRODUCT_MAP, PRODUCTS

website_bp = Blueprint('website_bp', __name__, template_folder='templates')
logger = logging.getLogger(__name__)


def _json_object_body() -> dict | None:
    """Return a JSON object body, or None when the payload is not an object."""
    body = request.get_json(silent=True)
    if body is None:
        return {}
    return body if isinstance(body, dict) else None


def _build_cart_summary() -> tuple[list[dict[str, Any]], float]:
    """Return enriched cart items and the current order total."""
    enriched: list[dict[str, Any]] = []
    total = 0.0
    for item in cart_items():
        product = PRODUCT_MAP.get(item["product_id"])
        if not product:
            continue
        subtotal = product.price * item["qty"]
        total += subtotal
        enriched.append({
            "product": product,
            "qty": item["qty"],
            "subtotal": subtotal,
        })
    return enriched, total


def _is_valid_email(email: str) -> bool:
    """Perform a minimal syntax check before attempting delivery."""
    local_part, separator, domain = email.partition("@")
    return bool(separator and local_part and "." in domain and not domain.startswith("."))


@website_bp.route("/")
def home():
    """Render the storefront catalog."""
    return render_template("website/index.html", products=PRODUCTS, cart_count=cart_count())


@website_bp.route("/demo")
def demo():
    """Render the storefront demo page."""
    return render_template("website/demo.html")


@website_bp.route("/cart")
def view_cart():
    """Render the current shopping cart."""
    enriched, total = _build_cart_summary()
    return render_template("website/cart.html", items=enriched, total=total, cart_count=cart_count())

@website_bp.route("/cart/add/<product_id>", methods=["POST"])
def add_to_cart(product_id: str):
    """Add a known product to the session cart."""
    if product_id in PRODUCT_MAP:
        cart_add(product_id)
    return redirect(url_for("website_bp.home"))

@website_bp.route("/cart/remove/<product_id>", methods=["POST"])
def remove_from_cart(product_id: str):
    """Remove a product from the session cart."""
    cart_remove(product_id)
    return redirect(url_for("website_bp.view_cart"))

@website_bp.route("/checkout")
def checkout_page():
    """Render checkout when the cart contains at least one product."""
    enriched, total = _build_cart_summary()

    if not enriched:
        return redirect(url_for("website_bp.view_cart"))

    sdk_ready = settings.paypal_client_id not in ("", "YOUR_PAYPAL_CLIENT_ID_HERE")

    return render_template("website/checkout.html",
                           items=enriched,
                           total=total,
                           cart_count=cart_count(),
                           paypal_client_id=settings.paypal_client_id,
                           paypal_env=settings.paypal_env,
                           sdk_ready=sdk_ready,
                           paypal_me_username=settings.paypal_me_username,
                           venmo_username=settings.venmo_username)

@website_bp.route("/checkout/complete", methods=["POST"])
def checkout_complete():
    """Clear the cart after the payment UI reports completion."""
    body = _json_object_body()
    if body is None:
        return jsonify({"error": "JSON body must be an object."}), 400
    order_id = body.get("orderID", "")
    cart_clear()
    return jsonify({"status": "ok", "order_id": order_id})

@website_bp.route("/order-success")
def order_success():
    """Render the order confirmation page."""
    return render_template("website/success.html", cart_count=0)

@website_bp.route("/demo/contact", methods=["POST"])
def demo_contact():
    """Validate and deliver a contact-form submission."""
    body = _json_object_body()
    if body is None:
        return jsonify({"error": "JSON body must be an object."}), 400
    fname = body.get("fname", "").strip()
    lname = body.get("lname", "").strip()
    email = body.get("email", "").strip()
    project = body.get("project", "").strip()

    if not all([fname, lname, email, project]):
        return jsonify({"error": "All fields are required."}), 422

    if not _is_valid_email(email):
        return jsonify({"error": "Invalid email address."}), 422

    if not settings.smtp_user or not settings.smtp_password:
        return jsonify({
            "error": (
                "Email sending is not configured. Set SMTP_USER and "
                "SMTP_PASSWORD in the environment."
            )
        }), 503

    msg = EmailMessage()
    msg["Subject"] = f"WebCraft Contact: {fname} {lname}"
    msg["From"] = settings.smtp_user
    msg["To"] = settings.contact_recipient
    msg["Reply-To"] = email
    msg.set_content(
        f"New contact form submission from the WebCraft demo site.\n\n"
        f"Name:    {fname} {lname}\n"
        f"Email:   {email}\n"
        f"Project:\n{project}\n"
    )

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(settings.smtp_user, settings.smtp_password)
            smtp.send_message(msg)
    except smtplib.SMTPAuthenticationError:
        return jsonify({
            "error": (
                "SMTP authentication failed. Check SMTP_USER and "
                "SMTP_PASSWORD."
            )
        }), 500
    except Exception as exc:
        logger.exception("Contact form email delivery failed: %s", exc)
        return jsonify({"error": "Could not send email. Try again later."}), 502

    return jsonify({"status": "ok"})
