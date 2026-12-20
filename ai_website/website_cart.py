from flask import session


def _get_raw() -> dict[str, int]:
    """Return a validated copy of the cart stored in the Flask session."""
    raw = session.get("cart", {})
    if not isinstance(raw, dict):
        return {}
    return {
        product_id: quantity
        for product_id, quantity in raw.items()
        if isinstance(product_id, str)
        and isinstance(quantity, int)
        and quantity > 0
    }


def _set_cart(cart: dict[str, int]) -> None:
    """Persist the cart and ensure the signed session is rewritten."""
    session["cart"] = cart
    session.modified = True


def cart_add(product_id: str) -> None:
    cart = _get_raw()
    cart[product_id] = cart.get(product_id, 0) + 1
    _set_cart(cart)


def cart_remove(product_id: str) -> None:
    cart = _get_raw()
    cart.pop(product_id, None)
    _set_cart(cart)


def cart_clear() -> None:
    _set_cart({})


def cart_items() -> list[dict[str, str | int]]:
    """Return cart entries in a template-friendly shape."""
    cart = _get_raw()
    return [{"product_id": pid, "qty": qty} for pid, qty in cart.items()]


def cart_count() -> int:
    return sum(_get_raw().values())
