import os


class Settings:
    """Environment-driven settings for the /website storefront blueprint."""

    app_name: str = "WebCraft Store"
    secret_key: str = os.environ.get("SECRET_KEY", "change-me-in-production-use-a-long-random-string")

    # Payment settings.
    paypal_client_id: str = os.environ.get("PAYPAL_CLIENT_ID", "YOUR_PAYPAL_CLIENT_ID_HERE")
    paypal_env: str = os.environ.get("PAYPAL_ENV", "sandbox")
    paypal_me_username: str = os.environ.get("PAYPAL_ME_USERNAME", "")
    venmo_username: str = os.environ.get("VENMO_USERNAME", "")

    # Contact form settings.
    contact_recipient: str = os.environ.get("CONTACT_RECIPIENT", "rt75272@gmail.com")
    smtp_host: str = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    smtp_port: int = int(os.environ.get("SMTP_PORT", 587))
    smtp_user: str = os.environ.get("SMTP_USER", "")
    smtp_password: str = os.environ.get("SMTP_PASSWORD", "")


settings = Settings()
