"""Alert system for intrusion detection notifications."""

import json
import smtplib
import time
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Any, Dict, List, Optional, Callable

import requests

from ..utils.config import config


class Alert:
    """Represents a single alert event."""

    def __init__(
        self,
        alert_id: str,
        timestamp: datetime,
        severity: str,
        event_type: str,
        description: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize an alert.

        Args:
            alert_id: Unique identifier for this alert
            timestamp: When the alert was generated
            severity: Alert severity level ('info', 'warning', 'critical')
            event_type: Type of event detected
            description: Human-readable description
            metadata: Additional metadata (bbox, track_id, confidence, etc.)
        """
        self.alert_id = alert_id
        self.timestamp = timestamp
        self.severity = severity
        self.event_type = event_type
        self.description = description
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert alert to dictionary."""
        return {
            "alert_id": self.alert_id,
            "timestamp": self.timestamp.isoformat(),
            "severity": self.severity,
            "event_type": self.event_type,
            "description": self.description,
            "metadata": self.metadata,
        }

    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.event_type}: {self.description}"


class AlertSystem:
    """
    Multi-channel alert system for intrusion detection.

    Supports multiple alert channels: logging, email, SMS, webhook, push notifications.
    Includes cooldown to prevent alert spamming.
    """

    def __init__(self):
        """Initialize the alert system."""
        self.channels: Dict[str, List[Any]] = {}
        self.alert_history: Dict[str, float] = {}  # alert_id -> last_sent_timestamp
        self.cooldown: float = config.get("alerts.cooldown", 30)
        self._initialized = False

        logger = __import__("loguru").logger
        logger.info("Alert system initialized")

    def initialize_channels(self):
        """Initialize alert channels based on configuration."""
        if self._initialized:
            return

        channels_config = config.get("alerts.channels", {})

        # Handle both list and dict formats
        if isinstance(channels_config, list):
            # Convert list to dict with indexed keys
            channels_dict = {}
            for i, ch in enumerate(channels_config):
                channels_dict[f"channel_{i}"] = ch
            channels_config = channels_dict

        for channel_name, channel_config in channels_config.items():
            if not channel_config.get("enabled", False):
                continue

            channel_type = channel_config.get("type", "log")

            if channel_type == "log":
                self.channels[channel_name] = {"type": "log"}
            elif channel_type == "email":
                self.channels[channel_name] = self._init_email_channel(channel_config)
            elif channel_type == "sms":
                self.channels[channel_name] = self._init_sms_channel(channel_config)
            elif channel_type == "webhook":
                self.channels[channel_name] = self._init_webhook_channel(channel_config)
            elif channel_type == "telegram":
                self.channels[channel_name] = self._init_telegram_channel(channel_config)

        self._initialized = True
        __import__("loguru").logger.info(f"Initialized {len(self.channels)} alert channels")

    def _init_email_channel(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Initialize email alert channel."""
        required_fields = ["smtp_server", "smtp_port", "username", "password", "recipients"]
        missing = [f for f in required_fields if f not in config]

        if missing:
            raise ValueError(f"Missing required email config fields: {missing}")

        return {
            "type": "email",
            "smtp_server": config["smtp_server"],
            "smtp_port": config["smtp_port"],
            "username": config["username"],
            "password": config["password"],
            "recipients": config["recipients"],
            "smtp_server_obj": None,
        }

    def _init_sms_channel(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Initialize SMS alert channel (Twilio)."""
        required_fields = ["account_sid", "auth_token", "from_number", "to_number"]
        missing = [f for f in required_fields if f not in config]

        if missing:
            raise ValueError(f"Missing required SMS config fields: {missing}")

        return {
            "type": "sms",
            "account_sid": config["account_sid"],
            "auth_token": config["auth_token"],
            "from_number": config["from_number"],
            "to_number": config["to_number"],
        }

    def _init_webhook_channel(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Initialize webhook alert channel."""
        required_fields = ["url"]
        missing = [f for f in required_fields if f not in config]

        if missing:
            raise ValueError(f"Missing required webhook config fields: {missing}")

        return {
            "type": "webhook",
            "url": config["url"],
            "headers": config.get("headers", {}),
        }

    def _init_telegram_channel(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Initialize Telegram alert channel."""
        required_fields = ["bot_token", "chat_id"]
        missing = [f for f in required_fields if f not in config]

        if missing:
            raise ValueError(f"Missing required Telegram config fields: {missing}")

        return {
            "type": "telegram",
            "bot_token": config["bot_token"],
            "chat_id": config["chat_id"],
            "send_photos": config.get("send_photos", True),
        }

    def should_send_alert(self, alert_id: str) -> bool:
        """
        Check if an alert should be sent (cooldown check).

        Args:
            alert_id: Unique identifier for the alert

        Returns:
            True if the alert should be sent, False if on cooldown
        """
        last_sent = self.alert_history.get(alert_id)

        if last_sent is None:
            return True

        time_since_last = (
            datetime.now().timestamp() - last_sent
        )

        return time_since_last > self.cooldown

    def send(self, alert: Alert):
        """
        Send an alert through all initialized channels.

        Args:
            alert: Alert object to send
        """
        if not self._initialized:
            self.initialize_channels()

        # Check cooldown
        if not self.should_send_alert(alert.alert_id):
            return

        # Prepare alert data
        alert_data = alert.to_dict()
        logger = __import__("loguru").logger

        # Send through each channel
        for channel_name, channel in self.channels.items():
            try:
                self._send_through_channel(channel, alert_data)
            except Exception as e:
                logger.error(f"Failed to send alert via {channel_name}: {e}")

        # Update alert history
        self.alert_history[alert.alert_id] = datetime.now().timestamp()

        logger.info(f"Alert sent: {alert}")

    def _send_through_channel(
        self, channel: Dict[str, Any], alert_data: Dict[str, Any]
    ):
        """Send alert through a specific channel."""
        channel_type = channel["type"]

        if channel_type == "log":
            self._send_log(channel, alert_data)
        elif channel_type == "email":
            self._send_email(channel, alert_data)
        elif channel_type == "sms":
            self._send_sms(channel, alert_data)
        elif channel_type == "webhook":
            self._send_webhook(channel, alert_data)
        elif channel_type == "telegram":
            self._send_telegram(channel, alert_data)

    def _send_log(self, channel: Dict[str, Any], alert_data: Dict[str, Any]):
        """Send alert to log."""
        import logging
        logging.warning(
            f"ALERT: {json.dumps(alert_data, indent=2)}"
        )

    def _send_email(self, channel: Dict[str, Any], alert_data: Dict[str, Any]):
        """Send alert via email."""
        try:
            smtp_server = channel["smtp_server"]
            smtp_port = channel["smtp_port"]
            username = channel["username"]
            password = channel["password"]
            recipients = channel["recipients"]

            # Create message
            msg = MIMEMultipart()
            msg["From"] = username
            msg["To"] = ", ".join(recipients)
            msg["Subject"] = f"[{alert_data['severity'].upper()}] Intrusion Detection"

            # Body
            body = f"""
            Intrusion Detection Alert

            Severity: {alert_data['severity'].upper()}
            Event Type: {alert_data['event_type']}
            Description: {alert_data['description']}
            Timestamp: {alert_data['timestamp']}

            Metadata:
            {json.dumps(alert_data.get('metadata', {}), indent=2)}

            This is an automated alert from the AI-Based Intruder Detector system.
            """

            msg.attach(MIMEText(body, "plain"))

            # Send email
            server = smtplib.SMTP(smtp_server, smtp_port)
            server.starttls()
            server.login(username, password)
            server.send_message(msg)
            server.quit()

        except Exception as e:
            raise e

    def _send_sms(self, channel: Dict[str, Any], alert_data: Dict[str, Any]):
        """Send alert via SMS (Twilio)."""
        try:
            from twilio.rest import Client

            account_sid = channel["account_sid"]
            auth_token = channel["auth_token"]
            from_number = channel["from_number"]
            to_number = channel["to_number"]

            client = Client(account_sid, auth_token)

            message_body = f"[{alert_data['severity'].upper()}] {alert_data['event_type']}: {alert_data['description']}"

            message = client.messages.create(
                body=message_body,
                from_=from_number,
                to=to_number,
            )

            logger = __import__("loguru").logger
            logger.info(f"SMS sent: {message.sid}")

        except ImportError:
            raise ImportError("Twilio not installed. Run: pip install twilio")
        except Exception as e:
            raise e

    def _send_webhook(self, channel: Dict[str, Any], alert_data: Dict[str, Any]):
        """Send alert via webhook."""
        try:
            url = channel["url"]
            headers = channel.get("headers", {})

            response = requests.post(
                url,
                json=alert_data,
                headers=headers,
                timeout=10,
            )

            if response.status_code >= 400:
                raise Exception(
                    f"Webhook returned status {response.status_code}: {response.text}"
                )

        except requests.exceptions.Timeout:
            raise Exception("Webhook request timed out")
        except Exception as e:
            raise e

    def _send_telegram(self, channel: Dict[str, Any], alert_data: Dict[str, Any]):
        """Send alert via Telegram Bot API."""
        try:
            bot_token = channel["bot_token"]
            chat_id = channel["chat_id"]
            send_photos = channel.get("send_photos", True)

            # Format the message
            severity_emoji = {
                "info": "ℹ️",
                "warning": "⚠️",
                "critical": "🚨"
            }
            emoji = severity_emoji.get(alert_data.get("severity", "info"), "ℹ️")

            message = (
                f"{emoji} <b>Intrusion Detection Alert</b>\n\n"
                f"<b>Severity:</b> {alert_data['severity'].upper()}\n"
                f"<b>Event:</b> {alert_data['event_type']}\n"
                f"<b>Description:</b> {alert_data['description']}\n"
                f"<b>Time:</b> {alert_data['timestamp']}"
            )

            # Send text message
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            response = requests.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": message,
                    "parse_mode": "HTML",
                },
                timeout=10,
            )

            if response.status_code >= 400:
                raise Exception(
                    f"Telegram API error {response.status_code}: {response.text}"
                )

            # Optionally send photo if available in metadata
            if send_photos and "metadata" in alert_data:
                metadata = alert_data["metadata"]
                if "snapshot_path" in metadata:
                    self._send_telegram_photo(bot_token, chat_id, metadata["snapshot_path"])
                elif "image_base64" in metadata:
                    self._send_telegram_photo_base64(bot_token, chat_id, metadata["image_base64"])

        except requests.exceptions.Timeout:
            raise Exception("Telegram request timed out")
        except Exception as e:
            raise e

    def _send_telegram_photo(self, bot_token: str, chat_id: str, photo_path: str):
        """Send a photo file to Telegram."""
        try:
            url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
            with open(photo_path, "rb") as photo_file:
                files = {"photo": photo_file}
                data = {"chat_id": chat_id, "caption": "Intrusion detection snapshot"}
                response = requests.post(url, files=files, data=data, timeout=10)

            if response.status_code >= 400:
                raise Exception(
                    f"Telegram photo error {response.status_code}: {response.text}"
                )

        except Exception as e:
            raise e

    def _send_telegram_photo_base64(self, bot_token: str, chat_id: str, base64_image: str):
        """Send a base64 encoded image to Telegram."""
        try:
            import base64
            import io

            url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
            image_data = base64.b64decode(base64_image)
            files = {"photo": ("snapshot.jpg", io.BytesIO(image_data), "image/jpeg")}
            data = {"chat_id": chat_id, "caption": "Intrusion detection snapshot"}
            response = requests.post(url, files=files, data=data, timeout=10)

            if response.status_code >= 400:
                raise Exception(
                    f"Telegram photo error {response.status_code}: {response.text}"
                )

        except Exception as e:
            raise e

    def create_alert(
        self,
        event_type: str,
        severity: str,
        description: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Alert:
        """
        Create a new alert.

        Args:
            event_type: Type of event detected
            severity: Severity level ('info', 'warning', 'critical')
            description: Human-readable description
            metadata: Additional metadata

        Returns:
            Alert object
        """
        import uuid

        alert_id = str(uuid.uuid4())
        timestamp = datetime.now()

        return Alert(
            alert_id=alert_id,
            timestamp=timestamp,
            severity=severity,
            event_type=event_type,
            description=description,
            metadata=metadata,
        )


# Global alert system instance
_alert_system: Optional[AlertSystem] = None


def get_alert_system() -> AlertSystem:
    """Get the global alert system instance."""
    global _alert_system
    if _alert_system is None:
        _alert_system = AlertSystem()
    return _alert_system


def send_alert(
    event_type: str,
    severity: str,
    description: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Alert:
    """
    Convenience function to create and send an alert.

    Args:
        event_type: Type of event detected
        severity: Severity level
        description: Human-readable description
        metadata: Additional metadata

    Returns:
        Created alert object
    """
    alert_system = get_alert_system()
    alert = alert_system.create_alert(event_type, severity, description, metadata)
    alert_system.send(alert)
    return alert