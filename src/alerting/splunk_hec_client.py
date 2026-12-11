"""
Splunk HEC Client — src/alerting/splunk_hec_client.py

Sends QUICShield alerts to Splunk via HTTP Event Collector (HEC).
Config-driven URL + token — never hardcoded.
Supports --dry-run mode (writes to file instead of Splunk).
"""
from __future__ import annotations

import json
import logging
import os
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger(__name__)


def resolve_hec_url(configured_url: str | None = None) -> str:
    """
    Resolve the Splunk HEC endpoint URL for the active runtime environment.

    Resolution order:
    1. Environment variable override: `SPLUNK_HEC_URL` or `QUICSHIELD_SPLUNK_HEC_URL`.
    2. Container DNS auto-detection: if configured URL targets localhost / 127.0.0.1
       and the Compose service hostname `splunk` or `quicshield_splunk` is resolvable
       on the network (e.g., inside Docker bridge network `quicshield_net`), rewrites
       localhost to the resolvable service name.
    3. Configured URL (default: http://localhost:8088/services/collector/event).
    """
    env_url = (
        os.environ.get("SPLUNK_HEC_URL")
        or os.environ.get("QUICSHIELD_SPLUNK_HEC_URL")
        or ""
    ).strip()
    if env_url:
        return env_url

    raw_url = (configured_url or "http://localhost:8088/services/collector/event").strip()
    try:
        parsed = urlparse(raw_url)
        hostname = (parsed.hostname or "").lower()
        if hostname in ("localhost", "127.0.0.1"):
            for candidate in ("splunk", "quicshield_splunk"):
                try:
                    socket.gethostbyname(candidate)
                    port_str = f":{parsed.port}" if parsed.port else ""
                    if parsed.username:
                        userinfo = (
                            f"{parsed.username}:{parsed.password}@"
                            if parsed.password
                            else f"{parsed.username}@"
                        )
                    else:
                        userinfo = ""
                    netloc = f"{userinfo}{candidate}{port_str}"
                    return urlunparse(parsed._replace(netloc=netloc))
                except (socket.gaierror, OSError):
                    continue
    except Exception:
        pass

    return raw_url


class SplunkHECClient:
    """
    HTTP Event Collector client for Splunk.

    Parameters
    ----------
    hec_url   : Full HEC endpoint, e.g. http://localhost:8088/services/collector/event
    hec_token : Splunk HEC token
    index     : Splunk index name
    sourcetype: Splunk sourcetype
    dry_run   : If True, write to dry_run_output_path instead of Splunk
    dry_run_output_path : File path for dry-run JSONL output
    timeout_s : HTTP request timeout in seconds
    """

    def __init__(
        self,
        hec_url: str,
        hec_token: str,
        index: str = "quicshield",
        sourcetype: str = "quicshield:alert",
        dry_run: bool = False,
        dry_run_output_path: str | Path = "reports/alerts_sample.jsonl",
        timeout_s: int = 5,
    ) -> None:
        self.hec_url = resolve_hec_url(hec_url)
        self.hec_token = hec_token
        self.index = index
        self.sourcetype = sourcetype
        self.dry_run = dry_run
        self.dry_run_output_path = Path(dry_run_output_path)
        self.timeout_s = timeout_s

        if dry_run:
            self.dry_run_output_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Dry-run mode: alerts will be written to %s", self.dry_run_output_path)
        else:
            logger.info("Splunk HEC client configured for %s (index=%s)", self.hec_url, index)

    @classmethod
    def from_config(cls, config: dict[str, Any], dry_run: bool = False) -> "SplunkHECClient":
        """Create client from master config dict."""
        alerting = config.get("alerting", {})
        paths = config.get("paths", {})
        configured_url = alerting.get("splunk_hec_url", "http://localhost:8088/services/collector/event")
        return cls(
            hec_url=resolve_hec_url(configured_url),
            hec_token=alerting.get("splunk_hec_token", "CHANGE_ME"),
            index=alerting.get("splunk_index", "quicshield"),
            sourcetype=alerting.get("splunk_sourcetype", "quicshield:alert"),
            dry_run=dry_run,
            dry_run_output_path=paths.get("alerts_sample", "reports/alerts_sample.jsonl"),
            timeout_s=alerting.get("hec_timeout_s", 5),
        )

    def send_alert(self, alert_dict: dict[str, Any]) -> bool:
        """
        Send a single alert to Splunk (or dry-run file).

        Parameters
        ----------
        alert_dict : Serialized QUICShieldAlert dict.

        Returns
        -------
        True on success, False on failure.
        """
        if self.dry_run:
            return self._write_dry_run(alert_dict)
        return self._post_to_hec(alert_dict)

    def send_alerts_batch(self, alert_dicts: list[dict[str, Any]]) -> dict[str, int]:
        """
        Send a batch of alerts. Returns {'sent': n, 'failed': m}.
        """
        sent = 0
        failed = 0
        for alert in alert_dicts:
            if self.send_alert(alert):
                sent += 1
            else:
                failed += 1
        logger.info("Batch send complete: %d sent, %d failed", sent, failed)
        return {"sent": sent, "failed": failed}

    def send_event(
        self,
        event_dict: dict[str, Any],
        sourcetype: str | None = None,
    ) -> bool:
        """
        Send a single event with an optional sourcetype override.

        Useful for non-alert events (e.g. baseline window observations)
        that share the same HEC endpoint but require a different sourcetype.

        Parameters
        ----------
        event_dict  : Arbitrary event payload dict.
        sourcetype  : Splunk sourcetype for this event.
                      Defaults to self.sourcetype when not provided.
        """
        effective_sourcetype = sourcetype or self.sourcetype
        if self.dry_run:
            return self._write_dry_run(event_dict)
        try:
            import requests
            payload = {
                "index": self.index,
                "sourcetype": effective_sourcetype,
                "event": event_dict,
            }
            headers = {
                "Authorization": f"Splunk {self.hec_token}",
                "Content-Type": "application/json",
            }
            response = requests.post(
                self.hec_url,
                json=payload,
                headers=headers,
                timeout=self.timeout_s,
                verify=False,
            )
            if response.status_code == 200:
                return True
            else:
                logger.warning("Splunk HEC returned %d for event: %s", response.status_code, response.text[:200])
                return False
        except Exception as exc:
            logger.error("Failed to send event to Splunk: %s", exc)
            return False


    def _post_to_hec(self, alert_dict: dict[str, Any]) -> bool:
        """POST to Splunk HEC endpoint."""
        try:
            import requests  # lazy import

            payload = {
                "index": self.index,
                "sourcetype": self.sourcetype,
                "event": alert_dict,
            }
            headers = {
                "Authorization": f"Splunk {self.hec_token}",
                "Content-Type": "application/json",
            }
            response = requests.post(
                self.hec_url,
                json=payload,
                headers=headers,
                timeout=self.timeout_s,
                verify=False,   # HEC often uses self-signed certs in demos
            )
            if response.status_code == 200:
                logger.debug("Alert sent to Splunk: %s", alert_dict.get("conn_id", ""))
                return True
            else:
                logger.warning(
                    "Splunk HEC returned %d: %s",
                    response.status_code, response.text[:200],
                )
                return False
        except Exception as exc:
            logger.error("Failed to send alert to Splunk: %s", exc)
            return False

    def _write_dry_run(self, alert_dict: dict[str, Any]) -> bool:
        """Append alert as JSONL to dry-run output file."""
        try:
            with open(self.dry_run_output_path, "a") as fh:
                fh.write(json.dumps(alert_dict) + "\n")
            logger.debug("Dry-run alert written for conn_id=%s", alert_dict.get("conn_id", ""))
            return True
        except Exception as exc:
            logger.error("Failed to write dry-run alert: %s", exc)
            return False

    def test_connectivity(self) -> bool:
        """
        Ping the Splunk HEC endpoint to verify connectivity.
        Returns True if Splunk responds.
        """
        if self.dry_run:
            logger.info("Dry-run mode — skipping connectivity test")
            return True
        try:
            import requests
            test_url = self.hec_url.replace("/event", "/health")
            resp = requests.get(test_url, timeout=self.timeout_s, verify=False)
            logger.info("Splunk HEC health: %d", resp.status_code)
            return resp.status_code == 200
        except Exception as exc:
            logger.warning("Splunk connectivity check failed: %s", exc)
            return False
