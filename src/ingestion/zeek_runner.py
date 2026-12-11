"""
Zeek Runner — src/ingestion/zeek_runner.py

Drives Zeek over a pcap file or a live network interface.
All paths and binary names come from config/config.yaml.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class ZeekRunner:
    """
    Wrapper around the Zeek binary that handles:
    - Single-pcap analysis
    - Live interface capture (limited duration)
    - Log output to a configurable directory

    Parameters
    ----------
    zeek_binary    : Path to the zeek executable (from config)
    zeek_logs_dir  : Directory where Zeek writes *.log files
    scripts_dir    : Optional Zeek local scripts directory
    """

    def __init__(
        self,
        zeek_binary: str = "zeek",
        zeek_logs_dir: str = "data/zeek_logs",
        scripts_dir: Optional[str] = None,
    ) -> None:
        self.zeek_binary = zeek_binary
        self.zeek_logs_dir = Path(zeek_logs_dir)
        self.scripts_dir = Path(scripts_dir) if scripts_dir else None

        self.zeek_logs_dir.mkdir(parents=True, exist_ok=True)
        self._verify_zeek()

    def _verify_zeek(self) -> None:
        """Check that the Zeek binary is accessible."""
        if shutil.which(self.zeek_binary) is None and not Path(self.zeek_binary).exists():
            logger.warning(
                "Zeek binary not found at '%s'. "
                "Set paths.zeek_binary in config.yaml or install Zeek. "
                "See TOOLS_TO_INSTALL.md.",
                self.zeek_binary,
            )
        else:
            result = subprocess.run(
                [self.zeek_binary, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            logger.info("Zeek found: %s", result.stdout.strip() or result.stderr.strip())

    def run_on_pcap(self, pcap_path: str | Path, extra_scripts: list[str] | None = None) -> Path:
        """
        Run Zeek on a pcap file.

        Parameters
        ----------
        pcap_path     : Path to the .pcap or .pcapng file.
        extra_scripts : Additional Zeek script names (e.g. ["local", "protocols/quic"])

        Returns
        -------
        Path to the output log directory.
        """
        pcap_path = Path(pcap_path)
        if not pcap_path.exists():
            raise FileNotFoundError(f"PCAP file not found: {pcap_path}")

        # Use a pcap-specific subdirectory to avoid clobbering previous runs
        out_dir = self.zeek_logs_dir / pcap_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        scripts = extra_scripts or ["local"]
        cmd = [
            self.zeek_binary,
            "-r", str(pcap_path),
            "-C",           # ignore checksum errors
            *scripts,
        ]
        if self.scripts_dir and self.scripts_dir.exists():
            cmd += [f"ZEEKPATH={self.scripts_dir}"]

        logger.info("Running Zeek: %s", " ".join(cmd))
        try:
            result = subprocess.run(
                cmd,
                cwd=str(out_dir),
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                logger.error("Zeek stderr: %s", result.stderr[:2000])
                raise RuntimeError(f"Zeek exited with code {result.returncode}")
            logger.info("Zeek completed. Logs in: %s", out_dir)
        except FileNotFoundError:
            logger.error(
                "Zeek binary '%s' not found. Install Zeek — see TOOLS_TO_INSTALL.md.",
                self.zeek_binary,
            )
            raise

        return out_dir

    def run_live_capture(
        self,
        interface: str,
        duration_s: int = 60,
        extra_scripts: list[str] | None = None,
    ) -> Path:
        """
        Run Zeek on a live network interface for ``duration_s`` seconds.

        Returns
        -------
        Path to the output log directory.
        """
        out_dir = self.zeek_logs_dir / f"live_{interface}"
        out_dir.mkdir(parents=True, exist_ok=True)

        scripts = extra_scripts or ["local"]
        cmd = [
            self.zeek_binary,
            "-i", interface,
            *scripts,
        ]

        logger.info("Starting live Zeek capture on %s for %ds", interface, duration_s)
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(out_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            proc.wait(timeout=duration_s + 10)
            logger.info("Live capture complete. Logs in: %s", out_dir)
        except subprocess.TimeoutExpired:
            proc.terminate()
            logger.info("Zeek capture timed out after %ds — terminating gracefully", duration_s)
        except FileNotFoundError:
            logger.error(
                "Zeek binary '%s' not found. Install Zeek — see TOOLS_TO_INSTALL.md.",
                self.zeek_binary,
            )
            raise

        return out_dir

    def run_tshark_capture(
        self,
        tshark_binary: str,
        interface: str,
        output_pcap: str | Path,
        duration_s: int = 60,
        capture_filter: str = "udp port 443",
    ) -> Path:
        """
        Use tshark to capture traffic to a pcap, then run Zeek on it.
        This is the recommended path on Windows where Zeek live capture
        may not be available natively.

        Parameters
        ----------
        tshark_binary  : Path to tshark executable
        interface      : Network interface name
        output_pcap    : Where to write the captured pcap
        duration_s     : Capture duration in seconds
        capture_filter : BPF filter (default: UDP port 443 for QUIC)

        Returns
        -------
        Path to Zeek log directory.
        """
        output_pcap = Path(output_pcap)
        output_pcap.parent.mkdir(parents=True, exist_ok=True)

        from config_loader import resolve_tshark_binary
        try:
            tshark_binary = resolve_tshark_binary(tshark_binary)
        except Exception:
            pass

        tshark_cmd = [
            tshark_binary,
            "-i", interface,
            "-a", f"duration:{duration_s}",
            "-f", capture_filter,
            "-w", str(output_pcap),
            "-q",
        ]

        logger.info("Running tshark capture: %s", " ".join(tshark_cmd))
        try:
            result = subprocess.run(
                tshark_cmd,
                capture_output=True,
                text=True,
                timeout=duration_s + 30,
            )
            if result.returncode not in (0, 1):  # tshark returns 1 on ctrl-c
                logger.warning("tshark exit code %d: %s", result.returncode, result.stderr[:500])
        except FileNotFoundError:
            logger.error(
                "tshark binary '%s' not found. Install Wireshark — see TOOLS_TO_INSTALL.md.",
                tshark_binary,
            )
            raise

        logger.info("tshark capture saved to %s", output_pcap)
        return self.run_on_pcap(output_pcap)
