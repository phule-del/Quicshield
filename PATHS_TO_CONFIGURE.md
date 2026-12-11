# PATHS TO CONFIGURE — Manual Setup Required

This file lists every value in `config/config.yaml` that **you must configure manually**
before running QUICShield AI. All other values have sensible defaults.

---

## 🔴 CRITICAL — Must set before any run

### 1. Network Interface (for live capture)

```yaml
# config/config.yaml
zeek:
  capture_interface: "eth0"   # ← Change to your actual NIC name
```

**How to find your interface name:**
- **Windows**: `ipconfig` → look for adapter name (e.g. `Wi-Fi`, `Ethernet`)  
- **Linux**: `ip link show` → e.g. `ens33`, `eth0`, `wlan0`  
- **macOS**: `ifconfig` → e.g. `en0`, `en1`

---

### 2. Splunk HEC Token

```yaml
alerting:
  splunk_hec_token: "CHANGE_ME_SPLUNK_HEC_TOKEN"
```

**How to get:**
1. Log into Splunk Web (http://localhost:8000)
2. Settings → Data Inputs → HTTP Event Collector → New Token
3. Name: `quicshield`, Source type: `quicshield:alert`, Index: `quicshield`
4. Copy the generated token and paste above

> **Note**: When using `docker-compose.yml`, the pre-configured token is:  
> `quicshield-hec-token-00000000-0000-0000-0000-000000000000`  
> You do not need to change this for the Docker demo.

---

### 3. Splunk HEC URL

```yaml
alerting:
  splunk_hec_url: "http://localhost:8088/services/collector/event"
```

- Default works for local Docker setup  
- Change to your Splunk server's IP/hostname if using a remote instance

---

## 🟡 Required for Full Feature Extraction

### 4. MaxMind GeoLite2 Databases (free, requires registration)

```yaml
paths:
  geoip_db: "data/external/GeoLite2-City.mmdb"
  asn_db:   "data/external/GeoLite2-ASN.mmdb"
```

**Download steps:**
1. Register at https://www.maxmind.com/en/geolite2/signup
2. Download `GeoLite2-City.mmdb` and `GeoLite2-ASN.mmdb`
3. Place both files in `data/external/`

> Without these files, network-context features will have NaN for geo/ASN columns.
> The pipeline will still run; those features will be dropped or imputed.

---

### 5. Threat Intelligence CSV

```yaml
paths:
  threat_intel_csv: "data/external/threat_intel.csv"
```

Create a CSV with columns: `ip,reputation` (reputation: `malicious`, `suspicious`, `benign`)

Example:
```csv
ip,reputation
1.2.3.4,malicious
5.6.7.8,suspicious
```

A stub is auto-created with 10 sample entries if this file is missing.

---

### 6. VisQUIC Dataset

```yaml
paths:
  visquic_dir: "data/external/visquic"
```

**Download:**
- Source: https://github.com/jpcsmith/visquic (or IEEE DataPort mirror)
- Extract to `data/external/visquic/`
- Expected layout: `visquic/labeled/*.csv` or `visquic/pcaps/*.pcap`

See `docs/decisions.md §DATA` for the exact preprocessing applied.

---

## 🟢 Optional / Nice-to-have

### 7. Zeek Binary Path

```yaml
paths:
  zeek_binary: "zeek"
```

If Zeek is not on your PATH: set the absolute path, e.g. `/opt/zeek/bin/zeek`

### 8. tshark Binary Path

```yaml
paths:
  tshark_binary: "tshark"
```

On Windows with Wireshark installed: `C:\Program Files\Wireshark\tshark.exe`

---

## Environment Variables (alternative to config.yaml)

You may override any config value via environment variables using the prefix
`QUICSHIELD_` and uppercase dot-separated keys, e.g.:

```bash
export QUICSHIELD_ALERTING_SPLUNK_HEC_TOKEN="my-token"
export QUICSHIELD_ZEEK_CAPTURE_INTERFACE="ens33"
```

---

## Quick Check Command

After configuring, run:
```bash
quicshield score --dry-run --pcap data/raw_pcaps/sample.pcap
```

This will validate all paths and print any missing configuration warnings without
actually sending data anywhere.
