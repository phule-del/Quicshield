# TOOLS TO INSTALL — Manual Installation Required

This file lists every external tool that must be installed before running QUICShield AI.
All Python dependencies are handled by `requirements.txt` / `environment.yml`.
This file covers OS-level tools only.

---

## 1. Zeek Network Security Monitor (v6.x)

Zeek is the primary QUIC metadata extractor.

### Ubuntu / Debian
```bash
# Add Zeek repository
echo 'deb http://download.opensuse.org/repositories/security:/zeek/xUbuntu_22.04/ /' \
    | sudo tee /etc/apt/sources.list.d/zeek.list

wget -nv "https://download.opensuse.org/repositories/security:zeek/xUbuntu_22.04/Release.key" \
    -O /etc/apt/trusted.gpg.d/zeek.asc

sudo apt-get update
sudo apt-get install -y zeek

# Add to PATH
echo 'export PATH=/opt/zeek/bin:$PATH' >> ~/.bashrc
source ~/.bashrc

# Verify
zeek --version
```

### CentOS / RHEL / Rocky Linux
```bash
sudo yum install -y zeek
# or from opensuse repo — check https://software.opensuse.org//download.html?project=security%3Ageek&package=zeek
```

### macOS
```bash
brew install zeek
```

### Windows
Zeek does not run natively on Windows. Use one of:
- **WSL2** (Ubuntu 22.04): follow the Ubuntu steps above inside WSL2
- **Docker**: Use the provided `Dockerfile` which installs Zeek automatically

> ⚠️ For the demo on Windows, use `docker compose up` — Zeek runs in the container.

---

## 2. tshark (Wireshark CLI)

tshark is used for live packet capture and pcap conversion.

### Ubuntu / Debian
```bash
sudo apt-get install -y tshark

# Allow non-root capture (add yourself to wireshark group)
sudo dpkg-reconfigure wireshark-common  # Choose "Yes"
sudo usermod -aG wireshark $USER
newgrp wireshark

# Verify
tshark --version
```

### macOS
```bash
brew install wireshark
```

### Windows
1. Download Wireshark from https://www.wireshark.org/download.html
2. Run the installer — it includes tshark automatically
3. Ensure `C:\Program Files\Wireshark\` is on your PATH, or update `config.yaml`:
   ```yaml
   paths:
     tshark_binary: "C:/Program Files/Wireshark/tshark.exe"
   ```

> Verify: `tshark --version`

---

## 3. libpcap / libmaxminddb (C libraries, for Python bindings)

### Ubuntu / Debian
```bash
sudo apt-get install -y libpcap-dev libmaxminddb-dev
```

### macOS
```bash
brew install libpcap libmaxminddb
```

### Windows
These are bundled with Wireshark and WinPcap/Npcap:
- Install **Npcap** from https://npcap.com/#download

---

## 4. Npcap (Windows packet capture driver)

Required on Windows for live packet capture.

1. Download: https://npcap.com/#download
2. Run the installer
3. Enable "WinPcap API-compatible mode" during install

---

## 5. Docker + Docker Compose (optional, for containerized demo)

### Windows
1. Install **Docker Desktop**: https://www.docker.com/products/docker-desktop/
2. Enable WSL2 integration in Docker Desktop settings
3. Verify: `docker --version` and `docker compose version`

### Ubuntu
```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker

# Docker Compose plugin
sudo apt-get install -y docker-compose-plugin

# Verify
docker compose version
```

---

## 6. MaxMind GeoLite2 Databases (offline geo/ASN lookup)

Required for `network_context_features.py`.

```bash
# Option A: Manual download
# 1. Sign up at https://www.maxmind.com/en/geolite2/signup (free)
# 2. Download GeoLite2-City.mmdb and GeoLite2-ASN.mmdb
# 3. Place in data/external/

# Option B: geoipupdate tool (recommended for CI)
sudo apt-get install -y geoipupdate

# Configure /etc/GeoIP.conf with your MaxMind account credentials
# Then run:
sudo geoipupdate
```

---

## 7. Zeek QUIC Plugin (if using Zeek < 6.0)

Zeek 6.0+ includes native QUIC support. For older versions:

```bash
zkg install zeek/zeek-quic
```

Verify QUIC support:
```bash
zeek -e 'print Zeek::zeek_version();'
# Should be 6.x.x — then native QUIC is available
```

---

## Verification Checklist

Run these to confirm everything is installed:

```bash
zeek --version          # Zeek 6.x.x
tshark --version        # TShark 3.x or 4.x
docker --version        # Docker 24+
docker compose version  # Docker Compose v2.x
python --version        # Python 3.10+
pip show xgboost        # xgboost 2.x
pip show shap           # shap 0.43+
pip show zat            # zat 0.4+
```

---

## Post-Install: Verify Zeek QUIC Parsing

```bash
# Download a sample QUIC pcap for testing
# (e.g., from Wireshark sample captures: https://wiki.wireshark.org/SampleCaptures)

zeek -r data/raw_pcaps/sample_quic.pcap local
ls *.log   # Should see: conn.log, ssl.log, quic.log (if Zeek 6+)
```
