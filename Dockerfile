FROM python:3.10-slim

LABEL maintainer="QUICShield AI Team <quicshield@nmims.edu>"
LABEL description="QUICShield AI - Encrypted QUIC/HTTP-3 Traffic Fingerprinting"

# ── System dependencies ─────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    gnupg \
    ca-certificates \
    libpcap-dev \
    tshark \
    cmake \
    make \
    g++ \
    flex \
    bison \
    libssl-dev \
    zlib1g-dev \
    libmaxminddb-dev \
    python3-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# ── Install Zeek (from Zeek apt repository) ──────────────────────────────────
# NOTE: See TOOLS_TO_INSTALL.md for manual install instructions.
# The following installs Zeek 6.x on Debian/Ubuntu-based images.
RUN echo 'deb http://download.opensuse.org/repositories/security:/zeek/Debian_12/ /' \
        > /etc/apt/sources.list.d/zeek.list \
    && wget -nv "https://download.opensuse.org/repositories/security:zeek/Debian_12/Release.key" \
        -O /etc/apt/trusted.gpg.d/zeek.asc \
    && apt-get update \
    && apt-get install -y --no-install-recommends zeek \
    && rm -rf /var/lib/apt/lists/*

# Add Zeek to PATH
ENV PATH="/opt/zeek/bin:${PATH}"

# ── Python dependencies ──────────────────────────────────────────────────────
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project source ──────────────────────────────────────────────────────
COPY . .

# Install the package in editable mode so `quicshield` CLI is available
RUN pip install --no-cache-dir -e .

# ── Create required directories ──────────────────────────────────────────────
RUN mkdir -p \
    data/raw_pcaps \
    data/zeek_logs \
    data/processed \
    data/external/visquic \
    reports/figures \
    reports/tables \
    logs

# ── Non-root user ────────────────────────────────────────────────────────────
RUN groupadd -r quicshield && useradd -r -g quicshield quicshield \
    && (usermod -a -G wireshark quicshield 2>/dev/null || true) \
    && chown -R quicshield:quicshield /app
USER quicshield

# ── Entry point ──────────────────────────────────────────────────────────────
EXPOSE 8080
CMD ["quicshield", "--help"]
