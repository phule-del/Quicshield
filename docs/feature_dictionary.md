# QUICShield AI — Feature Dictionary

> Auto-generated from `src/features/feature_registry.py`. Do not edit manually.

Total features: **61**  
Groups: **behavior, fingerprint, network_context**

---

## Fingerprint Features (26)

| Feature Name | dtype | Description |
|---|---|---|
| `ja3_hash` | `object` | JA3-style MD5 hash derived from TLS ClientHello (cipher suites, extensions, groups) |
| `ja3s_hash` | `object` | JA3S-style MD5 hash derived from TLS ServerHello (cipher suite chosen, extensions) |
| `ja4_hash` | `object` | JA4 fingerprint: TLS version + cipher count + ext count + ALPN + sorted extensions |
| `cipher_suite_count` | `int64` | Number of cipher suites advertised in ClientHello |
| `tls_extension_count` | `int64` | Number of TLS extensions present in ClientHello |
| `supported_groups_hash` | `object` | Hash of the supported elliptic-curve groups list (indicates TLS stack identity) |
| `alpn_offered` | `object` | Comma-joined list of ALPN protocol IDs offered (e.g. 'h3,h3-29,hq-interop') |
| `quic_version` | `object` | Negotiated QUIC version (e.g. '0x00000001' for RFC 9000, '0xff00001d' for draft-29) |
| `quic_initial_max_data` | `float64` | QUIC transport param: initial_max_data (connection-level flow control limit, bytes) |
| `quic_initial_max_stream_data_bidi_local` | `float64` | QUIC transport param: initial_max_stream_data_bidi_local |
| `quic_initial_max_stream_data_bidi_remote` | `float64` | QUIC transport param: initial_max_stream_data_bidi_remote |
| `quic_initial_max_stream_data_uni` | `float64` | QUIC transport param: initial_max_stream_data_uni |
| `quic_initial_max_streams_bidi` | `float64` | QUIC transport param: initial_max_streams_bidi |
| `quic_initial_max_streams_uni` | `float64` | QUIC transport param: initial_max_streams_uni |
| `quic_max_idle_timeout` | `float64` | QUIC transport param: max_idle_timeout (ms) |
| `quic_max_udp_payload_size` | `float64` | QUIC transport param: max_udp_payload_size (bytes) |
| `quic_active_connection_id_limit` | `float64` | QUIC transport param: active_connection_id_limit (number of CIDs peer will accept) |
| `quic_ack_delay_exponent` | `float64` | QUIC transport param: ack_delay_exponent |
| `quic_disable_active_migration` | `int64` | QUIC transport param: disable_active_migration flag (1=disabled, 0=allowed) |
| `initial_packet_size` | `float64` | Size of the first QUIC Initial packet (bytes); reflects client padding behavior |
| `padding_pattern_ratio` | `float64` | Ratio of padding frames to total bytes in Initial packets |
| `sni_present` | `int64` | Whether SNI (server_name) extension is present in ClientHello (1/0) |
| `sni_entropy` | `float64` | Shannon entropy of the SNI hostname string (high = potentially DGA) |
| `sni_length` | `int64` | Character length of the SNI hostname |
| `cert_chain_length` | `float64` | Number of certificates in the presented chain (from x509.log) |
| `cert_self_signed` | `int64` | Whether the leaf certificate is self-signed (1/0) |

---

## Behavior Features (25)

| Feature Name | dtype | Description |
|---|---|---|
| `flow_duration` | `float64` | Total flow duration from first to last observed packet (seconds) |
| `total_bytes` | `float64` | Total bytes transferred (orig + resp) across the connection |
| `total_packets` | `float64` | Total packet count (orig + resp) across the connection |
| `bytes_per_packet` | `float64` | Mean payload size per packet (total_bytes / total_packets) |
| `packets_per_second` | `float64` | Mean packet rate (total_packets / flow_duration) |
| `iat_mean` | `float64` | Mean inter-arrival time between consecutive packets (ms) |
| `iat_std` | `float64` | Standard deviation of inter-arrival time (ms) |
| `iat_skew` | `float64` | Skewness of the inter-arrival time distribution |
| `burstiness_index` | `float64` | Burstiness = (iat_std - iat_mean) / (iat_std + iat_mean); range [-1, 1] |
| `upload_download_ratio` | `float64` | Ratio of orig bytes to resp bytes (log-scaled); asymmetry indicates exfil/download |
| `stream_count` | `float64` | Number of HTTP/3 streams multiplexed per QUIC connection |
| `idle_period_count` | `int64` | Number of distinct idle periods (gaps > 1s between packets) within the flow |
| `max_idle_gap_s` | `float64` | Length of the longest idle gap (seconds) |
| `retransmission_rate` | `float64` | Inferred packet retransmission / loss rate from Zeek conn.log state info |
| `orig_bytes` | `float64` | Total bytes sent by the originator (client side) |
| `resp_bytes` | `float64` | Total bytes sent by the responder (server side) |
| `orig_pkts` | `float64` | Total packets sent by the originator |
| `resp_pkts` | `float64` | Total packets sent by the responder |
| `migration_count` | `int64` | Number of QUIC connection migration events (path/IP changes) observed |
| `migration_frequency` | `float64` | Rate of connection migrations per second of flow duration |
| `time_between_migrations` | `float64` | Mean time (seconds) between consecutive connection migration events |
| `rapid_migration_flag` | `int64` | Binary flag: 1 if migration_frequency exceeds anomaly threshold |
| `zero_rtt_ratio` | `float64` | Fraction of connection bytes sent in 0-RTT packets vs total bytes |
| `zero_rtt_burst_rate` | `float64` | Peak rate of 0-RTT packet arrivals (packets per second in max burst window) |
| `zero_rtt_reset_flag` | `int64` | Binary flag: 1 if a 0-RTT burst was immediately followed by a connection reset |

---

## Network Context Features (10)

| Feature Name | dtype | Description |
|---|---|---|
| `dst_asn` | `float64` | Autonomous System Number of the destination IP (offline GeoLite2-ASN lookup) |
| `dst_port` | `int64` | Destination UDP port (443 = standard QUIC; others = non-standard / suspicious) |
| `dst_country` | `object` | ISO-3166-1 alpha-2 country code of destination IP (offline GeoLite2 lookup) |
| `time_of_day_bucket` | `int64` | Hour-of-day bucket (0–23) at which the connection was established |
| `day_of_week` | `int64` | Day-of-week (0=Monday … 6=Sunday) when connection was established |
| `is_weekend` | `int64` | Binary flag: 1 if connection occurred on Saturday or Sunday |
| `src_host_conn_zscore` | `float64` | Z-score of this source host's rolling 24h connection count vs its own baseline |
| `dst_ip_threat_flag` | `int64` | Threat-intel reputation flag: 0=benign, 1=suspicious, 2=malicious (static CSV lookup) |
| `is_novel_src_dst_pair` | `int64` | Binary flag: 1 if this src-IP→dst-IP pair has never appeared in org history |
| `dst_is_cdn` | `int64` | Binary flag: 1 if destination ASN belongs to a known CDN (Cloudflare, Fastly, etc.) |
