# Mathematical Foundations of the QuicShield Architecture

**Document Class**: Theoretical and Mathematical Formulation  
**Target Project**: QuicShield AI  
**Author**: Antigravity Cybersecurity and Machine Learning Research Division  
**Date**: October 2026  

---

## 1. Notation and Mathematical Conventions

Throughout this document, the following mathematical notation is adopted:
- $\mathbb{R}, \mathbb{N}$: The sets of real numbers and positive integers.
- $\mathbf{x} \in \mathbb{R}^D$: A $D$-dimensional real-valued feature vector.
- $\mathbf{X} \in \mathbb{R}^{N \times D}$: A data matrix of $N$ observations across $D$ features.
- $y \in \{0, 1, 2\}$: Categorical ground-truth class labels corresponding to `benign` (0), `malicious` (1), and `suspicious` (2) under canonical alphabetical label encoding.
- $\mathcal{N}(\mathbf{x} | \boldsymbol{\mu}, \boldsymbol{\Sigma})$: Multivariate Gaussian probability density function with mean vector $\boldsymbol{\mu}$ and covariance matrix $\boldsymbol{\Sigma}$.
- $\text{Beta}(\alpha, \beta)$: Beta probability density function with shape parameters $\alpha, \beta > 0$.
- $\mathbb{E}[\cdot], \mathbb{V}[\cdot]$: Expectation and variance operators.
- $\Phi(\cdot)$: Standard normal cumulative distribution function (CDF).

---

## 2. Traffic Representation and Feature Vector Space

A monitored network flow $\mathcal{F}$ represents a sequence of packets exchanged between a client and server sharing a common transport identifier (either a four-tuple or a QUIC Connection ID). 

We formalize flow $\mathcal{F}$ as a structured packet tuple stream:
$$\mathcal{F} = \{(t_k, \ell_k, d_k, p_k)\}_{k=1}^K$$
where $t_k \in \mathbb{R}_{\ge 0}$ denotes the packet arrival epoch (timestamp), $\ell_k \in \mathbb{N}$ denotes the wire packet length in bytes, $d_k \in \{0, 1\}$ denotes directionality ($0 = \text{orig} \to \text{resp}$, $1 = \text{resp} \to \text{orig}$), and $p_k \in \{0, 1\}$ denotes a boolean predicate confirming whether packet $k$ is a valid QUIC datagram.

The raw flow $\mathcal{F}$ is mapped into a composite feature vector $\mathbf{x} \in \mathcal{X}$:
$$\mathbf{x} = \left[ \mathbf{x}_{\text{fp}}^\top, \, \mathbf{x}_{\text{beh}}^\top, \, \mathbf{x}_{\text{ctx}}^\top \right]^\top \in \mathbb{R}^{D}$$
where the feature spaces correspond to:
1. **Fingerprint Subspace** ($\mathbf{x}_{\text{fp}} \in \mathbb{R}^{D_{\text{fp}}}$): Cryptographic and transport-layer negotiation parameters extracted from unencrypted Initial/Handshake frames.
2. **Behavior Subspace** ($\mathbf{x}_{\text{beh}} \in \mathbb{R}^{D_{\text{beh}}}$): Temporal, volumetric, directional, and protocol-specific event dynamics.
3. **Network Context Subspace** ($\mathbf{x}_{\text{ctx}} \in \mathbb{R}^{D_{\text{ctx}}}$): Environmental, topological, geographic, and historical host baseline parameters.

In the verified project implementation:
$$D_{\text{fp}} = 20, \quad D_{\text{beh}} = 25, \quad D_{\text{ctx}} = 9 \implies D = 54 \text{ numerical features}$$
(Seven string/hash features registered in `feature_registry.py` are filtered out prior to numerical model inference).

---

## 3. Mathematical Formulation of Statistical Features

### 3.1 Inter-Arrival Time (IAT) Dynamics
Let $\Delta t_k = t_k - t_{k-1}$ for $k \in \{2, \dots, K\}$ denote the consecutive packet inter-arrival times.
The sample mean ($\mu_{\text{iat}}$) and sample variance ($\sigma_{\text{iat}}^2$) are given by:
$$\mu_{\text{iat}} = \frac{1}{K-1} \sum_{k=2}^K \Delta t_k, \quad \sigma_{\text{iat}}^2 = \frac{1}{K-2} \sum_{k=2}^K (\Delta t_k - \mu_{\text{iat}})^2$$

When per-packet timestamps are unavailable (e.g., standard Zeek `conn.log` ingestion without `packet.log`), the mean IAT is approximated from the aggregate connection duration $T = t_K - t_1$ and total packet count $K$:
$$\tilde{\mu}_{\text{iat}} = \frac{T \times 1000}{K} \quad (\text{in milliseconds})$$

### 3.2 Burstiness Index
The **Burstiness Index** $B \in [-1, 1]$ characterizes the temporal regularity of packet arrivals:
$$B = \frac{\sigma_{\text{iat}} - \mu_{\text{iat}}}{\sigma_{\text{iat}} + \mu_{\text{iat}}}$$
- $B = 1$: Maximum burstiness (extreme cluster arrivals separated by long idle gaps).
- $B = 0$: Exponentially distributed arrivals conforming to a Poisson point process ($\sigma_{\text{iat}} = \mu_{\text{iat}}$).
- $B = -1$: Perfectly periodic, deterministic packet arrivals ($\sigma_{\text{iat}} = 0$).

### 3.3 Directional Volumetric Ratios
Let $L_{\text{orig}} = \sum_{k: d_k=0} \ell_k$ and $L_{\text{resp}} = \sum_{k: d_k=1} \ell_k$ denote the total bytes transmitted by originator and responder, respectively. The log-scaled upload-to-download asymmetry ratio is defined as:
$$R_{\text{dir}} = \ln(1 + L_{\text{orig}}) - \ln(1 + L_{\text{resp}})$$
Large positive values of $R_{\text{dir}}$ signify bulk outbound exfiltration, whereas large negative values reflect bulk inbound downloading.

### 3.4 Shannon Entropy of Handshake Hostnames
Let $S = (c_1, c_2, \dots, c_m)$ denote the Server Name Indication (SNI) string. Let $\mathcal{A}$ denote the character alphabet present in $S$, and let $p(c) = \frac{1}{m} \sum_{j=1}^m \mathbb{I}(c_j = c)$ denote the empirical probability of character $c$. The Shannon entropy $H(S)$ is:
$$H(S) = - \sum_{c \in \mathcal{A}} p(c) \log_2 p(c)$$
High entropy ($H(S) > 3.5$) serves as an indicator of algorithmically generated domains (DGA) used in automated C2 infrastructures.

### 3.5 QUIC Protocol Abuse Formulations
- **Migration Frequency**: Let $M \in \mathbb{N}_0$ denote the count of observed connection migration events occurring across connection duration $T$. The migration frequency is:
  $$\lambda_{\text{mig}} = \frac{M}{\max(T, \epsilon)}$$
  A binary indicator flags rapid migration:
  $$\mathbb{I}_{\text{rapid\_mig}} = \mathbb{I}\left( \lambda_{\text{mig}} \ge 0.5 \text{ migrations/s} \right)$$

- **0-RTT Replay Ratio**: Let $L_{\text{0rtt}}$ denote the volume of bytes transmitted within 0-RTT early data frames:
  $$r_{\text{0rtt}} = \frac{L_{\text{0rtt}}}{L_{\text{orig}} + L_{\text{resp}} + \epsilon}$$
  A 0-RTT reset anomaly flag is triggered if early data is observed and the connection state terminates abnormally:
  $$\mathbb{I}_{\text{0rtt\_reset}} = \mathbb{I}\left( r_{\text{0rtt}} > 0 \land \text{State} \in \{\text{RSTO}, \text{RSTR}, \text{S0}\} \right)$$

---

## 4. Tier 1: Global Supervised Detection Theory (XGBoost)

Tier 1 implements a multi-class gradient boosted decision tree ensemble (Chen & Guestrin, 2016) [35] trained to minimize the regularized multi-class log-loss over the feature space $\mathbf{x} \in \mathbb{R}^{54}$.

### 4.1 Regularized Objective Formulation
At boosting iteration $t$, the objective function to minimize across $n$ samples is:
$$\mathcal{L}^{(t)} = \sum_{i=1}^n l\left(y_i, \, \hat{\mathbf{y}}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \Omega(f_t)$$
where $l(\cdot)$ is the multi-class cross-entropy loss, $f_t(\mathbf{x})$ is the newly added decision tree, and $\Omega(f)$ is the model complexity regularization term penalizing tree depth and leaf weights:
$$\Omega(f_t) = \gamma T_m + \frac{1}{2} \lambda \sum_{j=1}^{T_m} w_j^2 + \alpha \sum_{j=1}^{T_m} |w_j|$$
where $T_m$ is the number of terminal leaves, $w_j$ represents leaf weights, $\gamma$ is the minimum split loss threshold, and $\lambda, \alpha$ are $L_2$ and $L_1$ regularization hyperparameters.

### 4.2 Second-Order Taylor Expansion
Using the second-order expansion around the previous prediction $\hat{\mathbf{y}}_i^{(t-1)}$:
$$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^n \left[ l\left(y_i, \hat{\mathbf{y}}_i^{(t-1)}\right) + g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \Omega(f_t)$$
where the first- and second-order gradients are:
$$g_i = \partial_{\hat{y}^{(t-1)}} l(y_i, \hat{y}^{(t-1)}), \quad h_i = \partial_{\hat{y}^{(t-1)}}^2 l(y_i, \hat{y}^{(t-1)})$$

### 4.3 Multiclass Softmax Output
For class $k \in \{0, 1, 2\}$:
$$P(Y = k | \mathbf{x}) = \frac{\exp(z_k(\mathbf{x}))}{\sum_{j=0}^2 \exp(z_j(\mathbf{x}))}$$
where $z_k(\mathbf{x}) = \sum_{t=1}^T f_{t, k}(\mathbf{x})$ is the accumulated raw margin score for class $k$.

---

## 5. Tier 2: Local Unsupervised Anomaly Detection Theory (BGMM)

Tier 2 models the unlabelled, organization-specific background traffic distribution using a **Bayesian Gaussian Mixture Model (BGMM)** governed by a **Dirichlet Process (DP)** stick-breaking prior.

### 5.1 Generative Model with Stick-Breaking Construction
An observation $\mathbf{x}_i \in \mathbb{R}^d$ (drawn from behavior and context features) is generated according to:
$$p(\mathbf{x}_i | \boldsymbol{\pi}, \boldsymbol{\mu}, \boldsymbol{\Lambda}) = \sum_{k=1}^K \pi_k \mathcal{N}\left(\mathbf{x}_i \middle| \boldsymbol{\mu}_k, \boldsymbol{\Lambda}_k^{-1}\right)$$
where $K$ represents a truncation upper bound on the number of mixture components (in QuicShield, $K=10$), and $\boldsymbol{\Lambda}_k = \boldsymbol{\Sigma}_k^{-1}$ is the precision matrix.

The mixture weights $\boldsymbol{\pi} = (\pi_1, \dots, \pi_K)$ follow the Sethuraman stick-breaking prior:
$$\pi_k(\mathbf{v}) = v_k \prod_{j=1}^{k-1} (1 - v_j), \quad v_k \sim \text{Beta}(1, \alpha_0)$$
where $\alpha_0 > 0$ is the concentration parameter (`weight_concentration_prior=0.01`).

### 5.2 Conjugate Priors
The parameters of each Gaussian component are endowed with conjugate Gaussian-Wishart priors:
$$p(\boldsymbol{\mu}_k, \boldsymbol{\Lambda}_k) = \mathcal{N}\left(\boldsymbol{\mu}_k \middle| \mathbf{m}_0, (\beta_0 \boldsymbol{\Lambda}_k)^{-1}\right) \mathcal{W}\left(\boldsymbol{\Lambda}_k \middle| \mathbf{W}_0, \nu_0\right)$$
where $\mathbf{m}_0$ is the prior mean, $\beta_0$ is the precision scaling factor, $\mathbf{W}_0$ is the scale matrix, and $\nu_0$ denotes degrees of freedom.

### 5.3 Variational Inference and Evidence Lower Bound (ELBO)
Because the true posterior $p(\mathbf{Z}, \mathbf{v}, \boldsymbol{\mu}, \boldsymbol{\Lambda} | \mathbf{X})$ is analytically intractable, we optimize the variational distribution $q(\cdot)$ under a mean-field factorization:
$$q(\mathbf{Z}, \mathbf{v}, \boldsymbol{\mu}, \boldsymbol{\Lambda}) = q(\mathbf{Z}) q(\mathbf{v}) \prod_{k=1}^K q(\boldsymbol{\mu}_k, \boldsymbol{\Lambda}_k)$$
Variational optimization maximizes the Evidence Lower Bound ($\text{ELBO}$):
$$\text{ELBO}(q) = \mathbb{E}_q \left[ \ln p(\mathbf{X}, \mathbf{Z}, \mathbf{v}, \boldsymbol{\mu}, \boldsymbol{\Lambda}) \right] - \mathbb{E}_q \left[ \ln q(\mathbf{Z}, \mathbf{v}, \boldsymbol{\mu}, \boldsymbol{\Lambda}) \right]$$

### 5.4 Mapping Log-Likelihood to Anomaly Score
Given an observation $\mathbf{x}^*$, the model evaluates the marginal log-likelihood under the variational posterior:
$$\ell(\mathbf{x}^*) = \ln p(\mathbf{x}^* | \hat{\boldsymbol{\pi}}, \hat{\boldsymbol{\mu}}, \hat{\boldsymbol{\Sigma}})$$
To transform unbounded log-likelihoods into a bounded anomaly score $s_{\text{t2}} \in [0, 1]$, QuicShield standardizes $\ell(\mathbf{x}^*)$ against the empirical mean ($\mu_{\text{ll}}$) and standard deviation ($\sigma_{\text{ll}}$) computed over the organization's training baseline:
$$z_{\text{ll}}(\mathbf{x}^*) = \frac{\mu_{\text{ll}} - \ell(\mathbf{x}^*)}{\sigma_{\text{ll}}}$$
The Tier-2 anomaly score $s_{\text{t2}}$ is computed via the standard normal CDF:
$$s_{\text{t2}}(\mathbf{x}^*) = \Phi\left( z_{\text{ll}}(\mathbf{x}^*) \right) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{z_{\text{ll}}(\mathbf{x}^*)} e^{-\frac{u^2}{2}} du$$
- As $\ell(\mathbf{x}^*) \to -\infty$ (extreme low-probability outlier), $z_{\text{ll}} \to +\infty$ and $s_{\text{t2}} \to 1.0$.
- For typical baseline traffic ($\ell(\mathbf{x}^*) \approx \mu_{\text{ll}}$), $z_{\text{ll}} \approx 0$ and $s_{\text{t2}} \approx 0.5$.

---

## 6. Mathematical Theory of the Bayesian Confidence Layer

The decision layer fuses predictions from Tier 1, Tier 2, and QUIC-specific flags using a **Beta-Binomial Bayesian** formulation.

### 6.1 Linear Evidence Signal Accumulation
Let $P_{\text{mal}}$ and $P_{\text{sus}}$ denote the calibrated Tier-1 class probabilities, $s_{\text{t2}}$ denote the Tier-2 anomaly score, and $\mathbb{I}_{\text{mig}}, \mathbb{I}_{\text{0rtt}}$ denote binary QUIC abuse flags.
The combined evidence $E \in [0, 1]$ is defined as:
$$E = w_1 P_{\text{mal}} + w_2 P_{\text{sus}} + w_3 s_{\text{t2}} + w_4 \min\left(0.10(\mathbb{I}_{\text{mig}} + \mathbb{I}_{\text{0rtt}}), \, 1.0\right)$$
where the implementation weights are parameterized as:
$$w_1 = 0.50, \quad w_2 = 0.20, \quad w_3 = 0.20, \quad w_4 = 0.10 \implies \sum_{j=1}^4 w_j = 1.0$$
The computed evidence is strictly clamped:
$$E \leftarrow \max(0.0, \, \min(1.0, \, E))$$

### 6.2 Fractional Soft Bayesian Update
Let the latent maliciousness probability be parameter $\theta \in [0, 1]$. We place a conjugate Beta prior over $\theta$:
$$p(\theta) = \text{Beta}(\alpha, \beta) = \frac{\Gamma(\alpha + \beta)}{\Gamma(\alpha)\Gamma(\beta)} \theta^{\alpha - 1} (1 - \theta)^{\beta - 1}$$
Under default uninformative initialization, $\alpha_0 = 1.0, \beta_0 = 1.0 \implies \text{Beta}(1, 1) = \text{Uniform}(0, 1)$.

QuicShield models single-connection inference as a *virtual fractional Bernoulli trial* where the observed success count is $E$ and the failure count is $1 - E$:
$$\alpha_{\text{new}} = \alpha + E, \quad \beta_{\text{new}} = \beta + (1.0 - E)$$
The posterior density is:
$$p(\theta | E) \propto \theta^{(\alpha + E) - 1} (1 - \theta)^{(\beta + 1 - E) - 1} = \text{Beta}(\alpha_{\text{new}}, \beta_{\text{new}})$$

### 6.3 Posterior Confidence Mean and Boundary Analysis
The fused confidence score $c$ is the posterior expectation:
$$c = \mathbb{E}[\theta | E] = \frac{\alpha_{\text{new}}}{\alpha_{\text{new}} + \beta_{\text{new}}} = \frac{\alpha + E}{\alpha + \beta + 1.0}$$

#### Critical Boundary Derivation (Under Uninformative Prior $\alpha=1, \beta=1$):
$$\text{Denominator} = 1.0 + 1.0 + 1.0 = 3.0$$
$$c(E) = \frac{1.0 + E}{3.0}$$
1. **Absolute Minimum (Pure Benign)**:
   $$E = 0.0 \implies c_{\text{min}} = \frac{1.0 + 0.0}{3.0} = \frac{1}{3} \approx 0.3333$$
2. **Suspicious Anchor ($P_{\text{sus}} = 1.0, P_{\text{mal}} = 0, s_{\text{t2}} = 0$)**:
   $$E = 0.20 \implies c_{\text{sus}} = \frac{1.0 + 0.20}{3.0} = \frac{1.20}{3.0} = 0.4000$$
3. **Malicious Anchor ($P_{\text{mal}} = 1.0, P_{\text{sus}} = 0, s_{\text{t2}} = 0$)**:
   $$E = 0.50 \implies c_{\text{mal}} = \frac{1.0 + 0.50}{3.0} = \frac{1.50}{3.0} = 0.5000$$
4. **Absolute Maximum (All Detectors at Max)**:
   $$E = 1.0 \implies c_{\text{max}} = \frac{1.0 + 1.0}{3.0} = \frac{2}{3} \approx 0.6667$$

*Mathematical Consequence*: Under $\text{Beta}(1, 1)$, confidence is bounded strictly within $[0.333, 0.667]$. Consequently, a static decision threshold of $0.70$ (as specified in legacy documentation) can never be satisfied, explaining the threshold recalibration to $\tau_{\text{sus}} = 0.37$ and $\tau_{\text{mal}} = 0.48$ in `config.yaml`.

### 6.4 Analyst Feedback Accumulation
When a security analyst reviews an alert and assigns ground-truth confirmation, the persistent state parameters $(\alpha, \beta)$ are updated integer-wise:
- **Confirmed True Positive (Malicious / Suspicious)**:
  $$\alpha \leftarrow \alpha + 1.0$$
- **Confirmed False Positive (Benign)**:
  $$\beta \leftarrow \beta + 1.0$$
Over time, as $N_{\text{tp}}$ and $N_{\text{fp}}$ accumulate, the base prior shifts to reflect the empirical precision of that decision bucket:
$$\mathbb{E}[\theta] = \frac{1 + N_{\text{tp}}}{2 + N_{\text{tp}} + N_{\text{fp}}}$$

---

## 7. Mathematical Theory of the Live Non-Parametric Baseline

The live packet monitoring system (`src/models/live_baseline.py`) operates over discrete tumbling time windows of length $\Delta W = 5.0$ seconds.

### 7.1 Tumbling Window Feature Set
For window index $w$, packets are aggregated across four non-parametric features:
$$\mathbf{z}_w = \left[ \text{pw\_bytes\_per\_second}, \, \text{pw\_pkt\_count}, \, \text{pw\_iat\_mean\_ms}, \, \text{pw\_pkt\_size\_cv} \right]^\top$$

### 7.2 Robust Location and Dispersion Estimation
For each feature $j \in \{1, \dots, 4\}$ across $N_w$ baseline fitting windows, the robust location is the sample median:
$$\tilde{x}_j = \text{median}\left( \{x_{w, j}\}_{w=1}^{N_w} \right)$$
The robust dispersion is the Median Absolute Deviation (MAD):
$$\text{MAD}_j = \text{median}\left( \{|x_{w, j} - \tilde{x}_j|\}_{w=1}^{N_w} \right)$$
The scale parameter $S_j$ incorporates a non-zero floor to avoid division by zero:
$$S_j = \max\left( \text{MAD}_j, \, 1.0 \right)$$

### 7.3 Modified Z-Score Anomaly Metric
For a newly observed window $\mathbf{z}^*$, the Modified Z-score for feature $j$ is:
$$M_j(\mathbf{z}^*) = 0.6745 \times \frac{z_j^* - \tilde{x}_j}{S_j}$$
Because network attacks manifest primarily as volumetric surges or rate accelerations, QuicShield evaluates a one-sided surge index:
$$M_j^+(\mathbf{z}^*) = \max\left(0.0, \, M_j(\mathbf{z}^*)\right)$$
The overall window anomaly score is the maximum surge across all monitored features:
$$A(\mathbf{z}^*) = \max_{j \in \{1, 2, 3, 4\}} M_j^+(\mathbf{z}^*)$$

### 7.4 Anomaly Threshold Calibration
The operational anomaly threshold $\tau_{\text{base}}$ is calibrated from the 99th percentile of fitting scores with a robust floor:
$$\tau_{\text{base}} = \max\left( 3.0, \, Q_{0.99}\left( \{A(\mathbf{z}_w)\}_{w=1}^{N_w} \right) \right)$$
A window is flagged as anomalous if:
$$\text{IsAnomaly}(\mathbf{z}^*) = \mathbb{I}\left( A(\mathbf{z}^*) > \tau_{\text{base}} \right)$$

---

## 8. Mathematical Theory of Explainability (Shapley Values)

Local feature attribution for Tier-1 XGBoost predictions is derived using **Shapley Additive exPlanations (SHAP)** (Lundberg & Lee, 2017) [26].

### 8.1 Axiomatic Game-Theoretic Formulation
Let $F$ denote the set of all 54 features, and let $S \subseteq F \setminus \{i\}$ denote a subset of features excluding feature $i$. The unique attribution value $\phi_i(f, \mathbf{x})$ allocated to feature $i$ is:
$$\phi_i(f, \mathbf{x}) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|! (|F| - |S| - 1)!}{|F|!} \left[ f_{S \cup \{i\}}(\mathbf{x}_{S \cup \{i\}}) - f_S(\mathbf{x}_S) \right]$$
where $f_S(\mathbf{x}_S) = \mathbb{E}[f(\mathbf{x}) | \mathbf{x}_S]$ denotes the conditional model expectation conditioned on subset $S$.

### 8.2 Additive Attribution Property
The local explanation satisfies the efficiency axiom:
$$f(\mathbf{x}) = \phi_0 + \sum_{i=1}^{54} \phi_i(f, \mathbf{x})$$
where $\phi_0 = \mathbb{E}[f(\mathbf{x})]$ is the base value representing the expected model prediction across the background training distribution.

### 8.3 TreeSHAP Complexity Optimization
Direct computation of Equation 28 requires evaluating $2^{|F|} = 2^{54} \approx 1.8 \times 10^{16}$ coalitions. QuicShield deploys **TreeSHAP** (Lundberg et al., 2020) [28], which recursively pushes conditional expectations down the decision tree nodes:
$$\mathcal{O}\left( T \times L \times D^2 \right)$$
where $T$ is the number of trees ($T \approx 500$), $L$ is the maximum number of leaves ($L \le 2^5 = 32$), and $D$ is the maximum depth ($D \le 5$). This reduces per-flow explanation latency to less than 10 milliseconds, making real-time SOC attribution operationally viable.
