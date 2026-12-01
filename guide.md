Suppose we have a labelled dataset with $x_j \sim p^\theta_\text{base}(x)$ and $r_j \coloneqq r(x_j)$ for $j\in \{1,\cdots,M\}$, we want construct a better target distribution $p^\theta_\text{target}(x)$ so that we can evolve the $p^\theta_\text{base}$.

The expected reward of the target distribution can be estimated using importance sampling:

$$
\begin{align}

\mathbb{E}_{p^\theta_\text{target}}\left[r(x) \right] &= \mathbb{E}_{p^\theta_\text{base}}\left[\frac{p^\theta_\text{target}(x)}{p^\theta_\text{base}(x)} r(x) \right]

\end{align}
$$

## Distribution Selection

We can obtain the $p^\theta_\text{target}(x)$ in different way, the vanilla one is construct several candidates and select one that has the highest expected reward. Denote the candidate distribution as $p^\theta_i(x)$ for $i \in N$, we just pick:

$$
i^* = \argmax_{i \in [N]} \mathbb{E}_{x\sim p^\theta_\text{base}}\left[\frac{p^\theta_i(x)}{p^\theta_\text{base}(x)} r(x) \right]
$$

In practice we implement the probability ratio as:

$$
\frac{p^\theta_i(x)}{p^\theta_\text{base}(x)} \leftarrow \phi_{ij} \coloneqq \frac{p^\theta_i(x_j) / p^\theta_\text{base}(x_j)}{\sum_{k=1}^M p^\theta_i(x_k) / p^\theta_\text{base}(x_k)}
$$

## Sum of Distributions

We can also consider sum of those candidate distributions:

$$

\pi(x;w)
= \sum_{i=1}^N w_i p_i^\theta(x)

$$

and we optimize the expected reward:

$$

\argmax_{w} \mathbb{E}_{x\sim p^\theta_\text{base}} \left[\frac{\pi(x;w)}{p^\theta_\text{base}(x)} r(x) \right] \\
\text{subject to } \sum_i w^2_i \le N \text{ and } \sum_{i=1}^N w_i = 1

$$

note that the $w_i$ can be negative. This is a convex optimization problem and has closed-form solution:

$$
w_i^* = \frac{1}{N} + \sqrt{1 - \frac{1}{N^2}}\frac{R_i - \bar{R}}{\sigma_R}
$$

where:

$$
\begin{align}
R_i &\coloneqq \mathbb{E}_{x\sim p^\theta_\text{base}}\left[\frac{p^\theta_i(x)}{p^\theta_\text{base}(x)} r(x) \right] \\

\bar{R} &= \frac{1}{N} \sum_{i=1}^N R_i \\

\sigma_R &= \sqrt{\frac{1}{N} \sum_{i=1}^N (R_i - \bar{R})^2} 
\end{align}
$$

In practice we implement the probability ratio as:

$$
\frac{p^\theta_i(x)}{p^\theta_\text{base}(x)} \leftarrow \phi_{ij} \coloneqq \frac{p^\theta_i(x_j) / p^\theta_\text{base}(x_j)}{\sum_{k=1}^M p^\theta_i(x_k) / p^\theta_\text{base}(x_k)}
$$

## Product of Distributions

We can also consider product of those candidate distributions:

$$
\pi(x;w) = \frac{1}{Z(w)} \prod_{i=1}^N p_i^\theta(x)^{w_i}
$$

where $Z(w) = \int \prod_{i=1}^N p_i^\theta(x)^{w_i} dx$ is the normalizing constant. With $\sum_{i=1}^N w_i = 1$, we have $p^\theta_\text{base}(x) = \prod_{i=1}^N p^\theta_\text{base}(x)^{w_i}$, so the probability ratio can be written as:

$$
\begin{align}
\frac{\pi(x;w)}{p^\theta_\text{base}(x)}
&= \frac{1}{Z(w)} \prod_{i=1}^N \left(\frac{p_i^\theta(x)}{p^\theta_\text{base}(x)}\right)^{w_i} \\
&= \frac{\prod_{i=1}^N \left(\frac{p_i^\theta(x)}{p^\theta_\text{base}(x)}\right)^{w_i}}{\mathbb{E}_{x'\sim p^\theta_\text{base}}\left[\prod_{i=1}^N \left(\frac{p_i^\theta(x')}{p^\theta_\text{base}(x')}\right)^{w_i}\right]}
\end{align}
$$

and we optimize the expected reward:

$$
\argmax_{w} \mathbb{E}_{x\sim p^\theta_\text{base}} \left[\frac{\pi(x;w)}{p^\theta_\text{base}(x)} r(x) \right] \\
\text{subject to } \sum_i w^2_i \le N \text{ and } \sum_{i=1}^N w_i = 1
$$

note that the $w_i$ can be negative. Denote the log probability ratio as $\psi_i(x) \coloneqq \log \frac{p^\theta_i(x)}{p^\theta_\text{base}(x)}$ and its centered form $\tilde{\psi}_i(x) \coloneqq \psi_i(x) - \mathbb{E}_{x'\sim p^\theta_\text{base}}[\psi_i(x')]$, the expected reward becomes:

$$
\begin{align}
\mathbb{E}_{x\sim p^\theta_\text{base}} \left[\frac{\pi(x;w)}{p^\theta_\text{base}(x)} r(x) \right]
&= \frac{\mathbb{E}_{x\sim p^\theta_\text{base}}\left[\exp\left(\sum_{i=1}^N w_i \tilde{\psi}_i(x)\right) r(x)\right]}{\mathbb{E}_{x\sim p^\theta_\text{base}}\left[\exp\left(\sum_{i=1}^N w_i \tilde{\psi}_i(x)\right)\right]} \\
&\approx \mathbb{E}_{x\sim p^\theta_\text{base}}[r(x)] + \sum_{i=1}^N w_i \, \text{Cov}_{x\sim p^\theta_\text{base}}\big(\psi_i(x), r(x)\big)
\end{align}
$$

where we take the first-order Taylor approximation $\exp\left(\sum_{i=1}^N w_i \tilde{\psi}_i(x)\right) \approx 1 + \sum_{i=1}^N w_i \tilde{\psi}_i(x)$ and use $\mathbb{E}_{x\sim p^\theta_\text{base}}[\tilde{\psi}_i(x)] = 0$. Under this approximation, this is a convex optimization problem and has closed-form solution:

$$
w_i^* = \frac{1}{N} + \sqrt{1 - \frac{1}{N^2}}\frac{g_i - \bar{g}}{\sigma_g}
$$

where:

$$
\begin{align}
g_i &\coloneqq \text{Cov}_{x\sim p^\theta_\text{base}}\big(\psi_i(x), r(x)\big) \\

\bar{g} &= \frac{1}{N} \sum_{i=1}^N g_i \\

\sigma_g &= \sqrt{\frac{1}{N} \sum_{i=1}^N (g_i - \bar{g})^2}
\end{align}
$$

In practice we implement the log probability ratio via the normalized ratio $\phi_{ij}$ as:

$$
\psi_i(x) \leftarrow \psi_{ij} \coloneqq \log \phi_{ij}, \quad \phi_{ij} \coloneqq \frac{p^\theta_i(x_j) / p^\theta_\text{base}(x_j)}{\sum_{k=1}^M p^\theta_i(x_k) / p^\theta_\text{base}(x_k)}
$$

note that the normalizing denominator in $\phi_{ij}$ becomes an additive constant in $\psi_{ij}$, which cancels out both in the exact softmax ratio $\frac{\exp(\sum_i w_i \psi_{ij})}{\sum_k \exp(\sum_i w_i \psi_{ik})}$ and in the sample covariance $g_i = \frac{1}{M} \sum_{j=1}^M (\psi_{ij} - \bar{\psi}_i)(r_j - \bar{r})$.