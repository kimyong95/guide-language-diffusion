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
i^* = \argmax_{i \in [N]} \sum_{j=1}^M \phi_{ij} r_j
$$

where $\phi_{ij}$ is the normalized ratio:

$$
\phi_{ij} \coloneqq \frac{p^\theta_i(x_j) / p^\theta_\text{base}(x_j)}{\sum_{k=1}^M p^\theta_i(x_k) / p^\theta_\text{base}(x_k)}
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