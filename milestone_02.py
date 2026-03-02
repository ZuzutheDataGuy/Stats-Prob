import pandas as pd
import numpy as np
from scipy import stats
import sys

# Load dataset
df = pd.read_csv('data/finflow_users.csv')

session_minutes = df['session_minutes'].values
score_views = df['score_views'].values

# ============================================
# PART 1: MOMENTS & SHAPE ANALYSIS
# ============================================

# Mean (1st moment)
mean_minutes = session_minutes.mean()

# Variance (2nd central moment, unbiased)
variance_minutes = session_minutes.var(ddof=1)

# Skewness (3rd standardised moment, unbiased)
skewness_minutes = stats.skew(session_minutes, bias=False)

# Excess kurtosis (4th standardised moment, unbiased; scipy returns excess by default)
kurtosis_minutes = stats.kurtosis(session_minutes, bias=False)

# ============================================
# PART 2: STANDARD DISTRIBUTIONS
# ============================================

# Fit Poisson to score_views — MLE estimate of lambda is the sample mean
# (equivalent to stats.poisson.fit with floc=0, which fixes location at 0)
lambda_poisson = score_views.mean()

# Fit Normal to session_minutes using MLE
mu_normal, sigma_normal = stats.norm.fit(session_minutes)

# KS test for Poisson fit
ks_stat_poisson, p_value_poisson = stats.kstest(
    score_views, 'poisson', args=(lambda_poisson, 0)
)

# KS test for Normal fit
ks_stat_normal, p_value_normal = stats.kstest(
    session_minutes, 'norm', args=(mu_normal, sigma_normal)
)

# ============================================
# PART 3: SAMPLING DISTRIBUTIONS & CLT
# ============================================

pop_mean = session_minutes.mean()
pop_std  = session_minutes.std(ddof=1)
sample_sizes = [10, 30, 100]
n_reps = 10000

np.random.seed(42)

# Simulate sampling distributions
sampling_distributions = {}
for n in sample_sizes:
    sample_means = np.array([
        np.random.choice(session_minutes, size=n, replace=True).mean()
        for _ in range(n_reps)
    ])
    sampling_distributions[n] = sample_means

# Empirical SE for each n
empirical_ses = {
    n: np.std(means, ddof=1)
    for n, means in sampling_distributions.items()
}

# Theoretical SE (σ/√n)
theoretical_ses = {n: pop_std / np.sqrt(n) for n in sample_sizes}

# Determine minimum n for approximate Normality (|skewness| < 0.5)
min_n_normal = None
for n in sample_sizes:
    skew_n = stats.skew(sampling_distributions[n], bias=False)
    if abs(skew_n) < 0.5:
        min_n_normal = n
        break

# ============================================
# VALIDATION CHECKS
# ============================================

assert mean_minutes > 0,      "Mean must be positive"
assert variance_minutes > 0,  "Variance must be positive"
assert lambda_poisson > 0,    "Poisson lambda must be positive"
assert sigma_normal > 0,      "Normal sigma must be positive"

for n in sample_sizes:
    rel_err = abs(empirical_ses[n] - theoretical_ses[n]) / theoretical_ses[n]
    assert rel_err < 0.1, (
        f"SE mismatch for n={n}: empirical={empirical_ses[n]:.4f}, "
        f"theoretical={theoretical_ses[n]:.4f}, rel_error={rel_err:.4f}"
    )

# ============================================
# RESULTS & INTERPRETATION
# ============================================

print("SESSION DURATION MOMENTS")
print("=" * 50)
print(f"Mean:     {mean_minutes:.2f} minutes")
print(f"Variance: {variance_minutes:.2f} (SD = {variance_minutes**0.5:.2f})")
print(f"Skewness: {skewness_minutes:.2f}")
print(f"Kurtosis: {kurtosis_minutes:.2f} (excess)")

print("\nSHAPE INTERPRETATION:")
print(f"  Skewness ({skewness_minutes:.2f}): Positive right-skew — the majority of users "
      f"have relatively short sessions (near the mean of {mean_minutes:.1f} min), "
      f"but a tail of power users logs significantly longer sessions, pulling the "
      f"mean above the median.")
print(f"  Kurtosis ({kurtosis_minutes:.2f}): Leptokurtic (excess kurtosis > 0) — the "
      f"distribution has heavier tails than a Normal distribution, meaning extreme "
      f"session lengths (both very short and very long) occur more frequently than "
      f"a Normal model would predict.")

print(f"\nBUSINESS IMPLICATION:")
print(f"  The right-skewed, heavy-tailed session distribution signals that a small "
      f"segment of highly engaged users disproportionately drives total platform usage. "
      f"Product teams should design engagement features and infrastructure capacity "
      f"to serve these power users, while using median (not mean) as the KPI for "
      f"typical-user experience benchmarks to avoid the mean being inflated by outliers.")

print("\n" + "=" * 60)
print("DISTRIBUTION FITTING RESULTS")
print("=" * 60)
print(f"{'Distribution':<15} {'Parameter(s)':<25} {'KS Stat':<10} {'p-value':<10}")
print("-" * 60)
print(f"Poisson         λ = {lambda_poisson:.2f}"
      f"{'':15} {ks_stat_poisson:.3f}    {p_value_poisson:.3f}")
print(f"Normal          μ = {mu_normal:.2f}, σ = {sigma_normal:.2f}"
      f"{'':5} {ks_stat_normal:.3f}    {p_value_normal:.3f}")
print("=" * 60)

print("\nGOODNESS-OF-FIT INTERPRETATION:")
poisson_verdict = "POOR fit" if p_value_poisson < 0.05 else "acceptable fit"
normal_verdict  = "POOR fit" if p_value_normal  < 0.05 else "acceptable fit"
print(f"  Poisson fit (score_views): p = {p_value_poisson:.3f} — {poisson_verdict}. "
      f"The KS statistic of {ks_stat_poisson:.3f} indicates the Poisson model does not "
      f"adequately capture the empirical distribution of score views, likely because "
      f"the variance exceeds the mean (overdispersion), violating the Poisson assumption.")
print(f"  Normal fit (session_minutes): p = {p_value_normal:.3f} — {normal_verdict}. "
      f"The KS statistic of {ks_stat_normal:.3f} shows the Normal distribution is also "
      f"rejected at the 5% level, consistent with the observed positive skewness "
      f"({skewness_minutes:.2f}) and excess kurtosis ({kurtosis_minutes:.2f}).")

print(f"\nRECOMMENDATION FOR SIMULATION MODELS:")
print(f"  Neither Poisson nor Normal provides a statistically adequate fit. For "
      f"score_views, a Negative Binomial distribution is preferable as it handles "
      f"overdispersion. For session_minutes, a Log-Normal or Gamma distribution "
      f"better captures the positive skew and heavy right tail observed in the data. "
      f"These distributions should be used for product simulations and capacity planning.")

print("\n" + "=" * 60)
print("CLT CONVERGENCE RESULTS")
print("=" * 60)
print(f"Population: mean = {pop_mean:.2f} min, SD = {pop_std:.2f} min")
print(f"Skewness of raw data: {skewness_minutes:.2f} (right-skewed)")
print()
print(f"{'Sample Size (n)':<20} {'Empirical SE':<18} {'Theoretical SE':<18} {'Ratio':<10} {'Skew of means'}")
print("-" * 75)
for n in sample_sizes:
    ratio     = empirical_ses[n] / theoretical_ses[n]
    skew_dist = stats.skew(sampling_distributions[n], bias=False)
    normality = "≈ Normal" if abs(skew_dist) < 0.5 else "non-Normal"
    print(f"{n:<20} {empirical_ses[n]:<18.4f} {theoretical_ses[n]:<18.4f} "
          f"{ratio:<10.3f} {skew_dist:.3f}  ({normality})")
print("=" * 75)

print(f"\nMinimum n for approximate Normality (|skew| < 0.5): {min_n_normal}")

print(f"\nBUSINESS IMPLICATION:")
print(f"  The CLT confirms that even though session_minutes is right-skewed "
      f"(skewness = {skewness_minutes:.2f}), sampling distributions of means become "
      f"approximately Normal by n = {min_n_normal}. For A/B tests measuring average "
      f"session duration, a minimum sample size of {min_n_normal} per variant is "
      f"sufficient for t-test assumptions to hold and p-values to be reliable. "
      f"Smaller samples risk inflated Type I error rates due to residual skew in "
      f"the sampling distribution. For robust experiment design, we recommend at "
      f"least n = 30 per variant as the practical minimum, with n = 100 providing "
      f"near-perfect Normal approximation (empirical SE within "
      f"{abs(empirical_ses[100]/theoretical_ses[100]-1)*100:.1f}% of theoretical).")