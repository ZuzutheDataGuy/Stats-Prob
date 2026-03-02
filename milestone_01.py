import pandas as pd
import sys

# Load dataset

df = pd.read_csv('data/finflow_users.csv')

# ============================================
# PART 1: SAMPLE SPACES & BASIC PROBABILITY
# ============================================

# Sample space for premium_user
sample_space_premium = set(df['premium_user'].unique())

# P(premium_user = 1) — relative frequency
p_premium = (df['premium_user'] == 1).mean()

# P(score_views >= 5) — relative frequency
p_high_engagement = (df['score_views'] >= 5).mean()

# P(risk_profile = 'aggressive') — relative frequency
p_aggressive = (df['risk_profile'] == 'aggressive').mean()

# Joint probability P(score_views >= 5 AND premium_user = 1)
p_joint = ((df['score_views'] >= 5) & (df['premium_user'] == 1)).mean()

# ============================================
# PART 2: CONDITIONAL PROBABILITY & BAYES
# ============================================

# P(premium = 1 | score_views >= 3)
engaged_mask = df['score_views'] >= 3
p_premium_given_engaged = df.loc[engaged_mask, 'premium_user'].mean()

# P(score_views >= 3 | premium = 1)
premium_mask = df['premium_user'] == 1
p_engaged_given_premium = (df.loc[premium_mask, 'score_views'] >= 3).mean()

# P(score_views >= 3)
p_engaged = engaged_mask.mean()

# Verify Bayes' theorem
# P(premium|engaged) = P(engaged|premium) * P(premium) / P(engaged)
bayes_check = (p_engaged_given_premium * p_premium) / p_engaged

# Odds ratio
# [P(premium|engaged) / (1 - P(premium|engaged))] / [P(premium) / (1 - P(premium))]
odds_engaged  = p_premium_given_engaged / (1 - p_premium_given_engaged)
odds_baseline = p_premium / (1 - p_premium)
odds_ratio = odds_engaged / odds_baseline

# ============================================
# PART 3: RANDOM VARIABLE CLASSIFICATION
# ============================================

classifications = {
    'days_active': {
        'type': 'discrete',
        'support': 'positive integers {1, 2, ..., 90}',
        'distribution': 'Negative Binomial',
        'justification': 'Days active is a whole-number count bounded by the observation window; Negative Binomial handles the overdispersion often seen in user-activity counts.'
    },
    'score_views': {
        'type': 'discrete',
        'support': 'non-negative integers {0, 1, 2, ...}',
        'distribution': 'Poisson',
        'justification': 'Count of independent events (score views) over a fixed period, making Poisson the natural choice when the mean count drives the variance.'
    },
    'session_minutes': {
        'type': 'continuous',
        'support': 'positive real numbers (0, ∞)',
        'distribution': 'Log-Normal',
        'justification': 'Session duration is a positive real-valued measurement that can take any fractional value; Log-Normal captures the right-skewed distribution typical of time-on-platform data.'
    },
    'risk_profile': {
        'type': 'categorical',
        'support': '{conservative, moderate, aggressive}',
        'distribution': 'Categorical (Multinomial)',
        'justification': 'Risk profile is an unordered label with no natural numeric scale, so a Categorical distribution parameterised by class probabilities is appropriate.'
    },
    'premium_user': {
        'type': 'binary',
        'support': '{0, 1}',
        'distribution': 'Bernoulli',
        'justification': 'Premium status is a single binary outcome (subscribed = 1, not subscribed = 0), which is precisely the definition of a Bernoulli random variable.'
    }
}

# ============================================
# VALIDATION CHECKS (do not modify)
# ============================================
assert 0 <= p_premium <= 1,           "P(premium) must be between 0 and 1"
assert 0 <= p_high_engagement <= 1,   "P(high engagement) must be between 0 and 1"
assert 0 <= p_aggressive <= 1,        "P(aggressive) must be between 0 and 1"
assert 0 <= p_joint <= 1,             "Joint probability must be between 0 and 1"
assert abs(p_premium_given_engaged - bayes_check) < 0.01, "Bayes' theorem verification failed"
assert odds_ratio > 0,                "Odds ratio must be positive"
assert all(classifications[var]['type'] for var in classifications), "All variables must be classified"

# ============================================
# OUTPUT & BUSINESS INTERPRETATION
# ============================================

print("=" * 70)
print("PART 1: BASIC PROBABILITIES")
print("=" * 70)
print(f"Sample space for premium_user: {sample_space_premium}")

print(f"\nP(premium user): {p_premium:.1%}")
print(f"  → Interpretation: About {p_premium:.1%} of users are premium subscribers — "
      "this is the baseline conversion rate and the benchmark for all uplift analyses.")

print(f"\nP(high engagement — score_views ≥ 5): {p_high_engagement:.1%}")
print(f"  → Interpretation: {p_high_engagement:.1%} of users view 5+ credit scores, "
      "identifying a highly engaged segment that represents the core upsell opportunity.")

print(f"\nP(aggressive risk profile): {p_aggressive:.1%}")
print(f"  → Interpretation: {p_aggressive:.1%} of users are aggressive-risk investors — "
      "a niche but valuable segment likely to respond to advanced analytics features.")

print(f"\nJoint probability P(score_views ≥ 5 AND premium): {p_joint:.1%}")
print(f"  → Interpretation: {p_joint:.1%} of all users are both highly engaged AND premium, "
      "representing the platform's most valuable cohort for retention investment.")

print("\n" + "=" * 70)
print("PART 2: CONDITIONAL PROBABILITY & BAYES")
print("=" * 70)

print(f"P(premium | score_views ≥ 3):  {p_premium_given_engaged:.1%}")
print(f"  → Among users who viewed scores at least 3 times, {p_premium_given_engaged:.1%} "
      "converted to premium — engagement is strongly predictive of conversion.")

print(f"\nP(score_views ≥ 3 | premium):  {p_engaged_given_premium:.1%}")
print(f"  → {p_engaged_given_premium:.1%} of premium subscribers have viewed scores 3+ times, "
      "confirming that premium users are consistently highly engaged.")

print(f"\nBayes' theorem verification:")
print(f"  P(engaged|premium) × P(premium) / P(engaged) = "
      f"{p_engaged_given_premium:.4f} × {p_premium:.4f} / {p_engaged:.4f} = {bayes_check:.4f}")
print(f"  P(premium|engaged) directly = {p_premium_given_engaged:.4f}")
print(f"  Difference: {abs(p_premium_given_engaged - bayes_check):.6f} < 0.01 ✓")

print(f"\nOdds ratio: {odds_ratio:.2f}x")
print(f"  → Interpretation: Users who view scores 3+ times have {odds_ratio:.2f}x higher odds "
      "of being premium subscribers compared to the average user.")
print(f"  → Recommendation: Driving score-view behaviour (e.g. via push notifications, "
      "onboarding nudges, or gamification) is a high-leverage lever for premium conversion. "
      f"Every incremental engaged user is {odds_ratio:.2f}x more likely to convert.")

print("\n" + "=" * 70)
print("PART 3: VARIABLE CLASSIFICATION")
print("=" * 70)
print(f"{'Variable':<20} {'Type':<15} {'Distribution':<25} {'Support'}")
print("-" * 80)
for var, props in classifications.items():
    print(f"{var:<20} {props['type']:<15} {props['distribution']:<25} {props['support']}")
print("=" * 80)

print("\nJustifications:")
for var, props in classifications.items():
    print(f"  {var}: {props['justification']}")

print("\n" + "=" * 70)
print("❓ Why is score_views discrete but session_minutes continuous?")
print("=" * 70)
print("""   → score_views counts whole, indivisible events: you can view a score 3 or
   4 times but never 3.7 times. Its support is the non-negative integers {0,1,2,...},
   making Poisson the natural probability model.

   session_minutes measures elapsed time, which flows continuously — a session can
   last 14.2 minutes, 14.21 minutes, or any other real value in (0, ∞). No matter
   how precisely you measure, there is always a finer resolution possible. This
   fundamental difference (countable vs. uncountable support) determines model
   choice: discrete Poisson for score_views, continuous Log-Normal for session_minutes.""")