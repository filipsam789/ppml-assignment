import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_data import load_bank_dataset

random_gen = np.random.default_rng(42)
figures_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(figures_dir, exist_ok=True)


def randomized_response(binary_values, epsilon, rng=random_gen):
    binary_values = np.asarray(binary_values)
    truth_prob = np.exp(epsilon) / (np.exp(epsilon) + 1.0)
    keep_true_value = rng.random(binary_values.shape) < truth_prob
    random_values = rng.integers(0, 2, size=binary_values.shape)
    reported = np.where(keep_true_value, binary_values, random_values)
    return reported, truth_prob


def estimate_proportion(reported, truth_prob):
    observed_mean = reported.mean()
    return (observed_mean - 0.5 * (1 - truth_prob)) / truth_prob


def run_binary(df):
    print("\n=== Binary mechanism (randomised response) on 'subscribed' ===")
    binary_values = df["subscribed"].values
    true_proportion = binary_values.mean()
    print(f"True proportion (subscribed a term deposit): {true_proportion:.4f}")

    epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0]
    results = []
    for epsilon in epsilon_values:
        estimates = []
        for _ in range(200):
            reported, truth_prob = randomized_response(binary_values, epsilon)
            estimates.append(estimate_proportion(reported, truth_prob))
        mean_estimate = np.mean(estimates)
        std_estimate = np.std(estimates)
        absolute_error = abs(mean_estimate - true_proportion)
        results.append((epsilon, mean_estimate, absolute_error, std_estimate))
        print(f"  eps={epsilon:>4}: mean est={mean_estimate:.4f}  bias={absolute_error:.4f}  std(single run)={std_estimate:.4f}")
    return true_proportion, results


def laplace_mechanism(true_value, sensitivity, epsilon, rng=random_gen):
    noise_scale = sensitivity / epsilon
    return true_value + rng.laplace(0.0, noise_scale)


def run_laplace(df):
    print("\n=== Laplace mechanism on numeric queries ===")
    age_values = df["age"].values

    true_count = int(np.sum(age_values > 40))
    true_mean_age = age_values.mean()
    num_records = len(age_values)
    mean_sensitivity = (95 - 17) / num_records

    epsilon_values = [0.01, 0.1, 0.5, 1.0, 5.0]
    count_results = []
    mean_results = []
    print(f"True count (age>40): {true_count}")
    for epsilon in epsilon_values:
        count_estimate = np.mean([laplace_mechanism(true_count, 1, epsilon) for _ in range(200)])
        count_results.append((epsilon, count_estimate, abs(count_estimate - true_count)))
        print(f"  count eps={epsilon:>5}: {count_estimate:10.2f}  abs.error={abs(count_estimate-true_count):8.2f}")
    print(f"True mean age: {true_mean_age:.4f}")
    for epsilon in epsilon_values:
        mean_estimate = np.mean([laplace_mechanism(true_mean_age, mean_sensitivity, epsilon) for _ in range(200)])
        mean_results.append((epsilon, mean_estimate, abs(mean_estimate - true_mean_age)))
        print(f"  mean  eps={epsilon:>5}: {mean_estimate:10.4f}  abs.error={abs(mean_estimate-true_mean_age):8.4f}")
    return (true_count, count_results), (true_mean_age, mean_results)


def exponential_mechanism(items, utility, epsilon, sensitivity, rng=random_gen):
    utility_scores = np.array([utility(i) for i in items], dtype=float)
    log_weights = epsilon * utility_scores / (2.0 * sensitivity)
    log_weights -= log_weights.max()
    probabilities = np.exp(log_weights)
    probabilities /= probabilities.sum()
    return rng.choice(items, p=probabilities)


def run_exponential(df):
    print("\n=== Exponential mechanism on 'job' ===")
    job_counts = df["job"].value_counts()
    most_common_job = job_counts.idxmax()
    close_contest_jobs = ["self-employed", "entrepreneur", "unemployed"]
    close_job_counts = job_counts[close_contest_jobs]
    close_contest_winner = close_job_counts.idxmax()
    print(f"Full domain: most common job = {most_common_job} ({job_counts.max()})")
    print(f"Close contest {close_contest_jobs}: true winner = {close_contest_winner} "
          f"(gap to runner-up = {close_job_counts.iloc[0] - close_job_counts.iloc[1]})")

    def utility(cat):
        return close_job_counts[cat]

    epsilon_values = [0.01, 0.05, 0.1, 0.5, 1.0]
    results = []
    for epsilon in epsilon_values:
        sampled_results = [exponential_mechanism(close_contest_jobs, utility, epsilon, 1.0) for _ in range(500)]
        correct_rate = np.mean([s == close_contest_winner for s in sampled_results])
        results.append((epsilon, correct_rate))
        print(f"  eps={epsilon:>5}: P(correct winner)={correct_rate:.3f}")
    return close_contest_winner, results


def make_plots(binary_result, laplace_count_result, laplace_mean_result, expo_result):
    true_proportion, binary_rows = binary_result
    true_count, count_rows = laplace_count_result
    true_mean, mean_rows = laplace_mean_result
    _, expo_rows = expo_result

    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    eps_binary = [r[0] for r in binary_rows]
    ax[0, 0].plot(eps_binary, [r[3] for r in binary_rows], "o-", color="#b5179e")
    ax[0, 0].set_title("Binary mechanism: single-run std of estimate vs epsilon")
    ax[0, 0].set_xlabel("epsilon"); ax[0, 0].set_ylabel("std of proportion estimate")
    ax[0, 0].set_xscale("log"); ax[0, 0].grid(True, alpha=0.3)

    eps_count = [r[0] for r in count_rows]
    ax[0, 1].plot(eps_count, [r[2] for r in count_rows], "s-", color="#3a0ca3")
    ax[0, 1].set_title("Laplace mechanism: count query error vs epsilon")
    ax[0, 1].set_xlabel("epsilon"); ax[0, 1].set_ylabel("abs. error of count")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_yscale("log"); ax[0, 1].grid(True, alpha=0.3)

    ax[1, 0].plot(eps_count, [r[2] for r in mean_rows], "^-", color="#4361ee")
    ax[1, 0].set_title("Laplace mechanism: mean-age error vs epsilon")
    ax[1, 0].set_xlabel("epsilon"); ax[1, 0].set_ylabel("abs. error of mean")
    ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log"); ax[1, 0].grid(True, alpha=0.3)

    eps_expo = [r[0] for r in expo_rows]
    ax[1, 1].plot(eps_expo, [r[1] for r in expo_rows], "d-", color="#f72585")
    ax[1, 1].set_title("Exponential mechanism: P(correct winner) vs epsilon")
    ax[1, 1].set_xlabel("epsilon"); ax[1, 1].set_ylabel("probability correct")
    ax[1, 1].set_xscale("log"); ax[1, 1].grid(True, alpha=0.3); ax[1, 1].set_ylim(0, 1.05)

    fig.tight_layout()
    output_path = os.path.join(figures_dir, "task1_mechanisms.png")
    fig.savefig(output_path, dpi=130)
    print(f"\nSaved figure -> {output_path}")


if __name__ == "__main__":
    df = load_bank_dataset()
    binary_result = run_binary(df)
    laplace_count_result, laplace_mean_result = run_laplace(df)
    expo_result = run_exponential(df)
    make_plots(binary_result, laplace_count_result, laplace_mean_result, expo_result)
