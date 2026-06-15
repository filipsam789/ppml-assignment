import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_data import load_bank_dataset

random_gen = np.random.default_rng(7)
figures_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(figures_dir, exist_ok=True)


def randomized_response_perturb(bit, rng=random_gen):
    if rng.integers(0, 2) == 0:
        return bool(bit)
    return rng.integers(0, 2) == 0


def randomized_response_estimate(answers):
    num_answers = len(answers)
    false_yesses = num_answers / 4
    total_yesses = np.sum([1 if r else 0 for r in answers])
    true_yesses = total_yesses - false_yesses
    return true_yesses * 2


def run_randomized_response(df):
    print("\n=== 1. Randomised response on 'subscribed' (binary, Listings 4.1/4.4) ===")
    binary_values = df["subscribed"].values
    num_records = len(binary_values)
    true_subscriber_count = int(binary_values.sum())
    print(f"Total clients: {num_records}")
    print(f"True count of subscribers: {true_subscriber_count}  (proportion {true_subscriber_count/num_records:.4f})")

    answers = [randomized_response_perturb(b) for b in binary_values]
    perturbed_yesses = int(np.sum([1 if a else 0 for a in answers]))
    print(f"Perturbed (raw) count of yesses: {perturbed_yesses}  -> far from the truth")

    estimated = int(randomized_response_estimate(answers))
    relative_error = abs(estimated - true_subscriber_count) / true_subscriber_count * 100
    print(f"Estimated count after Listing 4.4 aggregation: {estimated}")
    print(f"Relative error: {relative_error:.2f}%")
    print(f"Privacy budget of this fixed mechanism: ln(3) = {math.log(3):.4f} (ln(3)-LDP)")
    return true_subscriber_count, perturbed_yesses, estimated


def direct_encode(value, domain):
    return domain.index(value)


def direct_encode_perturbation(encoded_index, domain, epsilon, rng=random_gen):
    domain_size = len(domain)
    truth_prob = pow(math.e, epsilon) / (domain_size - 1 + pow(math.e, epsilon))
    first_coin = rng.random()
    if first_coin <= truth_prob:
        return domain[encoded_index]
    second_coin = rng.integers(0, domain_size - 1)
    return domain[(encoded_index + 1 + second_coin) % domain_size]


def direct_encode_aggregation(perturbed, domain, epsilon):
    num_records = len(perturbed)
    domain_size = len(domain)
    truth_prob = pow(math.e, epsilon) / (domain_size - 1 + pow(math.e, epsilon))
    noise_prob = (1.0 - truth_prob) / (domain_size - 1.0)
    category_counts = {c: 0 for c in domain}
    for answer in perturbed:
        category_counts[answer] += 1
    return [max(int((category_counts[c] - num_records * noise_prob) / (truth_prob - noise_prob)), 1) for c in domain]


def run_direct_encoding(df):
    print("\n=== 2. Direct encoding on 'job' (categorical, Listings 4.6-4.10) ===")
    job_values = list(df["job"].values)
    domain = sorted(set(job_values))
    true_counts = np.array([job_values.count(c) for c in domain])
    print("True counts:")
    for category, count in zip(domain, true_counts):
        print(f"    {category:<16}{count}")

    results = {}
    for epsilon in [0.5, 1.0, 2.0, 4.0]:
        perturbed = [direct_encode_perturbation(direct_encode(v, domain), domain, epsilon) for v in job_values]
        estimated_counts = np.array(direct_encode_aggregation(perturbed, domain, epsilon))
        mean_abs_error = np.mean(np.abs(estimated_counts - true_counts))
        results[epsilon] = (estimated_counts, mean_abs_error)
        print(f"  eps={epsilon:>4}: mean abs. error over categories = {mean_abs_error:8.1f}")
    return domain, true_counts, results


def histogram_encode(bin_index, num_bins):
    one_hot = np.zeros(num_bins)
    one_hot[bin_index] = 1.0
    return one_hot


def the_perturbation(encoded, epsilon, threshold, rng=random_gen):
    noisy_encoded = encoded + rng.laplace(loc=0.0, scale=2.0 / epsilon, size=encoded.shape)
    return (noisy_encoded > threshold).astype(float)


def the_aggregation(answers, epsilon, threshold):
    hit_prob = 1 - 0.5 * pow(math.e, epsilon / 2 * (1.0 - threshold))
    false_hit_prob = 0.5 * pow(math.e, epsilon / 2 * (0.0 - threshold))
    component_sums = np.sum(answers, axis=0)
    num_records = len(answers)
    return np.array([int((component_sum - num_records * false_hit_prob) / (hit_prob - false_hit_prob))
                     for component_sum in component_sums])


def run_histogram_encoding(df, num_bins=10):
    print("\n=== 3. Histogram encoding + thresholding on 'age' (numeric, Listings 4.13-4.15) ===")
    age_values = df["age"].astype(float).values
    bin_edges = np.linspace(age_values.min(), age_values.max() + 1e-6, num_bins + 1)
    age_bins = np.clip(np.digitize(age_values, bin_edges) - 1, 0, num_bins - 1)
    true_histogram = np.bincount(age_bins, minlength=num_bins)
    print("True histogram of age (counts per bin):")
    print("   ", true_histogram.tolist())

    threshold = 1.0
    results = {}
    for epsilon in [0.5, 1.0, 2.0, 4.0]:
        encoded_values = [histogram_encode(b, num_bins) for b in age_bins]
        perturbed_values = [the_perturbation(e, epsilon, threshold) for e in encoded_values]
        estimated_histogram = the_aggregation(perturbed_values, epsilon, threshold)
        mean_abs_error = np.mean(np.abs(estimated_histogram - true_histogram))
        results[epsilon] = (estimated_histogram, mean_abs_error)
        print(f"  eps={epsilon:>4}: mean abs. error over bins = {mean_abs_error:8.1f}")
    return bin_edges, true_histogram, results


def make_plots(rr_result, direct_encode_result, histogram_result):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    true_subscriber_count, perturbed_yesses, estimated = rr_result
    bar_labels = ["true", "raw\nperturbed", "estimated\n(Listing 4.4)"]
    bar_values = [true_subscriber_count, perturbed_yesses, estimated]
    colors = ["#3a0ca3", "#cccccc", "#f72585"]
    ax[0].bar(bar_labels, bar_values, color=colors)
    ax[0].set_title("Randomised response (ln(3)-LDP)\ncount of subscribers")
    ax[0].set_ylabel("count")
    ax[0].grid(True, axis="y", alpha=0.3)
    for idx, value in enumerate(bar_values):
        ax[0].text(idx, value + max(bar_values) * 0.01, str(int(value)), ha="center", fontsize=8)

    categories, true_counts, de_results = direct_encode_result
    best_epsilon = max(de_results)
    estimated_counts, _ = de_results[best_epsilon]
    x_positions = np.arange(len(categories))
    ax[1].bar(x_positions - 0.2, true_counts, width=0.4, label="true", color="#3a0ca3")
    ax[1].bar(x_positions + 0.2, estimated_counts, width=0.4, label=f"estimated (eps={best_epsilon})", color="#f72585")
    ax[1].set_title("Direct encoding\ntrue vs estimated counts (job)")
    ax[1].set_xticks(x_positions)
    ax[1].set_xticklabels([c[:7] for c in categories], rotation=45, ha="right", fontsize=7)
    ax[1].legend(fontsize=8); ax[1].grid(True, alpha=0.3)

    bin_edges, true_histogram, hist_results = histogram_result
    best_epsilon_hist = max(hist_results)
    estimated_histogram, _ = hist_results[best_epsilon_hist]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bar_width = (bin_edges[1] - bin_edges[0]) * 0.4
    ax[2].bar(bin_centers - bar_width/2, true_histogram, width=bar_width, label="true", color="#3a0ca3")
    ax[2].bar(bin_centers + bar_width/2, estimated_histogram, width=bar_width,
              label=f"estimated (eps={best_epsilon_hist})", color="#4cc9f0")
    ax[2].set_title("Histogram encoding + THE\ntrue vs estimated (age)")
    ax[2].set_xlabel("age"); ax[2].legend(fontsize=8); ax[2].grid(True, alpha=0.3)

    fig.tight_layout()
    output_path = os.path.join(figures_dir, "task3_ldp.png")
    fig.savefig(output_path, dpi=130)
    print(f"\nSaved figure -> {output_path}")


if __name__ == "__main__":
    df = load_bank_dataset()
    rr_result = run_randomized_response(df)
    direct_encode_result = run_direct_encoding(df)
    histogram_result = run_histogram_encoding(df)
    make_plots(rr_result, direct_encode_result, histogram_result)
