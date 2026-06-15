import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score, adjusted_rand_score

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression as SKLinReg
from sklearn.linear_model import LogisticRegression as SKLogReg
from sklearn.cluster import KMeans as SKKMeans

from diffprivlib.models import GaussianNB as DPGaussianNB
from diffprivlib.models import LinearRegression as DPLinReg
from diffprivlib.models import LogisticRegression as DPLogReg
from diffprivlib.models import KMeans as DPKMeans

from common_data import load_bank_dataset

warnings.filterwarnings("ignore")
np.random.seed(42)

figures_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(figures_dir, exist_ok=True)

numeric_feature_names = ["age", "campaign", "pdays", "previous", "euribor3m", "cons.conf.idx"]
epsilon_values = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]


def prepare_data(df):
    features = df[numeric_feature_names].astype(float).values
    labels = df["subscribed"].values
    scaler = StandardScaler().fit(features)
    scaled_features = scaler.transform(features)
    return train_test_split(scaled_features, labels, test_size=0.3, random_state=42)


def naive_bayes(train_features, test_features, train_labels, test_labels):
    print("\n=== (a) Naive Bayes ===")
    baseline_model = GaussianNB().fit(train_features, train_labels)
    baseline_accuracy = accuracy_score(test_labels, baseline_model.predict(test_features))
    print(f"Non-private accuracy: {baseline_accuracy:.4f}")
    feature_bounds = (train_features.min(axis=0), train_features.max(axis=0))
    dp_accuracies = []
    for epsilon in epsilon_values:
        dp_model = DPGaussianNB(epsilon=epsilon, bounds=feature_bounds)
        dp_model.fit(train_features, train_labels)
        dp_accuracy = accuracy_score(test_labels, dp_model.predict(test_features))
        dp_accuracies.append(dp_accuracy)
        print(f"  eps={epsilon:>5}: DP accuracy={dp_accuracy:.4f}")
    return baseline_accuracy, dp_accuracies


def linear_regression(df):
    print("\n=== (b) Linear regression (target: duration) ===")
    feature_names = ["age", "campaign", "pdays", "previous", "euribor3m", "cons.conf.idx"]
    features = df[feature_names].astype(float).values
    target = df["duration"].astype(float).values
    feature_scaler = StandardScaler().fit(features)
    features = feature_scaler.transform(features)
    train_features, test_features, train_target, test_target = train_test_split(
        features, target, test_size=0.3, random_state=42
    )

    baseline_model = SKLinReg().fit(train_features, train_target)
    baseline_r2 = r2_score(test_target, baseline_model.predict(test_features))
    print(f"Non-private R^2: {baseline_r2:.4f}")

    feature_bounds = (train_features.min(axis=0), train_features.max(axis=0))
    target_bounds = (train_target.min(), train_target.max())
    dp_r2_scores = []
    for epsilon in epsilon_values:
        dp_model = DPLinReg(epsilon=epsilon, bounds_X=feature_bounds, bounds_y=target_bounds)
        dp_model.fit(train_features, train_target)
        dp_r2 = r2_score(test_target, dp_model.predict(test_features))
        dp_r2_scores.append(dp_r2)
        print(f"  eps={epsilon:>5}: DP R^2={dp_r2:.4f}")
    return baseline_r2, dp_r2_scores


def logistic_regression(train_features, test_features, train_labels, test_labels):
    print("\n=== (c) Logistic regression ===")
    baseline_model = SKLogReg(max_iter=500).fit(train_features, train_labels)
    baseline_accuracy = accuracy_score(test_labels, baseline_model.predict(test_features))
    print(f"Non-private accuracy: {baseline_accuracy:.4f}")
    max_data_norm = float(np.linalg.norm(train_features, axis=1).max())
    dp_accuracies = []
    for epsilon in epsilon_values:
        dp_model = DPLogReg(epsilon=epsilon, data_norm=max_data_norm, max_iter=500)
        dp_model.fit(train_features, train_labels)
        dp_accuracy = accuracy_score(test_labels, dp_model.predict(test_features))
        dp_accuracies.append(dp_accuracy)
        print(f"  eps={epsilon:>5}: DP accuracy={dp_accuracy:.4f}")
    return baseline_accuracy, dp_accuracies


def kmeans(train_features, test_features, train_labels, test_labels):
    print("\n=== (d) K-means clustering (k=2) ===")
    baseline_model = SKKMeans(n_clusters=2, n_init=10, random_state=42).fit(train_features)
    baseline_ari = adjusted_rand_score(test_labels, baseline_model.predict(test_features))
    print(f"Non-private adjusted Rand index vs label: {baseline_ari:.4f}")
    feature_bounds = (train_features.min(axis=0), train_features.max(axis=0))
    dp_ari_scores = []
    for epsilon in epsilon_values:
        dp_model = DPKMeans(n_clusters=2, epsilon=epsilon, bounds=feature_bounds)
        dp_model.fit(train_features)
        dp_ari = adjusted_rand_score(test_labels, dp_model.predict(test_features))
        dp_ari_scores.append(dp_ari)
        print(f"  eps={epsilon:>5}: DP adjusted Rand index={dp_ari:.4f}")
    return baseline_ari, dp_ari_scores


def make_plots(naive_bayes_results, linear_results, logistic_results, kmeans_results):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))

    def panel(axes, baseline, dp_values, title, ylabel):
        axes.axhline(baseline, ls="--", color="gray", label="non-private baseline")
        axes.plot(epsilon_values, dp_values, "o-", color="#3a0ca3", label="differentially private")
        axes.set_xscale("log"); axes.set_xlabel("epsilon"); axes.set_ylabel(ylabel)
        axes.set_title(title); axes.grid(True, alpha=0.3); axes.legend(fontsize=8)

    panel(ax[0, 0], naive_bayes_results[0], naive_bayes_results[1], "(a) Naive Bayes", "accuracy")
    panel(ax[0, 1], linear_results[0], linear_results[1], "(b) Linear regression", "R^2")
    panel(ax[1, 0], logistic_results[0], logistic_results[1], "(c) Logistic regression", "accuracy")
    panel(ax[1, 1], kmeans_results[0], kmeans_results[1], "(d) K-means (ARI)", "adjusted Rand index")

    fig.tight_layout()
    output_path = os.path.join(figures_dir, "task2_dp_models.png")
    fig.savefig(output_path, dpi=130)
    print(f"\nSaved figure -> {output_path}")


if __name__ == "__main__":
    df = load_bank_dataset()
    train_features, test_features, train_labels, test_labels = prepare_data(df)
    nb_results = naive_bayes(train_features, test_features, train_labels, test_labels)
    lin_results = linear_regression(df)
    log_results = logistic_regression(train_features, test_features, train_labels, test_labels)
    km_results = kmeans(train_features, test_features, train_labels, test_labels)
    make_plots(nb_results, lin_results, log_results, km_results)
