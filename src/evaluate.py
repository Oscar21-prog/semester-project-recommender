from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "danceability",
    "energy",
    "acousticness",
    "instrumentalness",
    "valence",
    "tempo",
]

WEIGHTS = np.array([1.2, 1.5, 1.0, 0.8, 1.1, 1.4])


def repair_mojibake(text):
    """Repair track or artist names incorrectly decoded from Mac Roman."""
    if not isinstance(text, str) or "√" not in text:
        return text

    try:
        return text.encode("mac_roman").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def resolve_data_path(filename: str) -> str:
    """Locate a dataset file in common project directory structures."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "data" / filename,
        script_dir / filename,
        script_dir.parent / "data" / filename,
        script_dir.parent / filename,
        Path.cwd() / "data" / filename,
        Path.cwd() / filename,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    return filename


class ModelEvaluator:
    def __init__(self, train_path: str = None, test_path: str = None):
        print("Loading datasets for evaluation...")

        train_file = train_path or resolve_data_path("train.csv")
        test_file = test_path or resolve_data_path("test.csv")

        train_df = pd.read_csv(train_file)
        test_df = pd.read_csv(test_file)
        self.df = pd.concat([train_df, test_df], ignore_index=True)

        required_columns = {
            "Track Name",
            "Artist Name",
            "Class",
            *FEATURES,
        }
        missing_columns = required_columns - set(self.df.columns)

        if missing_columns:
            raise ValueError(
                "Missing required CSV columns: "
                + ", ".join(sorted(missing_columns))
            )

        # Repair names before deduplicating, matching recommender.py
        for column in ("Track Name", "Artist Name"):
            self.df[column] = self.df[column].apply(repair_mojibake)

        # Match the track deduplication used by recommender.py
        self.df = self.df.drop_duplicates(
            subset=["Track Name", "Artist Name"]
        ).reset_index(drop=True)

        # Match the recommender's numeric conversion and median imputation
        feature_data = self.df[FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )
        feature_data = feature_data.fillna(feature_data.median()).fillna(0)

        scaler = StandardScaler()
        self.unweighted_matrix = scaler.fit_transform(feature_data)

        # Compare the unweighted baseline with the weighted model
        self.weighted_matrix = self.unweighted_matrix * WEIGHTS

        print(f"Tracks available for evaluation: {len(self.df)}")
        print(
            "Tracks with known Class labels: "
            f"{self.df['Class'].notna().sum()}"
        )
        print("Evaluation data prepared.\n")

    def _precision_at_k(self, matrix, query_indices, k: int) -> float:
        """Calculate class consistency using only tracks with known labels."""
        labels = self.df["Class"].to_numpy()
        labeled_mask = pd.notna(labels)
        labeled_indices = np.flatnonzero(labeled_mask)
        effective_k = min(k, len(labeled_indices) - 1)

        if effective_k < 1:
            raise ValueError(
                "At least two tracks with known Class labels are required."
            )

        tracks = self.df["Track Name"].fillna("").astype(str).to_numpy()
        artists = self.df["Artist Name"].fillna("").astype(str).to_numpy()
        precision_scores = []

        for query_index in query_indices:
            if not labeled_mask[query_index]:
                continue

            similarities = cosine_similarity(
                matrix[query_index].reshape(1, -1),
                matrix,
            )[0]
            ranked_indices = similarities.argsort()[::-1]

            query_signature = (
                tracks[query_index].casefold(),
                artists[query_index].casefold(),
            )

            top_k = []
            seen_tracks = set()

            for candidate_index in ranked_indices:
                if (
                    candidate_index == query_index
                    or not labeled_mask[candidate_index]
                ):
                    continue

                signature = (
                    tracks[candidate_index].casefold(),
                    artists[candidate_index].casefold(),
                )

                if signature == query_signature or signature in seen_tracks:
                    continue

                seen_tracks.add(signature)
                top_k.append(candidate_index)

                if len(top_k) == effective_k:
                    break

            target_class = labels[query_index]
            hits = sum(
                1
                for candidate_index in top_k
                if labels[candidate_index] == target_class
            )
            precision_scores.append(hits / effective_k)

        if not precision_scores:
            raise ValueError("No labeled query tracks were provided.")

        return float(np.mean(precision_scores))

    def _random_baseline_precision_at_k(self, query_indices) -> float:
        """Calculate expected class consistency for random labeled candidates."""
        labels = self.df["Class"].to_numpy()
        labeled_mask = pd.notna(labels)
        labeled_indices = np.flatnonzero(labeled_mask)
        candidate_pool_size = len(labeled_indices) - 1

        if candidate_pool_size < 1:
            raise ValueError(
                "At least two tracks with known Class labels are required."
            )

        class_counts = self.df.loc[
            labeled_indices, "Class"
        ].value_counts()

        query_scores = []

        for query_index in query_indices:
            if not labeled_mask[query_index]:
                continue

            target_class = labels[query_index]
            same_class_candidates = int(class_counts.get(target_class, 0)) - 1
            query_scores.append(
                same_class_candidates / candidate_pool_size
            )

        if not query_scores:
            raise ValueError("No labeled query tracks were provided.")

        return float(np.mean(query_scores))

    def evaluate_precision_at_k(
        self,
        sample_size: int = 300,
        k: int = 5,
        random_state: int = 42,
    ):
        """Compare random, unweighted, weighted, and feature-ablation results."""
        if sample_size < 1:
            raise ValueError("sample_size must be at least 1.")
        if k < 1:
            raise ValueError("k must be at least 1.")

        valid_query_indices = np.flatnonzero(
            self.df["Class"].notna().to_numpy()
        )

        if len(valid_query_indices) == 0:
            raise ValueError(
                "The 'Class' column has no labeled tracks to evaluate."
            )

        rng = np.random.default_rng(random_state)
        sample_count = min(sample_size, len(valid_query_indices))
        query_indices = rng.choice(
            valid_query_indices,
            size=sample_count,
            replace=False,
        )

        labeled_count = len(valid_query_indices)
        effective_k = min(k, labeled_count - 1)

        print(
            f"Evaluating {sample_count} labeled query tracks "
            f"with K={effective_k} labeled candidates..."
        )

        random_score = self._random_baseline_precision_at_k(query_indices)

        unweighted_score = self._precision_at_k(
            self.unweighted_matrix,
            query_indices,
            k,
        )

        weighted_score = self._precision_at_k(
            self.weighted_matrix,
            query_indices,
            k,
        )

        # Remove one standardized feature at a time and evaluate the remaining
        # features using the same queries and labeled candidate tracks.
        ablation_scores = {}

        for feature_index, feature_name in enumerate(FEATURES):
            reduced_matrix = np.delete(
                self.unweighted_matrix,
                feature_index,
                axis=1,
            )
            ablation_scores[feature_name] = self._precision_at_k(
                reduced_matrix,
                query_indices,
                k,
            )

        random_percent = random_score * 100
        unweighted_percent = unweighted_score * 100
        weighted_percent = weighted_score * 100
        weighted_difference = weighted_percent - unweighted_percent

        print("\nEXPERIMENTAL RESULTS")
        print("----------------------------------------")
        print(f"Evaluated query tracks: {sample_count}")
        print(f"Labeled candidate tracks: {labeled_count}")
        print(f"K among labeled candidates: {effective_k}")
        print(
            "Theoretical random baseline class consistency "
            f"(Precision@K): {random_percent:.2f}%"
        )
        print(
            "Unweighted model class consistency "
            f"(Precision@K): {unweighted_percent:.2f}%"
        )
        print(
            "Weighted model class consistency "
            f"(Precision@K): {weighted_percent:.2f}%"
        )
        print(
            "Unweighted improvement over random baseline: "
            f"{unweighted_percent - random_percent:+.2f} percentage points"
        )
        print(
            "Weighted improvement over random baseline: "
            f"{weighted_percent - random_percent:+.2f} percentage points"
        )
        print(
            "Weighted vs. unweighted difference: "
            f"{weighted_difference:+.2f} percentage points"
        )

        print("\nFEATURE ABLATION")
        print("----------------------------------------")
        print(f"Full unweighted model: {unweighted_percent:.2f}%")

        for feature_name, score in ablation_scores.items():
            score_percent = score * 100
            difference = score_percent - unweighted_percent
            print(
                f"Without {feature_name}: {score_percent:.2f}% "
                f"({difference:+.2f} percentage points)"
            )

        print("----------------------------------------")

        return {
            "sample_size": sample_count,
            "k": effective_k,
            "random_baseline_precision_at_k": random_score,
            "unweighted_precision_at_k": unweighted_score,
            "weighted_precision_at_k": weighted_score,
            "weighted_difference_percentage_points": weighted_difference,
            "feature_ablation_precision_at_k": ablation_scores,
        }


if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.evaluate_precision_at_k(sample_size=16109, k=5)