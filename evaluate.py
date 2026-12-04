import pandas as pd
from time import perf_counter
from recommender import (
    load_ratings_from_db,
    create_user_product_matrix,
    train_model,
    recommend_products
)


# Split data into training and test sets
def split_data(ratings, test_ratio=0.2):

    ratings = ratings.sort_values(
        ["user_id", "product_id"]
    )

    # Shuffle ratings reproducibly
    shuffled = ratings.sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    # Count ratings for each user
    counts = shuffled.groupby(
        "user_id"
    )["rating"].transform("size")

    # Calculate test size for each user
    test_counts = (
        counts * test_ratio
    ).astype(int).clip(lower=1)

    test_counts = test_counts.where(counts >= 3, 0)

    positions = shuffled.groupby("user_id").cumcount()

    test_mask = positions < test_counts

    train = shuffled[~test_mask].reset_index(drop=True)
    test = shuffled[test_mask].reset_index(drop=True)

    return train, test


# Evaluate recommendation model
def evaluate_model(train, test, k=10, top_n=10):

    start_time = perf_counter()

    matrix, user_ids, product_ids = (
        create_user_product_matrix(train)
    )

    model = train_model(matrix)

    user_lookup = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    # Ratings of 4 and 5 are considered relevant
    relevant_products = test[test["rating"] >= 4]

    precisions = []
    recalls = []
    f1_scores = []

    covered_users = 0

    for user_id, group in relevant_products.groupby("user_id"):

        if user_id not in user_lookup:
            continue

        user_index = user_lookup[user_id]

        actual = set(group["product_id"])

        recommendations = recommend_products(
            model, matrix, user_index,
            product_ids, k=k, top_n=top_n
        )

        predicted = {
            item["product_id"]
            for item in recommendations
        }

        if predicted:
            covered_users += 1

        hits = len(actual.intersection(predicted))

        precision = hits / top_n
        recall = hits / len(actual)

        if precision + recall > 0:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )
        else:
            f1 = 0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        if len(precisions) % 1000 == 0:
            print("Evaluated users:", len(precisions))

    elapsed_time = perf_counter() - start_time

    total_users = len(precisions)

    results = {
        "k": k,
        "evaluated_users": total_users,
        "precision": sum(precisions) / total_users,
        "recall": sum(recalls) / total_users,
        "f1_score": sum(f1_scores) / total_users,
        "coverage": covered_users / total_users,
        "execution_time": elapsed_time
    }

    return results


# Run model evaluation
if __name__ == "__main__":

    ratings = load_ratings_from_db()
    train, test = split_data(ratings)

    print("Training ratings:", len(train))
    print("Test ratings:", len(test))

    k_values = [10, 20, 30, 50, 100]

    all_results = []

    for k in k_values:

        print(f"\nEvaluating model with k={k}")

        results = evaluate_model(
            train, test, k=k
        )

        all_results.append(results)

    comparison = pd.DataFrame(all_results)

    print("\nMODEL COMPARISON")
    print(comparison.round(4).to_string(index=False))

    best_model = comparison.loc[
        comparison["f1_score"].idxmax()
    ]

    print("\nBest k value:", int(best_model["k"]))
    print(
        "Best F1-score:",
        round(best_model["f1_score"], 4)
    )

