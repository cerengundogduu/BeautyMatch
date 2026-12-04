from time import perf_counter

from recommender import (
    load_ratings_from_db,
    create_user_product_matrix,
    train_model,
    build_popularity,
    recommend_with_fallback
)

from save_recommendations import (
    save_recommendations,
    load_saved_recommendations
)


# Measure database loading time
start = perf_counter()

ratings = load_ratings_from_db()

db_load_time = perf_counter() - start


# Measure matrix creation time
start = perf_counter()

matrix, user_ids, product_ids = (
    create_user_product_matrix(ratings)
)

matrix_time = perf_counter() - start


# Measure model training time
start = perf_counter()

model = train_model(matrix)

training_time = perf_counter() - start


# Measure popularity calculation time
start = perf_counter()

popularity = build_popularity(ratings)

popularity_time = perf_counter() - start


# Select the most active user
user_index = matrix.getnnz(axis=1).argmax()
user_id = user_ids[user_index]


# Measure recommendation generation time
start = perf_counter()

recommendations = recommend_with_fallback(
    model,
    matrix,
    user_index,
    product_ids,
    popularity,
    k=100,
    top_n=10
)

recommendation_time = perf_counter() - start


# Measure database saving time
start = perf_counter()

saved_count = save_recommendations(
    user_id, recommendations
)

save_time = perf_counter() - start


# Measure database reading time
start = perf_counter()

saved_results = load_saved_recommendations(user_id)

read_time = perf_counter() - start


# Calculate matrix memory usage
dense_memory = (
    matrix.shape[0]
    * matrix.shape[1]
    * matrix.dtype.itemsize
)

sparse_memory = (
    matrix.data.nbytes
    + matrix.indices.nbytes
    + matrix.indptr.nbytes
)

memory_reduction = (
    1 - sparse_memory / dense_memory
) * 100

sparsity = (
    1 - matrix.nnz
    / (matrix.shape[0] * matrix.shape[1])
) * 100


# Display performance results
print("\nBEAUTYMATCH PERFORMANCE BENCHMARK")

print("\nEXECUTION TIMES")

print(f"Database loading: {db_load_time:.6f} seconds")
print(f"Matrix creation: {matrix_time:.6f} seconds")
print(f"Model training: {training_time:.6f} seconds")
print(f"Popularity calculation: {popularity_time:.6f} seconds")
print(f"Recommendation generation: {recommendation_time:.6f} seconds")
print(f"Database saving: {save_time:.6f} seconds")
print(f"Database reading: {read_time:.6f} seconds")


print("\nMATRIX STATISTICS")

print("Matrix shape:", matrix.shape)
print("Non-zero ratings:", matrix.nnz)
print(f"Sparsity: {sparsity:.2f}%")


print("\nMEMORY COMPARISON")

print(f"Dense matrix: {dense_memory / 1_000_000:.4f} MB")
print(f"Sparse matrix: {sparse_memory / 1_000_000:.4f} MB")
print(f"Memory reduction: {memory_reduction:.2f}%")


print("\nDATABASE VERIFICATION")

print("Saved recommendations:", saved_count)
print("Retrieved recommendations:", len(saved_results))

assert saved_count == len(saved_results) == 10

print("\nBenchmark completed successfully!")
