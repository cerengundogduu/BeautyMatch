CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(50) PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS products (
    product_id VARCHAR(20) PRIMARY KEY,
    product_name TEXT NOT NULL,
    brand TEXT,
    category TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ratings (
    rating_id SERIAL PRIMARY KEY,
    user_id VARCHAR(50) NOT NULL REFERENCES users(user_id),
    product_id VARCHAR(20) NOT NULL REFERENCES products(product_id),
    rating NUMERIC(2,1) NOT NULL CHECK (rating BETWEEN 1 AND 5),
    reviewed_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, product_id)
);

CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id SERIAL PRIMARY KEY,
    user_id VARCHAR(50) NOT NULL REFERENCES users(user_id),
    product_id VARCHAR(20) NOT NULL REFERENCES products(product_id),
    predicted_rating NUMERIC(4,2) NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, product_id)
);

CREATE INDEX IF NOT EXISTS idx_ratings_product
ON ratings(product_id);
ALTER TABLE recommendations
ADD COLUMN IF NOT EXISTS recommendation_rank INTEGER,
ADD COLUMN IF NOT EXISTS support INTEGER,
ADD COLUMN IF NOT EXISTS method TEXT;