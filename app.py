import json
import pandas as pd
import altair as alt
from pathlib import Path

import streamlit as st
from sqlalchemy import text
from database import engine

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


# Page configuration
st.set_page_config(
    page_title="BeautyMatch",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load database statistics
def load_database_statistics():

    query = text("""
        SELECT
            (SELECT COUNT(*) FROM users) AS total_users,
            (SELECT COUNT(*) FROM products) AS total_products,
            (SELECT COUNT(*) FROM ratings) AS total_ratings
    """)

    with engine.connect() as connection:

        result = connection.execute(
            query
        ).mappings().one()

    return dict(result)


# Load user profiles
def load_user_profiles():

    query = text("""
        SELECT
            u.user_id,
            COUNT(r.rating_id) AS rating_count
        FROM users u
        LEFT JOIN ratings r
            ON u.user_id = r.user_id
        GROUP BY u.user_id
        ORDER BY rating_count DESC, u.user_id
    """)

    with engine.connect() as connection:

        users = connection.execute(
            query
        ).mappings().all()

    return {
        row["user_id"]: row["rating_count"]
        for row in users
    }


# Generate personalized recommendations
def generate_user_recommendations(user_id):

    ratings = load_ratings_from_db()

    matrix, user_ids, product_ids = (
        create_user_product_matrix(ratings)
    )

    model = train_model(matrix)

    popularity = build_popularity(ratings)

    user_lookup = {
        uid: index
        for index, uid in enumerate(user_ids)
    }

    user_index = user_lookup.get(user_id)

    recommendations = recommend_with_fallback(
        model,
        matrix,
        user_index,
        product_ids,
        popularity,
        k=100,
        top_n=10
    )

    save_recommendations(
        user_id, recommendations
    )

    return load_saved_recommendations(user_id)


# Load product catalog with rating statistics
def load_product_catalog():

    query = text("""
        SELECT
            p.product_id,
            p.product_name,
            COALESCE(p.brand, 'Unknown') AS brand,
            p.category,
            COUNT(r.rating_id) AS rating_count,
            COALESCE(
                ROUND(AVG(r.rating), 2), 0
            ) AS average_rating
        FROM products p
        LEFT JOIN ratings r
            ON p.product_id = r.product_id
        GROUP BY
            p.product_id,
            p.product_name,
            p.brand,
            p.category
        ORDER BY rating_count DESC, p.product_id
    """)

    with engine.connect() as connection:

        products = connection.execute(
            query
        ).mappings().all()

    return [dict(product) for product in products]


# Reset product pagination when filters change
def reset_catalog_page():

    st.session_state["catalog_page"] = 1


# Create a new user profile
def create_user_profile(username):

    user_id = "USER_" + username.strip()

    with engine.begin() as connection:

        result = connection.execute(
            text("""
                INSERT INTO users (user_id)
                VALUES (:user_id)
                ON CONFLICT (user_id) DO NOTHING
            """),
            {"user_id": user_id}
        )

    return user_id, result.rowcount == 1


# Save or update a product rating
def save_product_rating(user_id, product_id, rating):

    if not user_id.startswith("USER_"):
        raise ValueError(
            "Only demo profiles can rate products."
        )

    if rating not in [1, 2, 3, 4, 5]:
        raise ValueError(
            "Rating must be between 1 and 5."
        )

    with engine.begin() as connection:

        connection.execute(
            text("""
                INSERT INTO ratings (
                    user_id,
                    product_id,
                    rating,
                    reviewed_at
                )
                VALUES (
                    :user_id,
                    :product_id,
                    :rating,
                    CURRENT_TIMESTAMP
                )
                ON CONFLICT (user_id, product_id)
                DO UPDATE SET
                    rating = EXCLUDED.rating,
                    reviewed_at = CURRENT_TIMESTAMP
            """),
            {
                "user_id": user_id,
                "product_id": product_id,
                "rating": int(rating)
            }
        )

        # Remove outdated recommendations
        connection.execute(
            text("""
                DELETE FROM recommendations
                WHERE user_id = :user_id
            """),
            {"user_id": user_id}
        )


# Load rating history
def load_user_rating_history(user_id):

    query = text("""
        SELECT
            p.product_name,
            COALESCE(p.brand, 'Unknown') AS brand,
            r.rating,
            r.reviewed_at
        FROM ratings r
        INNER JOIN products p
            ON r.product_id = p.product_id
        WHERE r.user_id = :user_id
        ORDER BY r.reviewed_at DESC
    """)

    with engine.connect() as connection:

        results = connection.execute(
            query,
            {"user_id": user_id}
        ).mappings().all()

    return [dict(row) for row in results]


# Sidebar navigation
st.sidebar.title("🌸 BeautyMatch")

st.sidebar.caption(
    "Personalized Makeup Recommendation System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "For You",
        "Explore Products",
        "Rate Products",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by PostgreSQL and Machine Learning"
)


# Home page
if page == "Home":

    st.title("🌸 Welcome to BeautyMatch")

    st.subheader(
        "Find your perfect beauty match."
    )

    st.write(
        "Discover makeup products through personalized "
        "recommendations powered by machine learning."
    )

    st.divider()

    st.header("Discover BeautyMatch")

    try:

        stats = load_database_statistics()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Makeup Products",
            f"{stats['total_products']:,}"
        )

        col2.metric(
            "Users",
            f"{stats['total_users']:,}"
        )

        col3.metric(
            "Product Ratings",
            f"{stats['total_ratings']:,}"
        )

        st.success("Database connection successful!")

    except Exception:

        st.error(
            "Unable to connect to the database."
        )

    st.divider()

    st.header("How It Works")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("01. Discover")

        st.write(
            "Explore makeup products from different "
            "brands and categories."
        )

    with col2:

        st.subheader("02. Rate")

        st.write(
            "Rate products to share your beauty preferences."
        )

    with col3:

        st.subheader("03. Match")

        st.write(
            "Receive recommendations based on similar users."
        )


# Personalized recommendations page
elif page == "For You":

    st.title("🌸 Made for You")

    st.write(
        "Discover makeup products matched "
        "to your beauty preferences."
    )

    profiles = load_user_profiles()

    selected_user = st.selectbox(
        "Select your profile",
        options=list(profiles.keys()),
        format_func=lambda uid: (
            f"{uid.removeprefix('USER_')} | "
            f"{profiles[uid]} ratings"
        )
    )

    st.caption(
        "Recommendations are generated using "
        "our hybrid machine learning model."
    )

    if selected_user is not None:

        if profiles[selected_user] == 0:

            st.info(
                "Welcome! Popular products will be "
                "recommended until you rate products."
            )

        if st.button(
            "Find My Beauty Match",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Finding your beauty matches..."
                ):

                    results = generate_user_recommendations(
                        selected_user
                    )

                st.session_state[
                    "recommendation_results"
                ] = results

                st.session_state[
                    "recommendation_user"
                ] = selected_user

            except Exception:

                st.session_state.pop(
                    "recommendation_results", None
                )

                st.error(
                    "Unable to generate recommendations."
                )

    if (
        "recommendation_results" in st.session_state
        and st.session_state.get("recommendation_user")
        == selected_user
    ):

        results = st.session_state[
            "recommendation_results"
        ]

        if results.empty:

            st.info("No recommendations available.")

        else:

            st.success(
                f"{len(results)} beauty matches found!"
            )

            st.header("Your Top Beauty Matches")

            for index in range(0, len(results), 2):

                columns = st.columns(2)

                for offset, column in enumerate(columns):

                    position = index + offset

                    if position >= len(results):
                        continue

                    product = results.iloc[position]

                    with column:

                        with st.container(border=True):

                            st.caption(
                                f"MATCH #{product['recommendation_rank']}"
                            )

                            st.subheader(
                                product["product_name"]
                            )

                            if product["method"] == "Personalized":

                                st.metric(
                                    "Predicted Rating",
                                    f"{product['predicted_rating']:.2f}/5"
                                )

                                st.caption(
                                    f"Supported by "
                                    f"{product['support']} "
                                    f"similar users"
                                )

                                st.write("✨ Personalized")

                            else:

                                st.metric(
                                    "Average Rating",
                                    f"{product['predicted_rating']:.2f}/5"
                                )

                                st.write("🌷 Popular")

            st.caption(
                "Recommendations saved to PostgreSQL."
            )


# Product exploration page
elif page == "Explore Products":

    st.title("🌷 Explore Makeup Products")

    st.write(
        "Find your favorite products, brands "
        "and beauty essentials."
    )

    products = load_product_catalog()

    search = st.text_input(
        "Search products",
        placeholder="Search makeup products...",
        key="catalog_search",
        on_change=reset_catalog_page
    )

    col1, col2, col3 = st.columns(3)

    brands = sorted({
        product["brand"]
        for product in products
    })

    categories = sorted({
        product["category"]
        for product in products
    })

    with col1:

        selected_brand = st.selectbox(
            "Brand",
            ["All Brands"] + brands,
            key="catalog_brand",
            on_change=reset_catalog_page
        )

    with col2:

        selected_category = st.selectbox(
            "Category",
            ["All Categories"] + categories,
            key="catalog_category",
            on_change=reset_catalog_page
        )

    with col3:

        sort_by = st.selectbox(
            "Sort by",
            [
                "Most Popular",
                "Highest Rated",
                "Product Name"
            ],
            key="catalog_sort",
            on_change=reset_catalog_page
        )

    filtered_products = []

    for product in products:

        if search.strip().lower() not in (
            product["product_name"].lower()
        ):
            continue

        if (
            selected_brand != "All Brands"
            and product["brand"] != selected_brand
        ):
            continue

        if (
            selected_category != "All Categories"
            and product["category"] != selected_category
        ):
            continue

        filtered_products.append(product)

    if sort_by == "Most Popular":

        filtered_products.sort(
            key=lambda p: p["rating_count"],
            reverse=True
        )

    elif sort_by == "Highest Rated":

        filtered_products.sort(
            key=lambda p: (
                p["average_rating"],
                p["rating_count"]
            ),
            reverse=True
        )

    else:

        filtered_products.sort(
            key=lambda p: p["product_name"].lower()
        )

    st.divider()

    st.caption(
        f"{len(filtered_products):,} products found"
    )

    if not filtered_products:

        st.info(
            "No products match your search."
        )

    else:

        page_size = 12

        total_pages = (
            len(filtered_products) + page_size - 1
        ) // page_size

        if (
            "catalog_page" not in st.session_state
            or st.session_state["catalog_page"] > total_pages
        ):

            st.session_state["catalog_page"] = 1

        current_page = st.selectbox(
            "Page",
            options=range(1, total_pages + 1),
            key="catalog_page"
        )

        start = (current_page - 1) * page_size
        end = start + page_size

        visible_products = filtered_products[start:end]

        for index in range(
            0, len(visible_products), 2
        ):

            columns = st.columns(2)

            for offset, column in enumerate(columns):

                position = index + offset

                if position >= len(visible_products):
                    continue

                product = visible_products[position]

                with column:

                    with st.container(border=True):

                        st.caption(
                            f"{product['brand']} | "
                            f"{product['category']}"
                        )

                        st.text(
                            product["product_name"]
                        )

                        if product["rating_count"] > 0:

                            st.metric(
                                "Average Rating",
                                f"{product['average_rating']:.2f}/5"
                            )

                        else:

                            st.write("Not rated yet")

                        st.caption(
                            f"{product['rating_count']} ratings"
                        )

        st.caption(
            f"Page {current_page} of {total_pages}"
        )


# Product rating page
elif page == "Rate Products":

    st.title("⭐ Rate Products")

    st.write(
        "Share your beauty preferences "
        "and get better recommendations."
    )

    st.caption(
        "Demo profiles are used for this academic project."
    )

    st.header("Create Your Profile")

    with st.form("create_profile_form"):

        username = st.text_input(
            "Choose a unique username",
            max_chars=30
        )

        create_profile = st.form_submit_button(
            "Create Profile",
            type="primary"
        )

    if create_profile:

        clean_username = username.strip()

        if not clean_username:

            st.warning("Please enter a username.")

        elif not all(
            character.isalnum() or character == "_"
            for character in clean_username
        ):

            st.warning(
                "Use only letters, numbers and underscores."
            )

        else:

            try:

                user_id, created = create_user_profile(
                    clean_username
                )

                if created:

                    st.success(
                        f"Profile created: {clean_username}"
                    )

                    st.session_state["rating_user"] = user_id

                else:

                    st.warning(
                        "This username already exists."
                    )

            except Exception:

                st.error("Unable to create profile.")

    st.divider()

    st.header("Rate a Makeup Product")

    profiles = load_user_profiles()

    demo_profiles = [
        uid for uid in profiles
        if uid.startswith("USER_")
    ]

    if not demo_profiles:

        st.info(
            "Create your own profile before rating products."
        )

    else:

        if st.session_state.get(
            "rating_user"
        ) not in demo_profiles:

            st.session_state["rating_user"] = demo_profiles[0]

        selected_user = st.selectbox(
            "Select your profile",
            options=demo_profiles,
            key="rating_user",
            format_func=lambda uid: (
                f"{uid.removeprefix('USER_')} | "
                f"{profiles[uid]} ratings"
            )
        )

        products = load_product_catalog()

        product_search = st.text_input(
            "Search for a product to rate",
            placeholder="Example: NYX lipstick"
        )

        matching_products = [
            product for product in products
            if product_search.strip().lower()
            in product["product_name"].lower()
        ]

        product_lookup = {
            product["product_id"]: product
            for product in matching_products
        }

        if not product_lookup:

            st.info("No matching products found.")

        else:

            selected_product = st.selectbox(
                "Select a makeup product",
                options=list(product_lookup.keys()),
                format_func=lambda pid: (
                    product_lookup[pid]["product_name"]
                )
            )

            product = product_lookup[selected_product]

            st.caption(
                f"{product['brand']} | "
                f"{product['category']}"
            )

            rating = st.radio(
                "Your Rating",
                options=[1, 2, 3, 4, 5],
                index=4,
                horizontal=True,
                format_func=lambda value: "⭐" * value
            )

            if st.button(
                "Save My Rating",
                type="primary"
            ):

                try:

                    save_product_rating(
                        selected_user,
                        selected_product,
                        rating
                    )

                    st.session_state.pop(
                        "recommendation_results", None
                    )

                    st.session_state.pop(
                        "recommendation_user", None
                    )

                    st.success(
                        "Your rating has been saved successfully!"
                    )

                    st.info(
                        "Visit For You to generate "
                        "updated recommendations."
                    )

                except Exception:

                    st.error("Unable to save your rating.")

        st.divider()

        st.header("Your Rating History")

        history = load_user_rating_history(
            selected_user
        )

        if history:

            st.metric(
                "Products Rated",
                len(history)
            )

            st.dataframe(
                history,
                hide_index=True
            )

        else:

            st.info(
                "You have not rated any products yet."
            )


# Model performance page
elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Explore the performance of our hybrid "
        "makeup recommendation system."
    )

    metrics_path = (
        Path(__file__).resolve().parent
        / "model_metrics.json"
    )

    try:

        with metrics_path.open(
            "r", encoding="utf-8"
        ) as file:

            metrics = pd.DataFrame(
                json.load(file)
            )

        hybrid = metrics[
            metrics["method"] == "Hybrid"
        ].iloc[0]

        st.header("Hybrid Model Results")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Precision@10",
            f"{hybrid['precision']:.2%}"
        )

        col2.metric(
            "Recall@10",
            f"{hybrid['recall']:.2%}"
        )

        col3.metric(
            "F1-score@10",
            f"{hybrid['f1_score']:.2%}"
        )

        col4.metric(
            "User Coverage",
            f"{hybrid['coverage']:.2%}"
        )

        st.caption(
            f"Evaluated users: "
            f"{int(hybrid['evaluated_users']):,} | "
            "k = 100 | Top 10 recommendations"
        )

        st.divider()

        st.header("Model Comparison")

        chart_data = metrics.set_index("method")[
            ["precision", "recall", "f1_score"]
        ] * 100

        chart_data.columns = [
            "Precision",
            "Recall",
            "F1-score"
        ]

        st.bar_chart(
            chart_data,
            color=[
                "#C47795",
                "#A24C70",
                "#DEB7C8"
            ],
            stack=False,
            y_label="Performance (%)"
        )

        st.subheader("Detailed Results")

        display_metrics = metrics.copy()

        for column in [
            "precision",
            "recall",
            "f1_score",
            "coverage"
        ]:

            display_metrics[column] = (
                display_metrics[column].map(
                    lambda value: f"{value:.2%}"
                )
            )

        display_metrics["execution_time"] = (
            display_metrics["execution_time"].round(4)
        )

        display_metrics = display_metrics.rename(
            columns={
                "method": "Method",
                "evaluated_users": "Evaluated Users",
                "precision": "Precision@10",
                "recall": "Recall@10",
                "f1_score": "F1-score@10",
                "coverage": "Coverage",
                "execution_time": "Time (seconds)"
            }
        )

        st.dataframe(
            display_metrics,
            hide_index=True
        )

        # Recommendation coverage chart
        st.subheader("Recommendation Coverage")

        coverage_data = metrics[
            ["method", "coverage"]
        ].copy()

        coverage_data["coverage"] = (
            coverage_data["coverage"] * 100
        )

        coverage_data["label"] = (
            coverage_data["coverage"].map(
                lambda value: f"{value:.2f}%"
            )
        )

        coverage_base = alt.Chart(
            coverage_data
        ).encode(
            x=alt.X(
                "method:N",
                title="Recommendation Method",
                axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(
                "coverage:Q",
                title="Coverage (%)",
                scale=alt.Scale(
                    domain=[0, 100],
                    nice=False
                ),
                axis=alt.Axis(
                    values=[0, 25, 50, 75, 100],
                    labelExpr="datum.value + '%'"
                )
            )
        )

        coverage_bars = coverage_base.mark_bar(
            color="#C47795",
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5
        ).encode(
            tooltip=[
                alt.Tooltip(
                    "method:N",
                    title="Method"
                ),
                alt.Tooltip(
                    "label:N",
                    title="Coverage"
                )
            ]
        )

        coverage_labels = coverage_base.mark_text(
            dy=15,
            color="#FFFFFF",
            fontSize=13,
            fontWeight="bold"
        ).encode(
            text="label:N"
        )

        coverage_chart = (
            coverage_bars + coverage_labels
        ).properties(
            height=300
        )

        st.altair_chart(coverage_chart)

        st.caption(
            "Coverage measures the proportion of "
            "evaluated users receiving recommendations."
        )

        st.divider()

        # Memory comparison
        st.header("Memory Efficiency")

        st.caption(
            "Recorded benchmark results from "
            "the original dataset."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Dense Matrix",
            "141.72 MB"
        )

        col2.metric(
            "Sparse Matrix",
            "0.3783 MB"
        )

        col3.metric(
            "Memory Reduction",
            "99.73%"
        )

        memory_data = pd.DataFrame({
            "Matrix Type": [
                "Dense Matrix",
                "Sparse Matrix"
            ],
            "Memory (MB)": [
                141.72,
                0.3783
            ],
            "Label": [
                "141.72 MB",
                "0.3783 MB"
            ]
        })

        memory_base = alt.Chart(
            memory_data
        ).encode(
            x=alt.X(
                "Memory (MB):Q",
                title="Memory Usage (MB)",
                scale=alt.Scale(
                    domain=[0, 160],
                    nice=False
                ),
                axis=alt.Axis(
                    values=[0, 40, 80, 120, 160]
                )
            ),
            y=alt.Y(
                "Matrix Type:N",
                title=None,
                sort=[
                    "Dense Matrix",
                    "Sparse Matrix"
                ]
            )
        )

        memory_bars = memory_base.mark_bar(
            color="#C47795",
            cornerRadiusEnd=5,
            size=45
        ).encode(
            tooltip=[
                alt.Tooltip(
                    "Matrix Type:N",
                    title="Matrix"
                ),
                alt.Tooltip(
                    "Label:N",
                    title="Memory Usage"
                )
            ]
        )

        memory_labels = memory_base.mark_text(
            align="left",
            baseline="middle",
            dx=8,
            color="#753A53",
            fontSize=13,
            fontWeight="bold"
        ).encode(
            text="Label:N"
        )

        memory_chart = (
            memory_bars + memory_labels
        ).properties(
            height=180
        )

        st.altair_chart(memory_chart)

        st.caption(
            "The dense matrix size is theoretical. "
            "The sparse matrix size represents the "
            "measured CSR storage arrays, not total "
            "application memory usage."
        )

        st.divider()

        st.header("Model Information")

        st.markdown("""
        - **Algorithm:** User-based kNN
        - **Similarity:** Cosine Similarity
        - **Neighbors:** 100
        - **Score Adjustment:** Support-based Shrinkage
        - **Data Structure:** CSR Sparse Matrix
        - **Fallback:** Popularity-based recommendations
        - **Database:** PostgreSQL
        - **Relevant Ratings:** 4 and 5 stars
        - **Training Ratings:** 34,010
        - **Test Ratings:** 6,526
        - **Original Dataset Sparsity:** 99.89%
        """)

        st.header("Evaluation Notes")

        st.info(
            "The hybrid model combines personalized "
            "recommendations with popular products "
            "to address the cold start problem."
        )

        st.warning(
            "The dataset is highly sparse. "
            "Coverage does not represent accuracy. "
            "Model selection and comparison used "
            "the same held-out data, so these results "
            "are not an independent final test."
        )

        st.caption(
            "These metrics represent the original "
            "dataset evaluation, not live performance "
            "after new user ratings."
        )

    except (OSError, ValueError, KeyError, IndexError, TypeError):

        st.error(
            "Unable to load model evaluation results."
        )

        st.info(
            "Check the model_metrics.json file."
        )


# Footer
st.divider()

st.caption(
    "BeautyMatch | Database and Machine Learning Integration Project"
)
