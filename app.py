import streamlit as st
from sqlalchemy import text
from database import engine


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
        result = connection.execute(query).mappings().one()

    return dict(result)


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

    st.title("Personalized Recommendations")

    st.info("This feature is under development.")


# Product exploration page
elif page == "Explore Products":

    st.title("Explore Makeup Products")

    st.info("This feature is under development.")


# Product rating page
elif page == "Rate Products":

    st.title("Rate Products")

    st.info("This feature is under development.")


# Model performance page
elif page == "Model Performance":

    st.title("Model Performance")

    st.info("This feature is under development.")


# Footer
st.divider()

st.caption(
    "BeautyMatch | Database and Machine Learning Integration Project"
)
