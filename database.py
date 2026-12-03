import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

load_dotenv()

# Database connection settings
database_url = URL.create(
    drivername="postgresql+psycopg2",
    username="beautymatch_user",
    password=os.environ["POSTGRES_PASSWORD"],
    host="127.0.0.1",
    port=5433,
    database="beautymatch"
)

engine = create_engine(database_url)

# Test database connection
if __name__ == "__main__":
    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT current_database()")
        )
        print("Database connection successful!")
        print("Database:", result.scalar())
