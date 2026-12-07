
# 🌸 BeautyMatch

### Personalized Makeup Recommendation System

BeautyMatch is a hybrid makeup recommendation system that integrates PostgreSQL with machine learning to provide personalized product recommendations based on user preferences and product ratings.

This project was developed for the Database Management System course as a Database and Machine Learning Integration project.

---

## 🌷 Project Overview

BeautyMatch helps users discover makeup products through collaborative filtering and popularity-based recommendations.

The system retrieves data directly from PostgreSQL, processes user-product interactions, generates recommendations, and stores recommendation results back in the database.

An interactive Streamlit interface allows users to explore products, create demo profiles, rate products, receive recommendations, and examine model performance.

---

## Features

- Personalized makeup recommendations
- User-based k-Nearest Neighbors (kNN)
- Cosine similarity
- Hybrid recommendation strategy
- Popularity-based cold-start solution
- Product search and filtering
- Flexible keyword-based search
- User profile creation
- Product rating and rating updates
- Rating history
- PostgreSQL recommendation storage
- Model performance dashboard
- Sparse matrix memory optimization
- Responsive product cards
- Customized pink and cream interface

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| PostgreSQL 16 | Relational database |
| Docker | Database containerization |
| Docker Compose | Container management |
| SQLAlchemy | Database integration |
| Psycopg2 | PostgreSQL connection |
| Pandas | Data processing |
| NumPy | Numerical operations |
| SciPy | Sparse matrix representation |
| Scikit-learn | Machine learning |
| Streamlit | User interface |
| Altair | Data visualization |
| Git | Version control |

---

## Dataset

The project uses the Amazon Beauty dataset provided by the McAuley Lab.

The original Beauty dataset was filtered to include makeup-related products and their associated user ratings.

### Original Processed Dataset

| Description | Value |
|---|---:|
| Makeup products | 2,626 |
| Users | 13,492 |
| Product ratings | 40,536 |
| Matrix sparsity | 99.89% |
| Training ratings | 34,010 |
| Test ratings | 6,526 |
| Training ratio | 83.90% |
| Test ratio | 16.10% |

The application displays live database statistics. These values may increase when new demo profiles and ratings are added.

Dataset source:

https://mcauleylab.ucsd.edu/public_datasets/data/amazon/datasets.html

---

## System Architecture

BeautyMatch follows a single-machine architecture consisting of three main layers:

1. Presentation Layer
   - Streamlit web interface
   - User profiles
   - Product exploration
   - Ratings and recommendations

2. Application and Machine Learning Layer
   - Python
   - Data processing
   - kNN recommendation model
   - Hybrid recommendation strategy

3. Database Layer
   - PostgreSQL 16
   - Docker container
   - Persistent database storage

The application connects to PostgreSQL through SQLAlchemy and Psycopg2 using TCP/IP.

Machine learning operations are performed in Python using data retrieved directly from the database.

---

## Database Design

The relational database consists of four main tables.

| Table | Description |
|---|---|
| users | Stores user identifiers |
| products | Stores makeup product information |
| ratings | Stores user-product ratings |
| recommendations | Stores generated recommendations |

Primary keys, foreign keys, unique constraints, and indexes are used to maintain data integrity and support efficient database operations.

Each user can rate a product once. Existing ratings can be updated without creating duplicate records.

Generated recommendations are stored in PostgreSQL and retrieved by the user interface.

---

## Machine Learning Model

BeautyMatch uses user-based collaborative filtering with the k-Nearest Neighbors algorithm.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | User-based kNN |
| Similarity metric | Cosine similarity |
| Number of neighbors | 100 |
| Recommendation count | Top 10 |
| Data structure | CSR sparse matrix |
| Score adjustment | Support-based shrinkage |
| Fallback method | Product popularity |

The recommendation process consists of the following steps:

1. Retrieve ratings from PostgreSQL.
2. Construct a sparse user-product matrix.
3. Fit the kNN model.
4. Identify similar users.
5. Generate personalized product scores.
6. Exclude previously rated products.
7. Apply popularity-based recommendations when necessary.
8. Save the recommendation results to PostgreSQL.
9. Display the recommendations in Streamlit.

### Cold-Start Problem

New users do not have enough rating history for personalized collaborative filtering.

BeautyMatch addresses this limitation by recommending popular products until sufficient user interactions become available.

---

## Model Evaluation

Three recommendation approaches were evaluated:

- Personalized collaborative filtering
- Popularity-based recommendations
- Hybrid recommendation system

A total of 4,617 users were included in the evaluation.

Ratings of 4 and 5 stars were considered relevant.

### Evaluation Results

| Method | Precision@10 | Recall@10 | F1-score@10 | Coverage | Time (s) |
|---|---:|---:|---:|---:|---:|
| Personalized | 1.26% | 10.52% | 2.19% | 99.96% | 5.8236 |
| Popularity | 0.62% | 5.80% | 1.11% | 100.00% | 0.1273 |
| Hybrid | 1.26% | 10.56% | 2.19% | 100.00% | 5.8757 |

The hybrid recommendation approach achieved full user coverage while maintaining the benefits of personalized recommendations.

Coverage represents recommendation availability, not prediction accuracy.

The dataset is highly sparse, which limits recommendation accuracy.

The same held-out dataset was used for parameter selection and model comparison. Therefore, these results do not represent an independent final test.

---

## Memory Efficiency

A CSR sparse matrix was used instead of a dense user-product matrix.

| Matrix Representation | Memory Usage |
|---|---:|
| Dense float32 matrix | 141.72 MB |
| CSR sparse matrix | 0.3783 MB |
| Memory reduction | 99.73% |

Sparse matrix representation significantly reduces matrix storage requirements because most user-product interactions are missing.

These values represent matrix storage requirements rather than total application RAM usage.

---

## Project Structure

```text
BeautyMatch/
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── app.py
├── benchmark.py
├── compose.yaml
├── database.py
├── evaluate.py
├── evaluate_final.py
├── import_data.py
├── model_metrics.json
├── prepare_data.py
├── recommender.py
├── requirements.txt
├── save_recommendations.py
├── schema.sql
├── test_fallback.py
├── test_recommender.py
└── README.md
```

The local data directory, virtual environment, and private environment configuration are excluded from version control.

---

## Installation and Setup

### Prerequisites

- Python 3.12
- Docker Desktop
- Docker Compose
- Git

### 1. Open the Project Directory

Clone the BeautyMatch repository or download the project files.

Open a terminal in the project directory.

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Open the `.env` file and configure a PostgreSQL password.

```env
POSTGRES_PASSWORD=your_password_here
```

Do not commit the private `.env` file.

### 5. Start PostgreSQL

```bash
docker compose up -d
```

Check the running container:

```bash
docker ps
```

### 6. Create the Database Schema

```bash
docker exec -i beautymatch-db psql \
-U beautymatch_user \
-d beautymatch \
-v ON_ERROR_STOP=1 \
--single-transaction < schema.sql
```

### 7. Download the Dataset

Create the data directory:

```bash
mkdir -p data
```

Download the following files into the data directory:

- [Beauty Product Metadata](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/meta_Beauty.csv.gz)
- [Beauty 5-core Reviews](https://mcauleylab.ucsd.edu/public_datasets/data/amazon/categoryFiles/reviews_Beauty_5.json.gz)

Keep the original filenames.

### 8. Prepare and Import the Dataset

```bash
python prepare_data.py
python import_data.py
```

### 9. Check the Database Connection

```bash
python database.py
```

### 10. Start the Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://127.0.0.1:8501

---

## Application Pages

### 🌸 Home

Displays database statistics and introduces the recommendation system.

### 🌸 For You

Generates personalized or popularity-based recommendations and saves them to PostgreSQL.

### 🌷 Explore Products

Allows users to search, filter, sort, and explore makeup products.

### ⭐ Rate Products

Allows users to create demo profiles, rate products, update existing ratings, and view rating history.

### 📊 Model Performance

Displays evaluation metrics, model comparisons, coverage, memory efficiency, and model limitations.

---

## Testing

Run the recommendation system tests:

```bash
python test_recommender.py
python test_fallback.py
```

Run model evaluation:

```bash
python evaluate.py
python evaluate_final.py
```

Run the performance benchmark:

```bash
python benchmark.py
```

To reproduce the original evaluation results, use the original dataset before adding demo users and ratings.

### User Interface Testing

The following features were manually tested:

- Database connectivity
- Profile creation
- Duplicate username prevention
- Cold-start recommendations
- Product search and filtering
- New product ratings
- Existing rating updates
- Rating history
- Recommendation generation
- Recommendation persistence
- Previously rated product exclusion
- Model performance visualization

---

## Limitations

- High dataset sparsity
- Limited recommendation accuracy
- Historical product and rating data
- Limited product metadata
- No skin-type or skin-tone information
- Demo profiles without authentication
- Local single-machine deployment

---

## Future Improvements

- Content-based recommendation methods
- Product image integration
- Skin-type and skin-tone filtering
- User authentication
- More recent product datasets
- Additional model evaluation
- Independent validation and test datasets
- Improved recommendation diversity
- Cloud deployment and scalability

---

## Stopping the Application

Stop Streamlit using:

```text
Control + C
```

Stop the PostgreSQL container:

```bash
docker compose stop
```

The PostgreSQL data volume preserves database records between sessions.

---

## References

- McAuley Lab — Amazon Product Data
- Scikit-learn Documentation
- SciPy Documentation
- PostgreSQL Documentation
- Streamlit Documentation
- Docker Documentation

---

## Author

## Author

**Ceren Gündoğdu**

Computer Engineering

**Course:** Database Management System

**Project:** Database and Machine Learning Integration

2026

🌷 BeautyMatch — Find your perfect beauty match.
