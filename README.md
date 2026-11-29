# Sonar – Music Recommendation System

A web-based music recommendation system that helps users discover songs based on their musical preferences. Sonar combines content-based filtering, neural embeddings and popularity-based recommendations to provide different ways of discovering music.

## Application Preview

![Sonar Music Recommendation System](screenshots/music_homepage.png)

## Project Overview

Sonar is a music recommendation project built using Python and machine learning techniques. It uses a Spotify tracks dataset containing 6,177 tracks to support music discovery and personalised recommendations.

The system allows users to explore available tracks, search for music, filter songs by genre and receive recommendations based on a selected track.

## Key Features

- **Music Search:** Search for tracks using song titles, artists and other available metadata.
- **Genre Filtering:** Browse and filter tracks by music genre.
- **Music Recommendations:** Generate recommendations based on a selected track.
- **Multiple Recommendation Methods:** Compare recommendations using different approaches.
- **Popularity-Based Recommendations:** Discover popular tracks from the dataset.
- **Interactive Web Interface:** Explore tracks and recommendations through a browser-based interface.
- **Listening Trail:** Navigate through selected tracks and recommendations.

## Recommendation Methods

Sonar supports four recommendation methods:

| Method | Description |
|---|---|
| Metadata Similarity | Uses TF-IDF vectorisation and cosine similarity to identify tracks with similar metadata. |
| Neural Embeddings | Uses pre-trained neural network embeddings to calculate track similarity. |
| Blended Recommendations | Combines metadata similarity and neural embedding similarity. |
| Popularity-Based | Recommends tracks based on their popularity scores. |

## Technologies Used

- **Python** – Main programming language.
- **Pandas** – Data manipulation and preprocessing.
- **NumPy** – Numerical computations.
- **Scikit-learn** – TF-IDF vectorisation and cosine similarity.
- **Joblib** – Loading pre-trained model embeddings.
- **Flask** – Backend API and web application.
- **HTML, CSS and JavaScript** – Frontend development.

## Project Structure

```text
music_recommender_system/
│
├── app/
│   ├── static/
│   │   ├── index.html
│   │   ├── style.css
│   │   └── app.js
│   ├── dashboard.py
│   └── server.py
│
├── data/
│   ├── processed/
│   └── spotify_tracks.csv
│
├── models/
│   └── embeddings.joblib
│
├── src/
│   ├── preprocess.py
│   └── other project modules
│
├── screenshots/
│   └── music_homepage.png
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/cate0123/music_recommender_system.git
```

### 2. Navigate to the project directory

```bash
cd music_recommender_system
```

### 3. Install the web application dependencies

```bash
pip install flask pandas scikit-learn joblib numpy
```

### 4. Prepare the dataset

If the processed dataset is not already available, run:

```bash
python main.py
```

This loads and preprocesses the raw Spotify tracks dataset and generates the training, validation and testing splits.

### 5. Start the web application

```bash
python app/server.py
```

### 6. Open the application

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

**Note:** The web application uses the pre-trained embeddings stored in `models/embeddings.joblib`. TensorFlow is not required to run the web interface. The raw dataset and pre-trained embeddings must also be available in their expected project locations.

## API Endpoints

The Flask application provides the following endpoints:

| Endpoint | Purpose |
|---|---|
| `/api/meta` | Returns dataset statistics and available recommendation methods. |
| `/api/search` | Searches and filters music tracks. |
| `/api/random` | Returns a selection of random popular tracks. |
| `/api/recommend` | Generates recommendations for a selected track. |

## Dataset

The project uses a Spotify tracks dataset containing 6,177 records after preprocessing. The dataset provides track information and metadata used for searching, filtering and generating recommendations.

## Future Improvements

- Improve recommendation personalisation using user listening preferences.
- Introduce additional recommendation evaluation metrics.
- Expand the music dataset.
- Improve recommendation diversity and discovery.
- Deploy the application to a cloud hosting platform.

## Author

**Risuna Advocate Hlatshwayo**

ICT Graduate | Data Science | Machine Learning | Artificial Intelligence

GitHub: [cate0123](https://github.com/cate0123)