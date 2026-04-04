# Smart Crop Advisory System

This project provides a smart advisory system for small and marginal farmers, offering crop recommendations based on various factors like soil type, weather, and location.

## Features

- ML-based crop recommendation engine using real dataset
- Weather integration
- Soil analysis
- User-friendly web interface

## Dataset

The project uses the Crop Recommendation Dataset from Kaggle: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

Download the dataset (Crop_recommendation.csv) and place it in the `data/` folder.

## Installation

1. Ensure Python is installed.
2. Install dependencies: `pip install -r requirements.txt`
3. Download the dataset and place in `data/Crop_recommendation.csv`
4. Run the training script: `python train_model.py`
5. Run the app: `python app.py`

## Usage

Access the web app at http://localhost:5000

Enter the required parameters to get crop recommendations.