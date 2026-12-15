# Food Delivery Time Predictor

A Streamlit app that shows real food delivery orders and predicts delivery time from inputs you control with sliders and dropdowns.

**Live app:** (paste your Streamlit Cloud link here after deploying)

## Dataset
Food Delivery Dataset by Gaurav Malik, on Kaggle (about 45,000 orders).
https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset

Download `train.csv` and put it next to `app.py`. If the file is missing, the app asks you to upload it.

## What the app does
- **Data explorer:** sidebar filters (city type, traffic, max distance), KPI cards and a table.
- **Charts:** seaborn histogram, box plot, bar plot, scatter plot and a traffic x weather heatmap.
- **Predict:** sliders and dropdowns (distance, hour, weather, traffic, vehicle, rider age and so on) feed a random forest model. It shows the predicted minutes, model error (MAE) and R², plus a what-if curve of time against distance.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Put `app.py`, `train.csv`, `requirements.txt`, `README.md` and `PROMPTS.md` in a GitHub repo.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click New app, pick the repo, branch `main`, main file `app.py`.
4. Click Deploy. You get a public link in a minute or two.

`train.csv` is under 100 MB, so it fits on GitHub normally.

## AI disclosure
Code was generated with Claude (Anthropic). All prompts are listed in `PROMPTS.md`.
