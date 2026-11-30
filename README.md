# House Price Prediction

Predicts house prices with machine learning.

- `House_Price_Prediction.ipynb`: Google Colab notebook
- `app.py`: Streamlit web app
- `requirements.txt`: libraries the app needs
- `Housing.csv`: dataset (you add this)

Dataset: https://www.kaggle.com/datasets/yasserh/housing-prices-dataset

## 1. Run in Google Colab
1. Open https://colab.research.google.com
2. File > Upload notebook > `House_Price_Prediction.ipynb`
3. Runtime > Run all
4. At Step 2, click **Choose Files** and select `Housing.csv`

## 2. Upload to GitHub
1. On github.com, create a new repository (for example `house-price-prediction`)
2. Click **Add file > Upload files**
3. Add `app.py`, `requirements.txt`, `README.md`, the notebook and `Housing.csv`
4. Click **Commit changes**

## 3. Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io and sign in with GitHub
2. Click **Create app** and choose to deploy from GitHub
3. Select your repository, branch `main`, main file `app.py`
4. Click **Deploy**

## Run on your computer (optional)
    pip install -r requirements.txt
    streamlit run app.py
