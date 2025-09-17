
# Stockipedia Pro - Fixed release

Run locally:
1. python3 -m venv venv
2. source venv/bin/activate
3. pip install -r requirements.txt
4. streamlit run streamlit_stockipedia_pro.py

Notes:
- The app estimates historical directional accuracy and will warn if it's below 80%.
- The app cannot guarantee future accuracy. Use the backtest estimate to judge reliability.
- Provide FinancialModelingPrep API key in the sidebar to enable news and fundamentals.
