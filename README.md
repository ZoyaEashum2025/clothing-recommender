# Online Clothing Store — Product Recommendation System (DS-505, Scenario 7)

**Student:** Zoya Eashum (Roll No. 17)  
**Course:** DS-505 Data Mining — MNS University of Agriculture, Multan  
**Random Seed:** `42` (reproducible synthetic generation)

## Project Structure
- `project.py`: Synthetic clothing catalogue & transaction generator, Apriori vs. FP-Growth sensitivity analysis, cosine similarity fallback, offline evaluation, EDA plots, and `models/artifact.joblib`.
- `recommend.py`: Command-line interface for top-K recommendations with rule/similarity evidence.
- `app.py`: Streamlit dashboard with Customer View, Store Insights (EDA charts), and Rules Explorer (support & confidence sliders).
- `tests/test_project.py`: Unit tests (`pytest`).
- `data/`: Generated `product_catalogue.csv` and `clothing_transactions.csv`.
- `reports/`: EDA charts (`eda_*.png`), `support_sensitivity.csv`, and `offline_evaluation.csv`.
- `models/`: Saved `artifact.joblib`.

## Setup & Run
```powershell
pip install -r requirements.txt
py project.py
py recommend.py --items P101 --sale --top-k 5
py -m pytest -v
streamlit run app.py