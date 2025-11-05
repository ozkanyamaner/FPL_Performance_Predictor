# 🧩 Project Gameplan: Predicting FPL Player Performance & Clustering Player Types

## ⚽ Project Title  
**Forecasting FPL Player Points and Grouping Players by Playstyle**

---

## 🎯 Goal  
Predict each player’s Fantasy Premier League (FPL) points for the next gameweek and group players with similar playstyles and performance profiles.

- **Course topic:** Clustering algorithms (k-means, DBSCAN, evaluation)
- **New technique:** Regression model (e.g., XGBoost) for player performance prediction

---

## 📊 Data  
- **Main source:** Official FPL API  
  - `bootstrap-static` → player stats, prices, positions  
  - `element-summary/{id}` → weekly player history  
- **Optional:** Match or team performance data (e.g., football-data.co.uk)
- **Filter:** Include only players with more than 300 minutes played

**Deliverable:**  
`data/players_clean.csv`

---

## 🗓️ 4-Week Plan

### **Week 1 – Data Collection & Cleaning**
**Goal:** Get clean, structured player data ready for analysis.  

**Tasks:**
1. Fetch data from the FPL API (player details, history, fixtures).  
2. Combine data into one DataFrame: player, team, gameweek, points, goals, assists, price, minutes.  
3. Clean and filter inactive players (e.g., `minutes < 300`).  
4. Save the processed dataset for modeling.  

**Deliverable:**  
`data/players_clean.csv`

---

### **Week 2 – Feature Engineering & Modeling (Part 1)**
**Goal:** Build the first version of the predictive model.  

**Tasks:**
1. Compute per-90-minute stats (goals, assists, shots, etc.).  
2. Add rolling averages (last 3–5 games).  
3. Split data into training and test sets (e.g., past vs recent gameweeks).  
4. Train a regression model (e.g., XGBoost or Linear Regression) to predict **next-week points**.  
5. Evaluate using MAE and RMSE against a simple baseline (e.g., last game’s points).  

**Deliverable:**  
`models/player_performance_model.pkl` + `results/model_metrics.csv`

---

### **Week 3 – Player Clustering & Insights**
**Goal:** Group players into similar playstyle clusters and interpret the results.  

**Tasks:**
1. Select normalized performance features (e.g., goals/90, assists/90, key passes/90).  
2. Apply **k-means** clustering (and optionally test DBSCAN).  
3. Evaluate cluster quality (Davies–Bouldin or silhouette score).  
4. Visualize clusters with PCA or t-SNE (2D plots).  
5. Label cluster types (e.g., “Goal Poachers”, “Playmakers”, “Defensive Mids”).  

**Deliverable:**  
`outputs/cluster_labels.csv` + `plots/player_clusters.png`

---

### **Week 4 – Evaluation, Visualization & Reporting**
**Goal:** Finalize results, create visuals, and write the report.  

**Tasks:**
1. Summarize model performance (prediction errors, top predicted players).  
2. Compare clusters by position, price, or average points.  
3. Create visualizations:  
   - Actual vs predicted points scatterplot  
   - Cluster map of player groups  
4. Write final report (≤11,000 characters without spaces):  
   - Introduction & motivation  
   - Data & preprocessing  
   - Methods (model + clustering)  
   - Results & discussion  
   - New technique (regression model)  
   - Conclusion  
5. Prepare and clean up the final Jupyter Notebook.  

**Deliverables:**  
- `report.pdf`  
- `notebook.ipynb`  
- `plots/` folder with visuals  

---

## 🧰 Tools Overview
| Step | Tools |
|------|-------|
| Data collection | `requests`, `pandas`, `numpy` |
| Modeling | `xgboost`, `scikit-learn` |
| Clustering | `scikit-learn` (k-means, DBSCAN) |
| Visualization | `matplotlib`, `seaborn`, `plotly` |
| Reporting | `Jupyter Notebook`, `Markdown`, `PDF` |

---

## 📆 Timeline Overview
| Week | Focus | Main Output |
|------|--------|-------------|
| 1 | Data cleaning | `players_clean.csv` |
| 2 | Feature engineering + modeling | `model_metrics.csv` |
| 3 | Clustering & insights | `cluster_labels.csv` + plots |
| 4 | Evaluation & report | `report.pdf` + `notebook.ipynb` |



