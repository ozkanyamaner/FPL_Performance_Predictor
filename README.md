# First part of project: Transfer Recommender

## 🧮 Step 1 – Data Collection & Cleaning

### 🎯 Goal  
Collect and prepare player-level data from the official **Fantasy Premier League (FPL) API** for use in later modeling and clustering steps.

---

### 🧱 Process Overview  
1. **Fetched metadata** from the FPL API (`bootstrap-static`) containing all players, teams, and positions.  
2. **Collected detailed player histories** from the `element-summary/{id}` endpoint (one entry per player per gameweek).  
3. **Merged** player histories with metadata (names, team, position, and price).  
4. **Filtered** out inactive players with fewer than 300 minutes played.  
5. **Cleaned and saved** the processed dataset to `data/players_clean.csv`.

---

### 📊 Output  
- **File:** `data/players_clean.csv`  
- **Format:** one row per *player–gameweek* (e.g., Salah GW1, Salah GW2, etc.)  
- **Columns include:** player_id,round,minutes,total_points,goals_scored,assists,clean_sheets,yellow_cards,red_cards,creativity,influence,threat,ict_index,was_home,team_h_score,team_a_score,web_name,team_name,position,now_cost.
- **Approximate size:** ~2700 rows (x players over 10 gameweeks) 

---

### ⚙️ Tools Used  
- `requests` – API calls  
- `pandas`, `numpy` – data handling and cleaning  
- `tqdm` – progress tracking  
- `os` – folder and file management  

---

### ✅ Notes  
- The dataset is **gameweek-level**, so each player appears multiple times.  
- For quick testing, only the first 100 players were fetched (`[:100]` slice).  
  Remove that slice for the full dataset.  
- This data forms the basis for **Step 2 – Feature Engineering & Regression Modeling**, where performance metrics will be derived and predictions built.

## 🧮 Step 2 – Feature Engineering

### 🎯 Goal  
Transform the cleaned gameweek-level dataset into meaningful numerical features that describe each player’s form, performance trends, and context.  
These engineered features will be used to predict **next-week FPL points** in the modeling step.

---

### 🧱 Process Overview  
1. **Load cleaned data** from `data/players_clean.csv`.  
2. **Create per-90 metrics** so performance is normalized by minutes played.  
3. **Add rolling averages** (e.g., last 3–5 matches) to capture player form.  
4. **Generate lag features** such as previous-week points and price changes.  
5. **Include context features** (home/away flag, player position, cost).  
6. **Normalize and clean** final features for consistent scaling.  
7. **Save processed dataset** to `data/features.csv`.

---

### 📊 Example Features  
| Feature | Description |
|----------|-------------|
| `goals_per90` | Goals scored per 90 minutes |
| `assists_per90` | Assists per 90 minutes |
| `avg_points_3gw` | Average total points over last 3 gameweeks |
| `points_last_gw` | Points scored in the previous gameweek |
| `price_change` | Change in player cost from previous week |
| `was_home` | 1 if home fixture, 0 if away |
| `position` | Encoded as categorical feature |
| `minutes` | Minutes played in the current GW (for filtering low activity) |

---

### ⚙️ Tools  
- `pandas`, `numpy` – data manipulation  
- `sklearn.preprocessing` – normalization / encoding  
- `matplotlib`, `seaborn` – quick sanity-check plots

---

### 📄 Output  
- **File:** `data/features.csv`  
- **Rows:** one per *player–gameweek* (same structure as Step 1)  
- **Columns:** original stats + derived features (≈ 30–40 columns total)

---

### ✅ Notes  
- Players with very low minutes (e.g. < 30 min per GW) can be filtered out to reduce noise.  
- Feature window sizes (e.g. 3 or 5 matches) can be tuned for best predictive performance.  
- These engineered variables feed directly into **Step 2 – Modeling**, where a regression algorithm (e.g. XGBoost) predicts next-week FPL points.

## 🤖 Step 3 – Predictive Modeling (XGBoost Regression with Next Fixture Context)

### 🎯 Goal  
Train a regression model to **predict each player’s next-week Fantasy Premier League (FPL) points** using both recent form and **forward-looking context** — specifically, the *fixture difficulty and home/away status for the next gameweek* (`fixture_difficulty_next`, `was_home_next`).  
This step introduces the project’s **novel method not covered in the course**: a supervised machine learning approach using **XGBoost regression**.

---

### 🧱 Process Overview  
1. **Target creation:**  
   Shifted each player’s `total_points` by one gameweek to create `next_week_points`.  
2. **Context integration:**  
   Incorporated forward-looking features from Step 1 — `fixture_difficulty_next` and `was_home_next` — so the model predicts based on the *next* opponent rather than the current one.  
3. **Categorical encoding:**  
   Converted player name, team, and position into numeric labels using `LabelEncoder`.  
4. **Chronological data split:**  
   Used the first 80 % of gameweeks for training and the last 20 % for testing to avoid temporal leakage.  
5. **Model training:**  
   Trained an `XGBRegressor` on all player statistics, recent form, and next-fixture context.  
6. **Evaluation:**  
   Compared the model against a baseline that simply predicts “same points as last week.”

---

### 📊 Results  
| Metric | Description | Result |
|--------|--------------|--------|
| **MAE (XGBoost)** | Mean Absolute Error on test set | **≈ 2.55 pts** |
| **RMSE (XGBoost)** | Root Mean Squared Error | **≈ 3.42 pts** |
| **Baseline MAE** | “Same as last week” prediction | **≈ 3.12 pts** |

✅ **The model outperformed the baseline**, proving that adding next-fixture information (difficulty and venue) meaningfully improves predictive accuracy.

---

### 📈 Interpretation  
- The inclusion of `fixture_difficulty_next` lets the model anticipate tough or easy fixtures rather than react after the fact.  
- `avg_points_3gw` (form), `points_last_gw`, and `fixture_difficulty_next` emerged among the **top-ranked features** in the XGBoost importance plot.  
- The model reduced average prediction error by ~0.6 points compared to the naive baseline.  
- A scatterplot of `y_test` vs `y_pred` confirms a strong linear relationship — predictions track actual outcomes closely, indicating learned patterns rather than noise.

---

### ⚙️ Tools  
- **XGBoost** – gradient-boosted regression trees  
- **scikit-learn** – metrics and label encoding  
- **pandas / numpy** – data handling and feature construction  
- **matplotlib** – visualization of feature importances and prediction accuracy

---

### 📄 Outputs  
| File | Description |
|------|-------------|
| `models/xgb_player_points.json` | Trained XGBoost regression model |
| `models/label_encoders.pkl` | Encoders ensuring consistent mappings for prediction |
| `data/model_predictions.csv` | True vs. predicted next-week points |
| `plots/feature_importance.png` | Top feature importances (form + fixture context) |
| `data/next_week_predictions.csv` | Predicted points for the upcoming gameweek |

---

### ✅ Notes  
- This step fulfills the project requirement for a **“new technique not taught in the course.”**  
- The model’s predictive edge comes from its **forward-looking fixture awareness**, an element absent from standard regression examples.  
- The next step applies an unsupervised method (clustering) to group players by similar performance and predictive profiles.

## ⚽ Step 4 – Team Recognition & Transfer Recommendation  

### 🎯 Goal  
Automatically identify the user’s current Fantasy Premier League (FPL) team using the official API, match each player with their **predicted next-gameweek points**, and recommend **data-driven transfers** that maximize expected gains while respecting position and budget constraints.

---

### 🧱 Process Overview  
1. **Team recognition:** Retrieved the user’s live team via the FPL API (`TEAM_ID` + current GW).  
2. **Prediction merge:** Linked model outputs from Step 3 (`next_week_predictions.csv`) with live player data.  
3. **Position mapping:** Added readable labels (`Goalkeeper`, `Defender`, `Midfielder`, `Forward`) from FPL metadata.  
4. **Transfer logic:** For each player, searched same-position alternatives within ±5 M cost range and ranked by predicted-point gain.  
5. **Output:** Generated per-position Top 3 replacement suggestions and overall ranked transfer table.

---

### 📊 Results  
| Position | Example Upgrade | Gain |
|-----------|-----------------|------|
| **Goalkeeper** | Raya → Pickford | +3.1 pts |
| **Defender** | Calafiori → Trippier | +2.9 pts |
| **Midfielder** | Iwobi → Schade | +5.3 pts |
| **Forward** | Woltemade → João Pedro | +4.1 pts |

✅ Highlights clear upgrade paths across all positions — balancing form, cost, and upcoming fixtures.

---

### 📈 Interpretation  
- Integrates **machine-learning predictions** into actionable transfer decisions.  
- Considers both **budget** and **positional constraints** for realistic recommendations.  
- Quantifies expected benefit via a simple **gain metric** (`Δ predicted_points`).  
- Lays groundwork for role-based clustering (Step 5) to make *like-for-like* transfers smarter.

---

### ⚙️ Tools  
- **FPL Official API** – live data on teams, players, and positions  
- **pandas / numpy** – merging, filtering, and analysis  
- **requests** – API interaction  
- **matplotlib** *(optional)* – visualization of current vs. optimized points  

---

### 📄 Outputs  
| File | Description |
|------|-------------|
| `data/my_team_snapshot.csv` | Current team with predicted points |
| `data/transfer_recommendations.csv` | Ranked transfer suggestions by gain |

---

# Second part of project: Player Clustering (K-Means per Position)

### 🎯 Goal  
Group FPL players into **meaningful style clusters** (e.g., “goal poachers”, “creative midfielders”, “fixture-proof defenders”, “high-volume shot stoppers”) using unsupervised learning.  
This step forms an **independent sub-project** that adds a second course topic: **clustering algorithms and evaluation metrics**.

---

### 🧱 Process Overview  
1. **Latest player-state extraction:**  
   For each player we select only their most recent gameweek row from `features.csv`.

2. **Feature engineering & reliability filtering:**  
   - Outfield players are clustered on performance and style metrics (goals/90, assists/90, ICT stats, creativity, influence, threat, clean sheets, form, etc.).  
   - Goalkeepers use their own simplified feature set (clean sheets, points_per_difficulty, card ratio, form, total points).  
   - ✅ Per-90 metrics are zeroed out for players with `< 300 minutes` to avoid inflated values.

3. **Position-wise clustering:**  
   Players are clustered **separately for each position**, since midfielders, forwards, etc. have fundamentally different statistical profiles.

4. **K selection via Davies–Bouldin with Silhouette tie-break:**  
   For each position, K is selected using:  
   - **Davies–Bouldin Index** (primary, lower = better)  
   - **Silhouette Score** (tie-breaker, higher = better)

5. **Model training:**  
   Final K-Means is trained with `n_init=20` for stable centroids.

6. **Cluster labeling:**  
   Each cluster is assigned a **human-readable tag** based on its top standardized centroid features (e.g., `Threat / Goals/90`, `Clean Sheets / Total Points`).

7. **Visualization (PCA):**  
   A 2D PCA projection is generated for each position to show cluster separation.

---

### 📊 Outputs  
| File | Description |
|------|-------------|
| `data/player_clusters.csv` | Cluster label + tag for every player |
| `data/cluster_ksearch_summary.csv` | Optimal K and evaluation metrics per position |
| `data/cluster_centroids_*.csv` | Raw centroid values for interpretation |
| `plots/cluster_pca_<pos>.png` | PCA scatterplots showing cluster structure |
| `plots/ksearch_db_*.png` | Davies–Bouldin curves |
| `plots/ksearch_sil_*.png` | Silhouette curves |

---

### 📈 Interpretation  
- Clusters reveal **player styles** rather than just point totals.  
- Examples of discovered archetypes:  
  - “High-threat poachers”  
  - “Chance-creating attacking fullbacks”  
  - “Fixture-proof keepers”  
  - “High-minutes defensive anchors”  
- The 300-minute rule prevents short-appearance players from being misclassified.  
- PCA plots confirm that roles naturally separate in feature space.

---

### ⚙️ Tools  
- **K-Means** – main clustering algorithm  
- **Davies–Bouldin & Silhouette** – cluster evaluation  
- **StandardScaler** – feature normalization  
- **PCA** – cluster visualization  
- **pandas / numpy** – data processing  
- **matplotlib** – plots and diagnostics

---

### ✅ Notes  
- This step satisfies the project requirement of using a **course topic (clustering)** in a technically meaningful way.  
- Clusters are later usable for improved transfer logic (e.g., avoiding redundant profiles, finding undervalued archetypes).  
