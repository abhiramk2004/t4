# 📊 Task 4: Feature Encoding & Scaling (Adult Income Dataset)

## 📌 Project Overview
This project focuses on **Feature Engineering**, specifically transforming raw census data into a format suitable for Machine Learning models. The goal is to predict whether an individual's income exceeds $50K/year.

This analysis is part of **Task 4** of the AI & ML Internship, demonstrating proficiency in handling categorical variables, managing high cardinality, and standardizing numerical distributions.

## 🛠️ Tools & Technologies
* **Language:** Python 3.x
* **Libraries:** Pandas, Scikit-Learn
* **Dataset:** Adult Income Dataset (Census Data)

---

## ⚙️ Preprocessing Workflow

### 1. Feature Selection & Redundancy
* **Dropped Feature:** Removed the `education` column.
* **Reasoning:** The dataset contained both `education` (categorical text) and `educational-num` (numerical rank). Since they represent the exact same information, keeping both would introduce multicollinearity. I retained the numerical version for efficiency.

### 2. Handling High Cardinality (The "Other" Bucket)
* **Challenge:** The `native-country` column had over 40 unique values, which would create too many columns if One-Hot Encoded immediately.
* **Strategy:** Implemented a **Frequency Grouping** technique.
    * Kept the **Top 10** most frequent countries.
    * Grouped all remaining countries into a single category labeled **'other'**.
    * **Result:** Reduced dimensionality significantly while preserving the majority of variance.

### 3. Feature Encoding
Different encoding strategies were applied based on the nature of the data:
* **Label Encoding (Binary):**
    * `gender`: Mapped to `1` (Male) and `0` (Female).
    * `income` (Target): Mapped to `1` (>50K) and `0` (<=50K).
* **One-Hot Encoding (Nominal):**
    * Applied to `workclass`, `marital-status`, `occupation`, `relationship`, `race`, and the processed `native-country`.
    * Used `drop_first=True` to prevent dummy variable redundancy (multicollinearity).

### 4. Feature Scaling (Standardization)
* **Method:** Applied **StandardScaler** (Z-score normalization) to all numerical features.
* **Features Scaled:** `age`, `fnlwgt`, `educational-num`, `capital-gain`, `capital-loss`, `hours-per-week`.
* **Why:** Algorithms like Support Vector Machines (SVM) and K-Nearest Neighbors (KNN) are sensitive to the scale of data. Scaling ensures that features with large ranges (like `capital-gain`) do not dominate the model over features with smaller ranges (like `age`).

---

## 📂 Files Included
* `task4.ipynb`: The Jupyter Notebook containing the full data processing pipeline.
* `finished_dataset_t4.csv`: The final processed dataset, ready for model training.

## 🚀 How to Run
1.  Clone this repository.
2.  Install dependencies: `pip install pandas scikit-learn`
3.  Open `task4.ipynb` in Jupyter Notebook.
4.  Run all cells to process the raw `adult.csv` and generate the clean output file.
