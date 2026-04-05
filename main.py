import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from imblearn.over_sampling import SMOTE


# =========================
# 1. CHARGEMENT DATA
# =========================
# dforigin = pd.read_csv("env/train.csv")  # change le nom si besoin

# df_100= dforigin.sample(n=900, random_state=42)  # pour test rapide, à supprimer pour le vrai travail
# df = df_100.copy()

df= pd.read_csv("train.csv")  # change le nom si besoin

# =========================
# 2. SUPPRESSION DOUBLONS
# =========================
df = df.drop_duplicates()


# =========================
# 3. GESTION DES VALEURS MANQUANTES
# =========================

# median pour variables numériques importantes
df['MonthlyIncome'] = df['MonthlyIncome'].fillna(df['MonthlyIncome'].median())
df['NumberOfDependents'] = df['NumberOfDependents'].fillna(0)


# =========================
# 4. CORRECTION OUTLIERS
# =========================

# DebtRatio trop grand = bruit
df = df[df['DebtRatio'] < 2]

# Age logique
df = df[df['age'] > 0]


# =========================
# 5. FEATURE ENGINEERING
# =========================

df['TotalLatePayments'] = (
    df['NumberOfTime30-59DaysPastDueNotWorse'] +
    df['NumberOfTime60-89DaysPastDueNotWorse'] +
    df['NumberOfTimes90DaysLate']
)

df['DebtIncomeRatio'] = df['DebtRatio'] / (df['MonthlyIncome'] + 1)

df['TotalLoans'] = (
    df['NumberOfOpenCreditLinesAndLoans'] +
    df['NumberRealEstateLoansOrLines']
)


# =========================
# 6. SUPPRESSION COLONNES INUTILES
# =========================

# si ID existe
if 'ID' in df.columns:
    df = df.drop(columns=['ID'])


# =========================
# 7. SEPARATION FEATURES / TARGET
# =========================

X = df.drop(columns=['SeriousDlqin2yrs'])
y = df['SeriousDlqin2yrs']


# =========================
# 8. NORMALISATION
# =========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# =========================
# 9. BALANCEMENT DES CLASSES (SMOTE)
# =========================

smote = SMOTE(k_neighbors=2, random_state=42)
X_res, y_res = smote.fit_resample(X_scaled, y)


# =========================
# 10. TRAIN / TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res,
    test_size=0.2, # separer data en 20% test, 80% train
    random_state=42
)


# =========================
# 11. RESULTAT FINAL
# =========================

print("Shape X_train:", X_train.shape)
print("Shape X_test :", X_test.shape)
print("Shape y_train:", y_train.shape)
print("Shape y_test :", y_test.shape)



model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
result = pd.DataFrame({
    "y_test": y_test,
    "y_pred": y_pred
})

print(result.head(20))