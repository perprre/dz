import warnings
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
warnings.filterwarnings("ignore")
plt.style.use('ggplot')
sns.set_palette("viridis")

def load_and_preprocess_data(filepath: str) -> pd.DataFrame:
    
    df = pd.read_csv(filepath)
    
    none_cols = ['Alley', 'Pool QC', 'Fence', 'Fireplace Qu', 
                 'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond']
    df[none_cols] = df[none_cols].fillna("None")
    
    zero_cols = ['Bsmt Full Bath', 'Garage Area', 'Garage Cars', 
                 'Total Bsmt SF', 'BsmtFin SF 1', 'Bsmt Unf SF']
    df[zero_cols] = df[zero_cols].fillna(0)
    
    df['Lot Frontage'] = df.groupby('Neighborhood')['Lot Frontage'].transform(
        lambda x: x.fillna(x.median())
    )
    
    df['House Age'] = (df['Yr Sold'] - df['Year Built']).clip(lower=0)
    df['Years Since Remod'] = (df['Yr Sold'] - df['Year Remod/Add']).clip(lower=0)
    
    return df

def detect_outliers(df: pd.DataFrame, area_col: str, target_col: str) -> tuple:
    iso = IsolationForest(contamination=0.01, random_state=42)
    mask = iso.fit_predict(df[[area_col, target_col]])
    
    df_clean = df[mask == 1].copy()
    df_outliers = df[mask == -1].copy()
    return df_clean, df_outliers

def quick_ridge_eval(data: pd.DataFrame, target_col: str, drop_cols: list) -> float:
    X = pd.get_dummies(data.drop(columns=drop_cols), drop_first=True)
    X = X.fillna(X.median())
    y = data[target_col]
    reg = Ridge().fit(X, y)
    return r2_score(y, reg.predict(X))

def build_ridge_pipeline(data: pd.DataFrame, target_col: str, 
                         numeric_feats: list, cat_feats: list):
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_feats),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
                ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), cat_feats)
        ]
    )
    
    pipe = Pipeline([
        ('prep', preprocessor),
        ('model', Ridge(alpha=10.0))
    ])
    
    pipe.fit(data.drop(columns=['SalePrice', 'Order', 'PID']), data[target_col])
    
    ohe_names = pipe.named_steps['prep'].transformers_[1][1].named_steps['ohe'] \
                    .get_feature_names_out(cat_feats)
    all_names = numeric_feats + list(ohe_names)
    return pipe, all_names

def get_top_features(pipe, all_names: list, top_n: int = 10) -> pd.Series:
    coefs = np.abs(pipe.named_steps['model'].coef_)
    importance = pd.Series(coefs, index=all_names).sort_values(ascending=False)
    return importance.head(top_n)

def add_clusters(data: pd.DataFrame, numeric_feats: list, n_clusters: int = 5) -> pd.DataFrame:
    X = data[numeric_feats].fillna(0)
    X_scaled = StandardScaler().fit_transform(X)
    data['Segment'] = KMeans(n_clusters=n_clusters, random_state=42).fit_predict(X_scaled)
    return data

def evaluate_pca_ridge(data: pd.DataFrame, numeric_feats: list, target_col: str, n_components: int = 10) -> float:
    
    pca_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=n_components)),
        ('model', Ridge())
    ])
    pca_pipe.fit(data[numeric_feats], data[target_col])
    return r2_score(data[target_col], pca_pipe.predict(data[numeric_feats]))

def plot_dashboard(df_clean: pd.DataFrame, df_outliers: pd.DataFrame, importance: pd.Series, r2_before: float, r2_after: float):
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    sns.scatterplot(data=df_clean, x='Gr Liv Area', y='SalePrice', 
                    ax=axes[0, 0], alpha=0.5, label='Нормальные')
    sns.scatterplot(data=df_outliers, x='Gr Liv Area', y='SalePrice', 
                    ax=axes[0, 0], color='red', label='Аномалии')
    axes[0, 0].set_title(f'Удаление аномалий (R2: {r2_before:.3f} → {r2_after:.3f})')
    
    importance.plot(kind='barh', ax=axes[0, 1], color='skyblue')
    axes[0, 1].set_title('Топ-10 самых важных признаков (Ridge)')
   
    sns.lineplot(data=df_clean, x='Mo Sold', y='SalePrice', 
                 ax=axes[1, 0], estimator='median', marker='o', color='green')
    axes[1, 0].set_title('Сезонность: Медианная цена по месяцам')
    axes[1, 0].set_xticks(range(1, 13))
    
    sns.barplot(data=df_clean, x='Yr Sold', y='SalePrice', 
                ax=axes[1, 1], estimator='mean', palette='OrRd')
    axes[1, 1].set_title('Динамика цен по годам (Кризис 2008)')
    
    plt.tight_layout()
    plt.show()

def print_insights(df_clean: pd.DataFrame, pca_r2: float, target_col: str):

    print(f"Качество регрессии на 10 компонентах PCA: {pca_r2:.4f}")
    print(f"Средняя цена в 2007: ${df_clean[df_clean['Yr Sold'] == 2007][target_col].mean():,.0f}")
    print(f"Средняя цена в 2009: ${df_clean[df_clean['Yr Sold'] == 2009][target_col].mean():,.0f}")
    
    spring = df_clean[df_clean['Mo Sold'].isin([3, 4, 5])][target_col].median()
    winter = df_clean[df_clean['Mo Sold'].isin([12, 1, 2])][target_col].median()
    print(f" Медиана Весна: ${spring:,.0f} vs  Зима: ${winter:,.0f}")


def main():
    FILEPATH = "AmesHousing.csv"
    TARGET = 'SalePrice'
    DROP_COLS = ['Order', 'PID', 'SalePrice']
    
    df = load_and_preprocess_data(FILEPATH)
    
    numeric_feats = df.drop(columns=DROP_COLS).select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_feats = df.drop(columns=DROP_COLS).select_dtypes(include=['object']).columns.tolist()
    
    df_clean, df_outliers = detect_outliers(df, 'Gr Liv Area', TARGET)
    
    r2_before = quick_ridge_eval(df, TARGET, DROP_COLS)
    r2_after = quick_ridge_eval(df_clean, TARGET, DROP_COLS)
    
    pipe, all_names = build_ridge_pipeline(df_clean, TARGET, numeric_feats, cat_feats)
    importance = get_top_features(pipe, all_names, top_n=10)
    
    df_clean = add_clusters(df_clean, numeric_feats, n_clusters=5)
    
    pca_r2 = evaluate_pca_ridge(df_clean, numeric_feats, TARGET, n_components=10)
    
    plot_dashboard(df_clean, df_outliers, importance, r2_before, r2_after)
    
    print_insights(df_clean, pca_r2, TARGET)

if __name__ == "__main__":
    main()