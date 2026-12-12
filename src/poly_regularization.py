import pandas as pd
import numpy as np
import sqlite3
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso



# Cài đặt bằng tay Poly Regression
# Tạo chu kì sin cos do quan sát thấy nhiệt độ theo chu kì h của 0h và 23h gần như tương tự nhau
def add_cyclical_features(df: pd.DataFrame) ->pd.DataFrame :
    df = df.copy()
    df["hours_sin"] = np.sin(2 * np.pi * df["hour"]/24)
    df["hours_cos"] = np.cos(2 * np.pi * df["hour"]/24)
    return df 


# Tạo các bậc đa thức đặc trưng
def create_poly_features (X: np.ndarray, degree:int ) ->np.ndarray :
    poly_list = [X**p for p in range (1,degree + 1) ]
    return np.hstack(poly_list)




def standardize_train_test (X_train: np.ndarray,  X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] :
    mean = np.mean (X_train,axis = 0)
    std = np.std(X_train , axis = 0)

    eps = 1e-8
    X_train_scaled = (X_train - mean )/(std + eps)
    X_test_scaled = (X_test - mean) / (std + eps)
    return X_train_scaled, X_test_scaled, mean, std



def train_poly_ridge_gd (X_train: np.ndarray, y_train: np.ndarray, lr: float = 0.01, epochs: int = 1000, lam:float = 0.0, tol:float = 1e-6,decay:float = 0.0) -> tuple :
    m, n_features = X_train.shape
    w = np.zeros(n_features)
    b = 0.0
    loss_history =[]
    for epoch in range (epochs) : 
        #  Dự đoán và sai số
        y_pred = X_train @ w + b
        error = y_pred - y_train
        # Hàm mất mát và phạt Ridge
        mse = np.mean (error ** 2)
        loss = mse + lam * sum(w**2)
        # Kiểm tra tràn số 
        if np.isinf(loss) or np.isnan(loss):
            print(
                f"Cảnh báo đã bị tràn số NaN/Inf tại epoch {epoch} !! Loss không thể hội tụ"
            )
            break
        if len(loss_history) > 0 and abs(loss_history[-1]-loss) <tol:
            print(f"Hội tụ sớm tại epoch {epoch}")
            break
        loss_history.append(loss)

        # Đạo hàm trọng số w và b
        dw = (2/m) * (X_train.T @ error) + 2* lam * w
        db = (2/m) * np.sum(error)

        current_lr = lr/(1 + decay * epoch)

        w -= current_lr * dw
        b -= current_lr * db
    return w,b,loss_history


def predict_gd(X: np.ndarray,w: np.ndarray,b:float ) -> np.ndarray :
    return X @ w + b
# Cài đặt bằng thư viện Poly Regression
def build_and_evaluate_models (
    X_train,
    X_test,
    y_train,
    y_test,
    degree: int =3,
    alpha: float =1.0
) ->tuple [pd.DataFrame, dict] :
    models = {
        "Linear (Baseline)":  LinearRegression(),
        f"Polynomial (deg = {degree})": Pipeline([
            ("poly", PolynomialFeatures(degree = degree, include_bias=False)),
            ("scaler",StandardScaler()),
            ("reg", LinearRegression() )
        ]),
        f"Polynomial Ridge(deg={degree})": Pipeline([
            ("poly", PolynomialFeatures(degree = degree, include_bias=False)),
            ("scaler",StandardScaler()),
            ("reg", Ridge(alpha=alpha) )
        ]),
        f"Polynomial Lasso(deg={degree})": Pipeline([
            ("poly", PolynomialFeatures(degree = degree, include_bias=False)),
            ("scaler",StandardScaler()),
            ("reg", Lasso(alpha=alpha,max_iter=10000) )
        ])
    }

    results = []
    for name, model in models.items():
        model.fit (X_train,y_train)
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        train_rmse = np.sqrt(mean_squared_error(y_train,y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test,y_pred_test))
        test_r2 = r2_score(y_test,y_pred_test)

        results.append({
            "Model": name,
            "Train RMSE": round (train_rmse,4),
            "Test RMSE": round (test_rmse,4),
            "Test R2": round(test_r2,4)

        })
    return pd.DataFrame(results), models

def find_best_ridge_params(X_train, y_train) -> tuple [dict,float]:
    pipe = Pipeline([
        ("poly", PolynomialFeatures(include_bias = False)),
        ("scaler", StandardScaler()),
        ("reg", Ridge())
    ])
    param_grid ={
        "poly__degree": [1, 2, 3, 4, 5],
        "reg__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv = 5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )
    grid.fit(X_train,y_train)
    return grid.best_params_, -grid.best_score_


if __name__ == "__main__":
    with sqlite3.connect("data/weather_history.db") as conn:
        df = pd.read_sql("SELECT * FROM hourly_weather", conn)
    df = add_cyclical_features(df)
    features = [
        "hours_sin",
        "hours_cos",
        "relative_humidity_2m",
        "shortwave_radiation",
        "wind_speed_10m"
    ]
    X = df[features].to_numpy(dtype = float)
    y = df["temperature_2m"].to_numpy(dtype = float)
    X_train,X_test,y_train, y_test = train_test_split(X,y,test_size = 0.2, random_state = 42)
    degree = 3
    X_train_poly = create_poly_features(X_train,degree)
    X_test_poly = create_poly_features(X_test,degree)
# --- THÍ NGHIỆM 1: CHƯA CHUẨN HÓA (tận mắt thấy nổ NaN) ---
    print("=== THÍ NGHIỆM 1: Không chuẩn hóa (lam=0.0) ===")
    train_poly_ridge_gd(X_train_poly, y_train, lr=0.01, epochs=100, lam=0.0)

    # --- Chuẩn hóa Z-score (chỉ fit trên Train) ---
    X_train_s, X_test_s, mean, std = standardize_train_test(X_train_poly, X_test_poly)

    # --- THÍ NGHIỆM 2: ĐÃ CHUẨN HÓA, Polynomial thuần (lam=0.0) ---
    print("\n=== THÍ NGHIỆM 2: Có chuẩn hóa - Polynomial thuần (lam=0.0) ===")
    w_poly, b_poly, loss_poly = train_poly_ridge_gd(
        X_train_s, y_train, lr=0.05, epochs=3000, lam=0.0, decay= 0.0005
    )
    train_rmse = np.sqrt(mean_squared_error(y_train, predict_gd(X_train_s, w_poly, b_poly)))
    test_rmse = np.sqrt(mean_squared_error(y_test, predict_gd(X_test_s, w_poly, b_poly)))
    test_r2 = r2_score(y_test, predict_gd(X_test_s, w_poly, b_poly))
    print(
        f"Loss cuối: {loss_poly[-1]:.4f} | Train RMSE: {train_rmse:.4f} | "
        f"Test RMSE: {test_rmse:.4f} | Test R2: {test_r2:.4f} | Max |w|: {np.max(np.abs(w_poly)):.4f}"
    )

    # --- THÍ NGHIỆM 3: ĐÃ CHUẨN HÓA + Ridge L2 (thử lam = 0.01 và 0.1) ---
    for lam in [0.01, 0.1, 1.0]:
        print(f"\n=== THÍ NGHIỆM 3: Ridge L2 (lam={lam}) ===")
        w_r, b_r, loss_r = train_poly_ridge_gd(
            X_train_s, y_train, lr=0.05, epochs=3000, lam=lam, decay = 0.0005
        )
        tr_rmse = np.sqrt(mean_squared_error(y_train, predict_gd(X_train_s, w_r, b_r)))
        te_rmse = np.sqrt(mean_squared_error(y_test, predict_gd(X_test_s, w_r, b_r)))
        te_r2 = r2_score(y_test, predict_gd(X_test_s, w_r, b_r))
        print(
            f"Loss cuối: {loss_r[-1]:.4f} | Train RMSE: {tr_rmse:.4f} | "
            f"Test RMSE: {te_rmse:.4f} | Test R2: {te_r2:.4f} | Max |w|: {np.max(np.abs(w_r)):.4f}"
        )
    print ("Tìm các tham số tối ưu degree alpha tối ưu ")
    best_params, best_cv_rmse = find_best_ridge_params(X_train,y_train)
    print(f"Best params: {best_params}")
    print(f"Best CV RMSE: {best_cv_rmse}")


    # Quan sát Overfitting
    for deg in [1, 2, 3, 5]:
        print(f"\n--- BẢNG SO SÁNH 4 MÔ HÌNH (degree={deg}, alpha=0.1) ---")
        results_df, trained_models = build_and_evaluate_models(
            X_train, X_test, y_train, y_test, degree=deg, alpha=0.1
        )
        print(results_df.to_string(index=False))

        # Soi trọng số của Ridge và Lasso ở bậc 5 (hoặc bậc 3)
        if deg == 5:
            ridge_coef = trained_models[f"Polynomial Ridge(deg={deg})"].named_steps["reg"].coef_
            lasso_coef = trained_models[f"Polynomial Lasso(deg={deg})"].named_steps["reg"].coef_
            print(f"\n[Soi trọng số bậc {deg}] Tổng số đặc trưng đa thức: {len(ridge_coef)}")
            print(f"Số trọng số == 0 của Ridge: {np.sum(ridge_coef == 0)}")
            print(f"Số trọng số == 0 của Lasso: {np.sum(lasso_coef == 0)}")
    

