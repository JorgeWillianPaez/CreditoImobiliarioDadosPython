import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

class HousePriceModeler:
    
    def __init__(self, data: pd.DataFrame, target_col: str = 'SalePrice'):
        self.data = data
        self.target_col = target_col
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_importance = {}
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.predictions = {}
        
    def prepare_features(self, selected_features: Optional[List[str]] = None) -> pd.DataFrame:
        
        print("Preparando features para modelagem...")
        
        if selected_features is None:
            selected_features = self._auto_select_features()
        
        df = self.data.copy()
        
        available_features = [col for col in selected_features if col in df.columns]
        missing_features = [col for col in selected_features if col not in df.columns]
        
        if missing_features:
            print(f"Features não encontradas: {missing_features}")
        
        print(f"Features selecionadas: {len(available_features)}")
        
        feature_data = df[available_features]
        numeric_features = feature_data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = feature_data.select_dtypes(include=['object']).columns.tolist()
        
        print(f"Features numéricas: {len(numeric_features)}")
        print(f"Features categóricas: {len(categorical_features)}")
        
        for col in categorical_features:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                feature_data[col] = self.label_encoders[col].fit_transform(feature_data[col].astype(str))
            else:
                feature_data[col] = self.label_encoders[col].transform(feature_data[col].astype(str))
        
        return feature_data
    
    def _auto_select_features(self) -> List[str]:
        
        numeric_features = [
            'OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 
            'FullBath', '1stFlrSF', 'YearBuilt', 'YearRemodAdd',
            'TotRmsAbvGrd', 'BedroomAbvGr', 'LotArea', 'WoodDeckSF',
            'OpenPorchSF', 'EnclosedPorch', 'MasVnrArea'
        ]
        
        categorical_features = [
            'Neighborhood', 'BldgType', 'HouseStyle', 'ExterQual',
            'Foundation', 'HeatingQC', 'CentralAir', 'KitchenQual',
            'FireplaceQu', 'GarageType', 'GarageFinish'
        ]
        
        available_numeric = [col for col in numeric_features if col in self.data.columns]
        available_categorical = [col for col in categorical_features if col in self.data.columns]
        
        all_features = available_numeric + available_categorical
        
        if len(all_features) < 10:
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            if self.target_col in numeric_cols:
                correlations = self.data[numeric_cols].corr()[self.target_col].abs().sort_values(ascending=False)
                top_corr_features = correlations.head(15).index.tolist()
                top_corr_features = [col for col in top_corr_features if col != self.target_col]
                all_features.extend(top_corr_features)
        
        all_features = list(set(all_features))
        if self.target_col in all_features:
            all_features.remove(self.target_col)
        
        return all_features[:20]
    
    def split_data(self, test_size: float = 0.2, random_state: int = 42) -> None:
        
        X = self.prepare_features()
        X = self.prepare_features()
        y = self.data[self.target_col]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"Dados divididos - Treino: {self.X_train.shape}, Teste: {self.X_test.shape}")
    
    def train_linear_regression(self) -> Dict[str, float]:
        
        if self.X_train is None:
            self.split_data()
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(self.X_train)
        X_test_scaled = scaler.transform(self.X_test)
        
        model = LinearRegression()
        model.fit(X_train_scaled, self.y_train)
        
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        self.models['linear_regression'] = model
        self.scalers['linear_regression'] = scaler
        self.predictions['linear_regression'] = y_pred_test
        
        metrics = {
            'train_r2': r2_score(self.y_train, y_pred_train),
            'test_r2': r2_score(self.y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, y_pred_test)),
            'train_mae': mean_absolute_error(self.y_train, y_pred_train),
            'test_mae': mean_absolute_error(self.y_test, y_pred_test)
        }
        
        print("Regressão Linear - Métricas:")
        print(f"R² Treino: {metrics['train_r2']:.4f}")
        print(f"R² Teste: {metrics['test_r2']:.4f}")
        print(f"RMSE Teste: ${metrics['test_rmse']:,.2f}")
        print(f"MAE Teste: ${metrics['test_mae']:,.2f}")
        
        return metrics
    
    def train_ridge_regression(self, alpha: float = 1.0) -> Dict[str, float]:
        
        if self.X_train is None:
            self.split_data()
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(self.X_train)
        X_test_scaled = scaler.transform(self.X_test)
        
        model = Ridge(alpha=alpha)
        model.fit(X_train_scaled, self.y_train)
        
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        self.models['ridge'] = model
        self.scalers['ridge'] = scaler
        self.predictions['ridge'] = y_pred_test
        
        metrics = {
            'train_r2': r2_score(self.y_train, y_pred_train),
            'test_r2': r2_score(self.y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, y_pred_test)),
            'train_mae': mean_absolute_error(self.y_train, y_pred_train),
            'test_mae': mean_absolute_error(self.y_test, y_pred_test)
        }
        
        print("Ridge Regression - Métricas:")
        print(f"R² Treino: {metrics['train_r2']:.4f}")
        print(f"R² Teste: {metrics['test_r2']:.4f}")
        print(f"RMSE Teste: ${metrics['test_rmse']:,.2f}")
        print(f"MAE Teste: ${metrics['test_mae']:,.2f}")
        
        return metrics
    
    def train_random_forest(self, n_estimators: int = 100, max_depth: Optional[int] = None) -> Dict[str, float]:
        
        if self.X_train is None:
            self.split_data()
        
        model = RandomForestRegressor(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            random_state=42,
            n_jobs=-1
        )
        model.fit(self.X_train, self.y_train)
        
        y_pred_train = model.predict(self.X_train)
        y_pred_test = model.predict(self.X_test)
        
        self.models['random_forest'] = model
        self.predictions['random_forest'] = y_pred_test
        
        feature_names = self.X_train.columns
        importance = dict(zip(feature_names, model.feature_importances_))
        self.feature_importance['random_forest'] = importance
        
        metrics = {
            'train_r2': r2_score(self.y_train, y_pred_train),
            'test_r2': r2_score(self.y_test, y_pred_test),
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, y_pred_train)),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, y_pred_test)),
            'train_mae': mean_absolute_error(self.y_train, y_pred_train),
            'test_mae': mean_absolute_error(self.y_test, y_pred_test)
        }
        
        print("Random Forest - Métricas:")
        print(f"R² Treino: {metrics['train_r2']:.4f}")
        print(f"R² Teste: {metrics['test_r2']:.4f}")
        print(f"RMSE Teste: ${metrics['test_rmse']:,.2f}")
        print(f"MAE Teste: ${metrics['test_mae']:,.2f}")
        
        print("\nTop 10 Features Mais Importantes:")
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        for feature, imp in sorted_importance[:10]:
            print(f"{feature}: {imp:.4f}")
        
        return metrics
    
    def optimize_models(self) -> Dict[str, Dict]:
        
        if self.X_train is None:
            self.split_data()
        
        print("Otimizando hiperparâmetros...")
        
        results = {}
        
        ridge_params = {'alpha': [0.1, 1.0, 10.0, 100.0]}
        ridge_grid = GridSearchCV(Ridge(), ridge_params, cv=5, scoring='r2', n_jobs=-1)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(self.X_train)
        ridge_grid.fit(X_train_scaled, self.y_train)
        
        results['ridge'] = {
            'best_params': ridge_grid.best_params_,
            'best_score': ridge_grid.best_score_,
            'model': ridge_grid.best_estimator_
        }
        
        rf_params = {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5, 10]
        }
        rf_grid = GridSearchCV(RandomForestRegressor(random_state=42), rf_params, 
                              cv=3, scoring='r2', n_jobs=-1)
        rf_grid.fit(self.X_train, self.y_train)
        
        results['random_forest'] = {
            'best_params': rf_grid.best_params_,
            'best_score': rf_grid.best_score_,
            'model': rf_grid.best_estimator_
        }
        
        print("Otimização concluída!")
        for model_name, result in results.items():
            print(f"{model_name.upper()}:")
            print(f"  Melhores parâmetros: {result['best_params']}")
            print(f"  Melhor score CV: {result['best_score']:.4f}")
        
        return results
    
    def compare_models(self) -> pd.DataFrame:
        
        if not self.models:
            print("Nenhum modelo treinado. Execute os métodos de treino primeiro.")
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, model in self.models.items():
            if model_name in self.predictions:
                y_pred = self.predictions[model_name]
                
                metrics = {
                    'Modelo': model_name.replace('_', ' ').title(),
                    'R²': r2_score(self.y_test, y_pred),
                    'RMSE': np.sqrt(mean_squared_error(self.y_test, y_pred)),
                    'MAE': mean_absolute_error(self.y_test, y_pred),
                    'MAPE': np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100
                }
                comparison_data.append(metrics)
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('R²', ascending=False)
        
        print("Comparação de Modelos:")
        print(comparison_df.round(4))
        
        return comparison_df
    
    def predict_price(self, house_features: Dict, model_name: str = 'random_forest') -> float:
        
        if model_name not in self.models:
            print(f"Modelo {model_name} não encontrado.")
            return None
        
        feature_df = pd.DataFrame([house_features])
        
        for col in feature_df.columns:
            if col in self.label_encoders:
                feature_df[col] = self.label_encoders[col].transform(feature_df[col].astype(str))
        
        model = self.models[model_name]
        
        if model_name in self.scalers:
            scaler = self.scalers[model_name]
            feature_scaled = scaler.transform(feature_df)
            prediction = model.predict(feature_scaled)[0]
        else:
            prediction = model.predict(feature_df)[0]
        
        return prediction
    
    def create_prediction_dataframe(self) -> pd.DataFrame:
        
        pred_df = pd.DataFrame({
            'Real': self.y_test
        })
        
        for model_name, predictions in self.predictions.items():
            pred_df[f'Pred_{model_name}'] = predictions
        
        return pred_df

def main():
    print("Módulo de modelagem criado com sucesso!")
    print("Para usar: modeler = HousePriceModeler(data)")
    print("Exemplo de uso:")
    print("modeler.train_linear_regression()")
    print("modeler.train_random_forest()")
    print("modeler.compare_models()")

if __name__ == "__main__":
    main()