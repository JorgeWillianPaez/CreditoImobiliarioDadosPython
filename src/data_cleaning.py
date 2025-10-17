import pandas as pd
import numpy as np
from typing import Tuple

class DataCleaner:
    
    def __init__(self):
        self.data = None
        self.cleaned_data = None
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        try:
            self.data = pd.read_csv(file_path)
            print(f"Dados carregados com sucesso! Shape: {self.data.shape}")
            return self.data
        except FileNotFoundError:
            print(f"Arquivo não encontrado: {file_path}")
            return None
        except Exception as e:
            print(f"Erro ao carregar dados: {e}")
            return None
    
    def analyze_missing_values(self) -> pd.DataFrame:
        if self.data is None:
            print("Dados não carregados. Execute load_data() primeiro.")
            return None
        
        missing_data = pd.DataFrame({
            'Coluna': self.data.columns,
            'Valores_Ausentes': self.data.isnull().sum(),
            'Percentual': (self.data.isnull().sum() / len(self.data)) * 100
        })
        
        missing_data = missing_data[missing_data['Valores_Ausentes'] > 0]
        missing_data = missing_data.sort_values('Percentual', ascending=False)
        
        print(f"Total de colunas com valores ausentes: {len(missing_data)}")
        return missing_data
    
    def clean_data(self) -> pd.DataFrame:
        if self.data is None:
            print("Dados não carregados. Execute load_data() primeiro.")
            return None
        
        print("Iniciando limpeza dos dados...")
        self.cleaned_data = self.data.copy()
        
        self._handle_missing_values()
        
        self._convert_data_types()
        
        self._create_derived_variables()
        
        self._remove_outliers()
        
        print(f"Limpeza concluída! Shape final: {self.cleaned_data.shape}")
        return self.cleaned_data
    
    def _handle_missing_values(self):
        categorical_cols = self.cleaned_data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if self.cleaned_data[col].isnull().sum() > 0:
                if col in ['Alley', 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 
                          'BsmtFinType2', 'FireplaceQu', 'GarageType', 'GarageFinish', 
                          'GarageQual', 'GarageCond', 'PoolQC', 'Fence', 'MiscFeature']:
                    self.cleaned_data[col].fillna('None', inplace=True)
                else:
                    mode_value = self.cleaned_data[col].mode()
                    if len(mode_value) > 0:
                        self.cleaned_data[col].fillna(mode_value[0], inplace=True)
        
        numeric_cols = self.cleaned_data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if self.cleaned_data[col].isnull().sum() > 0:
                if col in ['LotFrontage']:
                    self.cleaned_data[col] = self.cleaned_data.groupby('Neighborhood')[col].transform(
                        lambda x: x.fillna(x.median())
                    )
                elif col in ['GarageYrBlt', 'MasVnrArea']:
                    self.cleaned_data[col].fillna(0, inplace=True)
                else:
                    self.cleaned_data[col].fillna(self.cleaned_data[col].median(), inplace=True)
    
    def _convert_data_types(self):
        categorical_numeric = ['MSSubClass', 'YrSold', 'MoSold']
        for col in categorical_numeric:
            if col in self.cleaned_data.columns:
                self.cleaned_data[col] = self.cleaned_data[col].astype(str)
    
    def _create_derived_variables(self):
        if 'YearBuilt' in self.cleaned_data.columns:
            current_year = 2024
            self.cleaned_data['HouseAge'] = current_year - self.cleaned_data['YearBuilt']
        
        if all(col in self.cleaned_data.columns for col in ['BsmtFullBath', 'BsmtHalfBath', 'FullBath', 'HalfBath']):
            self.cleaned_data['TotalBath'] = (self.cleaned_data['BsmtFullBath'] + 
                                            self.cleaned_data['BsmtHalfBath'] * 0.5 + 
                                            self.cleaned_data['FullBath'] + 
                                            self.cleaned_data['HalfBath'] * 0.5)
        
        if all(col in self.cleaned_data.columns for col in ['1stFlrSF', '2ndFlrSF']):
            self.cleaned_data['TotalSF'] = self.cleaned_data['1stFlrSF'] + self.cleaned_data['2ndFlrSF']
        
        if all(col in self.cleaned_data.columns for col in ['BedroomAbvGr', 'TotRmsAbvGrd']):
            self.cleaned_data['TotalRooms'] = self.cleaned_data['TotRmsAbvGrd']
    
    def _remove_outliers(self):
        if 'SalePrice' in self.cleaned_data.columns:
            Q1 = self.cleaned_data['SalePrice'].quantile(0.25)
            Q3 = self.cleaned_data['SalePrice'].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            extreme_lower = Q1 - 3 * IQR
            extreme_upper = Q3 + 3 * IQR
            
            before_count = len(self.cleaned_data)
            self.cleaned_data = self.cleaned_data[
                (self.cleaned_data['SalePrice'] >= extreme_lower) & 
                (self.cleaned_data['SalePrice'] <= extreme_upper)
            ]
            after_count = len(self.cleaned_data)
            
            print(f"Removidos {before_count - after_count} outliers extremos")
    
    def get_data_summary(self) -> dict:
        if self.cleaned_data is None:
            return {}
        
        summary = {
            'shape': self.cleaned_data.shape,
            'missing_values': self.cleaned_data.isnull().sum().sum(),
            'numeric_columns': len(self.cleaned_data.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(self.cleaned_data.select_dtypes(include=['object']).columns),
            'price_stats': {
                'mean': self.cleaned_data['SalePrice'].mean() if 'SalePrice' in self.cleaned_data.columns else None,
                'median': self.cleaned_data['SalePrice'].median() if 'SalePrice' in self.cleaned_data.columns else None,
                'std': self.cleaned_data['SalePrice'].std() if 'SalePrice' in self.cleaned_data.columns else None,
                'min': self.cleaned_data['SalePrice'].min() if 'SalePrice' in self.cleaned_data.columns else None,
                'max': self.cleaned_data['SalePrice'].max() if 'SalePrice' in self.cleaned_data.columns else None
            }
        }
        
        return summary

def main():
    cleaner = DataCleaner()
    
    data_path = "../data/train.csv"
    
    data = cleaner.load_data(data_path)
    if data is not None:
        missing_analysis = cleaner.analyze_missing_values()
        print("\nAnálise de valores ausentes:")
        print(missing_analysis.head(10))
        
        cleaned_data = cleaner.clean_data()
        
        summary = cleaner.get_data_summary()
        print(f"\nResumo dos dados limpos:")
        print(f"Shape: {summary['shape']}")
        print(f"Valores ausentes: {summary['missing_values']}")
        print(f"Colunas numéricas: {summary['numeric_columns']}")
        print(f"Colunas categóricas: {summary['categorical_columns']}")
        
        if summary['price_stats']['mean']:
            print(f"\nEstatísticas do preço:")
            print(f"Média: ${summary['price_stats']['mean']:,.2f}")
            print(f"Mediana: ${summary['price_stats']['median']:,.2f}")
            print(f"Desvio padrão: ${summary['price_stats']['std']:,.2f}")

if __name__ == "__main__":
    main()