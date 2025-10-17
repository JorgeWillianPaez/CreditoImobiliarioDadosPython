import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class ExploratoryAnalyzer:
    
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
        
        plt.style.use('default')
        sns.set_palette("husl")
        
    def correlation_analysis(self, target_col: str = 'SalePrice', top_n: int = 15) -> pd.DataFrame:
        
        if target_col not in self.data.columns:
            print(f"Coluna {target_col} não encontrada nos dados.")
            return pd.DataFrame()
        
        numeric_data = self.data[self.numeric_cols]
        correlations = numeric_data.corr()[target_col].abs().sort_values(ascending=False)
        
        correlations = correlations.drop(target_col)
        
        print(f"Top {top_n} variáveis mais correlacionadas com {target_col}:")
        print(correlations.head(top_n))
        
        return correlations.head(top_n)
    
    def plot_correlation_heatmap(self, figsize: Tuple[int, int] = (12, 10), top_n: int = 20):
        if 'SalePrice' in self.numeric_cols:
            correlations = self.data[self.numeric_cols].corr()['SalePrice'].abs().sort_values(ascending=False)
            top_vars = correlations.head(top_n).index.tolist()
        else:
            top_vars = self.numeric_cols[:top_n]
        
        corr_matrix = self.data[top_vars].corr()
        
        plt.figure(figsize=figsize)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   annot=True, 
                   cmap='coolwarm', 
                   center=0,
                   square=True,
                   fmt='.2f',
                   cbar_kws={"shrink": .8})
        
        plt.title('Matriz de Correlação - Principais Variáveis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def plot_price_distribution(self, target_col: str = 'SalePrice'):
        
        if target_col not in self.data.columns:
            print(f"Coluna {target_col} não encontrada.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        axes[0, 0].hist(self.data[target_col], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Distribuição dos Preços de Venda', fontweight='bold')
        axes[0, 0].set_xlabel('Preço ($)')
        axes[0, 0].set_ylabel('Frequência')
        
        axes[0, 1].boxplot(self.data[target_col])
        axes[0, 1].set_title('Box Plot dos Preços', fontweight='bold')
        axes[0, 1].set_ylabel('Preço ($)')
        
        from scipy import stats
        stats.probplot(self.data[target_col], dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot (Normalidade)', fontweight='bold')
        
        log_prices = np.log(self.data[target_col])
        axes[1, 1].hist(log_prices, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[1, 1].set_title('Distribuição Log dos Preços', fontweight='bold')
        axes[1, 1].set_xlabel('Log(Preço)')
        axes[1, 1].set_ylabel('Frequência')
        
        plt.tight_layout()
        plt.show()
        
        print("Estatísticas dos Preços:")
        print(self.data[target_col].describe())
    
    def plot_numeric_relationships(self, target_col: str = 'SalePrice', top_n: int = 6):
        correlations = self.correlation_analysis(target_col, top_n)
        top_vars = correlations.index.tolist()
        
        n_cols = 3
        n_rows = (len(top_vars) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, var in enumerate(top_vars):
            if i < len(axes):
                axes[i].scatter(self.data[var], self.data[target_col], alpha=0.6)
                axes[i].set_xlabel(var)
                axes[i].set_ylabel(target_col)
                axes[i].set_title(f'{var} vs {target_col}\nCorr: {correlations[var]:.3f}', 
                                fontweight='bold')
                
                z = np.polyfit(self.data[var], self.data[target_col], 1)
                p = np.poly1d(z)
                axes[i].plot(self.data[var], p(self.data[var]), "r--", alpha=0.8)
        
        for j in range(len(top_vars), len(axes)):
            fig.delaxes(axes[j])
        
        plt.tight_layout()
        plt.show()
    
    def plot_categorical_analysis(self, target_col: str = 'SalePrice', top_categories: int = 5):
        important_cats = []
        for col in self.categorical_cols:
            if col in ['Neighborhood', 'BldgType', 'HouseStyle', 'OverallQual', 
                      'OverallCond', 'ExterQual', 'Foundation', 'HeatingQC', 'CentralAir']:
                important_cats.append(col)
        
        important_cats = important_cats[:top_categories]
        
        if not important_cats:
            print("Nenhuma variável categórica importante encontrada.")
            return
        
        n_cols = 2
        n_rows = (len(important_cats) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 6 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, cat in enumerate(important_cats):
            if i < len(axes):
                cat_means = self.data.groupby(cat)[target_col].mean().sort_values(ascending=False)
                
                if len(cat_means) > 10:
                    cat_means = cat_means.head(10)
                
                cat_means.plot(kind='bar', ax=axes[i], color='steelblue')
                axes[i].set_title(f'Preço Médio por {cat}', fontweight='bold')
                axes[i].set_ylabel('Preço Médio ($)')
                axes[i].tick_params(axis='x', rotation=45)
        
        for j in range(len(important_cats), len(axes)):
            fig.delaxes(axes[j])
        
        plt.tight_layout()
        plt.show()
    
    def neighborhood_analysis(self, target_col: str = 'SalePrice'):
        
        if 'Neighborhood' not in self.data.columns:
            print("Coluna 'Neighborhood' não encontrada.")
            return
        
        neighborhood_stats = self.data.groupby('Neighborhood')[target_col].agg([
            'count', 'mean', 'median', 'std'
        ]).sort_values('mean', ascending=False)
        
        print("Estatísticas por Bairro:")
        print(neighborhood_stats.head(10))
        
        top_neighborhoods = neighborhood_stats.head(15).index
        
        plt.figure(figsize=(16, 8))
        data_subset = self.data[self.data['Neighborhood'].isin(top_neighborhoods)]
        
        sns.boxplot(data=data_subset, x='Neighborhood', y=target_col)
        plt.title('Distribuição de Preços por Bairro (Top 15)', fontweight='bold', fontsize=16)
        plt.xticks(rotation=45)
        plt.ylabel('Preço ($)')
        plt.tight_layout()
        plt.show()
    
    def house_characteristics_analysis(self, target_col: str = 'SalePrice'):
        
        characteristics = ['BedroomAbvGr', 'TotRmsAbvGrd', 'FullBath', 'HalfBath', 'GarageCars']
        available_chars = [col for col in characteristics if col in self.data.columns]
        
        if not available_chars:
            print("Características da casa não encontradas nos dados.")
            return
        
        n_cols = 2
        n_rows = (len(available_chars) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 6 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, char in enumerate(available_chars):
            if i < len(axes):
                char_means = self.data.groupby(char)[target_col].mean()
                
                char_means.plot(kind='bar', ax=axes[i], color='darkorange')
                axes[i].set_title(f'Preço Médio por {char}', fontweight='bold')
                axes[i].set_ylabel('Preço Médio ($)')
                axes[i].tick_params(axis='x', rotation=0)
        
        for j in range(len(available_chars), len(axes)):
            fig.delaxes(axes[j])
        
        plt.tight_layout()
        plt.show()
    
    def generate_insights(self, target_col: str = 'SalePrice') -> dict:
        
        insights = {}
        
        correlations = self.correlation_analysis(target_col, 10)
        insights['top_correlations'] = correlations.head(5).to_dict()
        
        if target_col in self.data.columns:
            insights['price_stats'] = {
                'mean': self.data[target_col].mean(),
                'median': self.data[target_col].median(),
                'std': self.data[target_col].std(),
                'min': self.data[target_col].min(),
                'max': self.data[target_col].max()
            }
        
        if 'Neighborhood' in self.data.columns:
            neighborhood_means = self.data.groupby('Neighborhood')[target_col].mean().sort_values(ascending=False)
            insights['top_neighborhoods'] = neighborhood_means.head(5).to_dict()
        
        important_features = []
        for col in ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath']:
            if col in self.data.columns:
                important_features.append(col)
        insights['important_features'] = important_features
        
        return insights
    
    def create_summary_report(self, target_col: str = 'SalePrice'):
        
        print("="*60)
        print("RELATÓRIO DE ANÁLISE EXPLORATÓRIA - MERCADO IMOBILIÁRIO AMES")
        print("="*60)
        
        print(f"\n📊 INFORMAÇÕES GERAIS:")
        print(f"• Total de imóveis: {len(self.data):,}")
        print(f"• Variáveis numéricas: {len(self.numeric_cols)}")
        print(f"• Variáveis categóricas: {len(self.categorical_cols)}")
        
        if target_col in self.data.columns:
            print(f"\n💰 ESTATÍSTICAS DE PREÇO:")
            print(f"• Preço médio: ${self.data[target_col].mean():,.2f}")
            print(f"• Preço mediano: ${self.data[target_col].median():,.2f}")
            print(f"• Preço mínimo: ${self.data[target_col].min():,.2f}")
            print(f"• Preço máximo: ${self.data[target_col].max():,.2f}")
            print(f"• Desvio padrão: ${self.data[target_col].std():,.2f}")
        
        print(f"\n🔗 VARIÁVEIS MAIS CORRELACIONADAS COM PREÇO:")
        correlations = self.correlation_analysis(target_col, 5)
        for var, corr in correlations.items():
            print(f"• {var}: {corr:.3f}")
        
        if 'Neighborhood' in self.data.columns:
            print(f"\n🏘️ BAIRROS MAIS VALORIZADOS:")
            neighborhood_means = self.data.groupby('Neighborhood')[target_col].mean().sort_values(ascending=False)
            for neighborhood, price in neighborhood_means.head(5).items():
                print(f"• {neighborhood}: ${price:,.2f}")
        
        print("\n" + "="*60)

def main():
    
    print("Módulo de análise exploratória criado com sucesso!")
    print("Para usar: analyzer = ExploratoryAnalyzer(data)")

if __name__ == "__main__":
    main()