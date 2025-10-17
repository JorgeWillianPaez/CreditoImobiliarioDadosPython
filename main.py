import os
import sys
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

sys.path.append('src')

from data_cleaning import DataCleaner
from exploratory_analysis import ExploratoryAnalyzer
from visualization import InteractiveVisualizer
from modeling import HousePriceModeler
from dashboard import HousingDashboard

def download_data():
    print("="*60)
    print("📥 DOWNLOAD DOS DADOS")
    print("="*60)
    print("Para executar esta análise, você precisa baixar o dataset:")
    print("1. Acesse: https://www.kaggle.com/datasets/prevek18/ames-housing-dataset")
    print("2. Baixe o arquivo 'train.csv'")
    print("3. Coloque o arquivo na pasta 'data/' do projeto")
    print("4. Execute este script novamente")
    print()
    
    data_path = "data/train.csv"
    if os.path.exists(data_path):
        print("✅ Arquivo encontrado!")
        return data_path
    else:
        print("❌ Arquivo não encontrado em 'data/train.csv'")
        print("\n🔄 Criando dados de exemplo para demonstração...")
        create_sample_data()
        return "data/sample_data.csv"

def create_sample_data():
    np.random.seed(42)
    
    neighborhoods = ['CollgCr', 'OldTown', 'Edwards', 'Somerst', 'Gilbert', 'NridgHt', 'Sawyer', 'NWAmes']
    house_styles = ['1Story', '2Story', '1.5Fin', 'SLvl', 'SFoyer']
    overall_qualities = range(1, 11)
    
    n_samples = 1460
    
    data = {
        'Id': range(1, n_samples + 1),
        'MSSubClass': np.random.choice([20, 30, 40, 45, 50, 60, 70, 75, 80, 85, 90, 120, 160, 180, 190], n_samples),
        'Neighborhood': np.random.choice(neighborhoods, n_samples),
        'BldgType': np.random.choice(['1Fam', 'TwnhsE', 'Duplex', 'Twnhs', '2fmCon'], n_samples),
        'HouseStyle': np.random.choice(house_styles, n_samples),
        'OverallQual': np.random.choice(overall_qualities, n_samples),
        'OverallCond': np.random.choice(range(1, 11), n_samples),
        'YearBuilt': np.random.choice(range(1872, 2011), n_samples),
        'YearRemodAdd': np.random.choice(range(1950, 2011), n_samples),
        'ExterQual': np.random.choice(['Ex', 'Gd', 'TA', 'Fa'], n_samples),
        'Foundation': np.random.choice(['PConc', 'CBlock', 'BrkTil', 'Wood', 'Slab', 'Stone'], n_samples),
        'BsmtFinSF1': np.random.normal(400, 200, n_samples),
        'BsmtUnfSF': np.random.normal(600, 300, n_samples),
        'TotalBsmtSF': np.random.normal(1000, 400, n_samples),
        'HeatingQC': np.random.choice(['Ex', 'Gd', 'TA', 'Fa'], n_samples),
        'CentralAir': np.random.choice(['Y', 'N'], n_samples, p=[0.9, 0.1]),
        '1stFlrSF': np.random.normal(1000, 300, n_samples),
        '2ndFlrSF': np.random.normal(300, 400, n_samples),
        'GrLivArea': np.random.normal(1500, 500, n_samples),
        'BsmtFullBath': np.random.choice(range(0, 4), n_samples),
        'BsmtHalfBath': np.random.choice(range(0, 3), n_samples),
        'FullBath': np.random.choice(range(1, 4), n_samples),
        'HalfBath': np.random.choice(range(0, 3), n_samples),
        'BedroomAbvGr': np.random.choice(range(1, 9), n_samples),
        'KitchenAbvGr': np.random.choice(range(1, 4), n_samples),
        'KitchenQual': np.random.choice(['Ex', 'Gd', 'TA', 'Fa'], n_samples),
        'TotRmsAbvGrd': np.random.choice(range(3, 15), n_samples),
        'FireplaceQu': np.random.choice(['Ex', 'Gd', 'TA', 'Fa', 'Po', 'None'], n_samples),
        'GarageType': np.random.choice(['Attchd', 'Detchd', 'BuiltIn', 'CarPort', 'None'], n_samples),
        'GarageFinish': np.random.choice(['Fin', 'RFn', 'Unf', 'None'], n_samples),
        'GarageCars': np.random.choice(range(0, 5), n_samples),
        'GarageArea': np.random.normal(500, 200, n_samples),
        'PavedDrive': np.random.choice(['Y', 'P', 'N'], n_samples),
        'WoodDeckSF': np.random.normal(100, 150, n_samples),
        'OpenPorchSF': np.random.normal(50, 100, n_samples),
        'EnclosedPorch': np.random.normal(30, 80, n_samples),
        'PoolArea': np.random.choice([0] * 950 + list(range(100, 800)), n_samples),
        'Fence': np.random.choice(['None', 'GdPrv', 'MnPrv', 'GdWo', 'MnWw'], n_samples),
        'MoSold': np.random.choice(range(1, 13), n_samples),
        'YrSold': np.random.choice(range(2006, 2011), n_samples),
        'SaleType': np.random.choice(['WD', 'New', 'COD', 'ConLD'], n_samples),
        'LotArea': np.random.normal(10000, 3000, n_samples)
    }
    
    positive_vars = ['BsmtFinSF1', 'BsmtUnfSF', 'TotalBsmtSF', '1stFlrSF', '2ndFlrSF', 
                    'GrLivArea', 'GarageArea', 'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', 'LotArea']
    
    for var in positive_vars:
        data[var] = np.abs(data[var])
    
    base_price = 100000
    
    price_factors = (
        data['OverallQual'] * 15000 +
        data['GrLivArea'] * 50 +
        data['GarageCars'] * 8000 +
        data['TotalBsmtSF'] * 30 +
        data['FullBath'] * 5000 +
        (data['YearBuilt'] - 1900) * 100
    )
    
    noise = np.random.normal(0, 15000, n_samples)
    
    data['SalePrice'] = base_price + price_factors + noise
    data['SalePrice'] = np.abs(data['SalePrice'])
    
    df = pd.DataFrame(data)
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/sample_data.csv', index=False)
    
    print(f"✅ Dados de exemplo criados com {n_samples} registros")
    print("📁 Arquivo salvo em: data/sample_data.csv")

def main():
    print("🏠 ANÁLISE DO MERCADO IMOBILIÁRIO - AMES, IOWA")
    print("="*60)
    
    data_path = download_data()
    
    print("\n" + "="*60)
    print("🧹 LIMPEZA DOS DADOS")
    print("="*60)
    
    cleaner = DataCleaner()
    data = cleaner.load_data(data_path)
    
    if data is None:
        print("❌ Erro ao carregar dados. Encerrando análise.")
        return
    
    missing_analysis = cleaner.analyze_missing_values()
    
    cleaned_data = cleaner.clean_data()
    
    summary = cleaner.get_data_summary()
    print(f"\n📊 Resumo dos dados limpos:")
    print(f"• Shape: {summary['shape']}")
    print(f"• Valores ausentes restantes: {summary['missing_values']}")
    print(f"• Colunas numéricas: {summary['numeric_columns']}")
    print(f"• Colunas categóricas: {summary['categorical_columns']}")
    
    print("\n" + "="*60)
    print("🔍 ANÁLISE EXPLORATÓRIA")
    print("="*60)
    
    analyzer = ExploratoryAnalyzer(cleaned_data)
    
    analyzer.create_summary_report()
    
    print("\n📈 Gerando visualizações exploratórias...")
    
    print("\n" + "="*60)
    print("📊 VISUALIZAÇÕES INTERATIVAS")
    print("="*60)
    
    visualizer = InteractiveVisualizer(cleaned_data)
    
    print("💾 Salvando visualizações interativas...")
    try:
        visualizer.save_all_plots("plots")
        print("✅ Visualizações salvas na pasta 'plots/'")
    except Exception as e:
        print(f"⚠️ Erro ao salvar visualizações: {e}")
    
    print("\n" + "="*60)
    print("🤖 MODELAGEM PREDITIVA")
    print("="*60)
    
    modeler = HousePriceModeler(cleaned_data)
    
    print("🔨 Treinando modelos...")
    
    linear_metrics = modeler.train_linear_regression()
    
    rf_metrics = modeler.train_random_forest()
    
    ridge_metrics = modeler.train_ridge_regression()
    
    print("\n📈 Comparação de modelos:")
    comparison = modeler.compare_models()
    
    print("\n" + "="*60)
    print("🌐 DASHBOARD INTERATIVO")
    print("="*60)
    
    try:
        dashboard = HousingDashboard(cleaned_data)
        print("✅ Dashboard criado com sucesso!")
        print("💡 Para executar o dashboard, execute: python src/dashboard.py")
        print("🌐 O dashboard será executado em: http://localhost:8050")
    except Exception as e:
        print(f"⚠️ Erro ao criar dashboard: {e}")
    
    print("\n" + "="*60)
    print("📋 RESULTADOS FINAIS")
    print("="*60)
    
    insights = analyzer.generate_insights()
    
    print("🎯 PRINCIPAIS INSIGHTS:")
    print(f"• Preço médio dos imóveis: ${insights['price_stats']['mean']:,.2f}")
    print(f"• Preço mediano: ${insights['price_stats']['median']:,.2f}")
    print(f"• Variação de preços: ${insights['price_stats']['min']:,.2f} - ${insights['price_stats']['max']:,.2f}")
    
    print("\n🔗 VARIÁVEIS MAIS IMPORTANTES:")
    for var, corr in list(insights['top_correlations'].items())[:5]:
        print(f"• {var}: {corr:.3f}")
    
    print("\n🏘️ BAIRROS MAIS VALORIZADOS:")
    for neighborhood, price in list(insights['top_neighborhoods'].items())[:5]:
        print(f"• {neighborhood}: ${price:,.2f}")
    
    print("\n📈 PERFORMANCE DOS MODELOS:")
    if not comparison.empty:
        best_model = comparison.iloc[0]
        print(f"• Melhor modelo: {best_model['Modelo']}")
        print(f"• R² (coeficiente de determinação): {best_model['R²']:.4f}")
        print(f"• RMSE (erro quadrático médio): ${best_model['RMSE']:,.2f}")
        print(f"• MAE (erro absoluto médio): ${best_model['MAE']:,.2f}")
    
    print("\n" + "="*60)
    print("📁 ARQUIVOS GERADOS")
    print("="*60)
    
    print("✅ Estrutura do projeto:")
    print("data/")
    print("├── train.csv (ou sample_data.csv)")
    print("plots/")
    print("├── price_distribution.html")
    print("├── correlation_heatmap.html")
    print("├── neighborhood_analysis.html")
    print("└── house_characteristics.html")
    print("src/")
    print("├── data_cleaning.py")
    print("├── exploratory_analysis.py")
    print("├── visualization.py")
    print("├── modeling.py")
    print("└── dashboard.py")
    
    print("\n🎉 ANÁLISE CONCLUÍDA COM SUCESSO!")
    print("💡 Próximos passos:")
    print("1. Visualize os gráficos interativos na pasta 'plots/'")
    print("2. Execute 'python src/dashboard.py' para o dashboard interativo")
    print("3. Explore os códigos nos módulos da pasta 'src/'")
    print("4. Use os modelos treinados para fazer predições")

if __name__ == "__main__":
    main()