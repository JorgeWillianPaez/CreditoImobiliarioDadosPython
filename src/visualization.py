import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from typing import List, Dict, Optional

class InteractiveVisualizer:
    
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
    
    def create_price_distribution_plot(self, target_col: str = 'SalePrice') -> go.Figure:
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Histograma de Preços', 'Box Plot', 
                          'Distribuição por Bairro', 'Preços ao Longo do Tempo'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        fig.add_trace(
            go.Histogram(x=self.data[target_col], nbinsx=50, name='Preços',
                        marker_color='skyblue', opacity=0.7),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Box(y=self.data[target_col], name='Distribuição',
                  marker_color='lightcoral'),
            row=1, col=2
        )
        
        if 'Neighborhood' in self.data.columns:
            neighborhood_means = self.data.groupby('Neighborhood')[target_col].mean().sort_values(ascending=False).head(10)
            fig.add_trace(
                go.Bar(x=neighborhood_means.index, y=neighborhood_means.values,
                      name='Preço Médio por Bairro', marker_color='gold'),
                row=2, col=1
            )
        
        if 'YrSold' in self.data.columns:
            yearly_prices = self.data.groupby('YrSold')[target_col].mean()
            fig.add_trace(
                go.Scatter(x=yearly_prices.index, y=yearly_prices.values,
                          mode='lines+markers', name='Preço Médio Anual',
                          line=dict(color='green', width=3)),
                row=2, col=2
            )
        
        fig.update_layout(
            title_text="Análise de Distribuição de Preços - Mercado Imobiliário Ames",
            title_x=0.5,
            showlegend=False,
            height=800,
            template='plotly_white'
        )
        
        return fig
    
    def create_correlation_heatmap(self, target_col: str = 'SalePrice', top_n: int = 15) -> go.Figure:
        
        if target_col in self.numeric_cols:
            correlations = self.data[self.numeric_cols].corr()[target_col].abs().sort_values(ascending=False)
            top_vars = correlations.head(top_n).index.tolist()
        else:
            top_vars = self.numeric_cols[:top_n]
        
        corr_matrix = self.data[top_vars].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=np.round(corr_matrix.values, 2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title='Matriz de Correlação - Principais Variáveis',
            title_x=0.5,
            xaxis_title='Variáveis',
            yaxis_title='Variáveis',
            width=800,
            height=800,
            template='plotly_white'
        )
        
        return fig
    
    def create_scatter_matrix(self, variables: List[str], target_col: str = 'SalePrice') -> go.Figure:
        
        if target_col not in variables:
            variables = variables + [target_col]
        
        data_subset = self.data[variables]
        
        fig = ff.create_scatterplotmatrix(
            data_subset, 
            diag='histogram',
            height=800, 
            width=800,
            title='Matriz de Correlações - Variáveis Principais'
        )
        
        fig.update_layout(template='plotly_white')
        
        return fig
    
    def create_neighborhood_analysis(self, target_col: str = 'SalePrice') -> go.Figure:
        
        if 'Neighborhood' not in self.data.columns:
            return go.Figure()
        
        neighborhood_stats = self.data.groupby('Neighborhood').agg({
            target_col: ['count', 'mean', 'median', 'std']
        }).round(2)
        
        neighborhood_stats.columns = ['Count', 'Mean', 'Median', 'Std']
        neighborhood_stats = neighborhood_stats.sort_values('Mean', ascending=False)
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Preço Médio por Bairro', 'Número de Vendas por Bairro',
                          'Distribuição de Preços por Bairro', 'Variabilidade por Bairro'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        top_15 = neighborhood_stats.head(15)
        
        fig.add_trace(
            go.Bar(x=top_15.index, y=top_15['Mean'],
                  name='Preço Médio', marker_color='steelblue',
                  text=top_15['Mean'], textposition='outside'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(x=top_15.index, y=top_15['Count'],
                  name='Número de Vendas', marker_color='orange',
                  text=top_15['Count'], textposition='outside'),
            row=1, col=2
        )
        
        top_10_neighborhoods = top_15.head(10).index
        for i, neighborhood in enumerate(top_10_neighborhoods):
            neighborhood_data = self.data[self.data['Neighborhood'] == neighborhood][target_col]
            fig.add_trace(
                go.Box(y=neighborhood_data, name=neighborhood, showlegend=False),
                row=2, col=1
            )
        
        fig.add_trace(
            go.Scatter(x=top_15.index, y=top_15['Std'],
                      mode='markers+lines', name='Desvio Padrão',
                      marker=dict(size=8, color='red')),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="Análise Detalhada por Bairro",
            title_x=0.5,
            height=800,
            showlegend=False,
            template='plotly_white'
        )
        
        fig.update_xaxes(tickangle=45)
        
        return fig
    
    def create_price_prediction_scatter(self, predicted_col: str, target_col: str = 'SalePrice') -> go.Figure:
        
        if predicted_col not in self.data.columns:
            return go.Figure()
        
        min_val = min(self.data[target_col].min(), self.data[predicted_col].min())
        max_val = max(self.data[target_col].max(), self.data[predicted_col].max())
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=self.data[target_col],
            y=self.data[predicted_col],
            mode='markers',
            name='Predições',
            marker=dict(
                size=6,
                color=self.data[target_col],
                colorscale='Viridis',
                opacity=0.6,
                showscale=True,
                colorbar=dict(title="Preço Real")
            ),
            text=[f'Real: ${real:,.0f}<br>Predito: ${pred:,.0f}' 
                  for real, pred in zip(self.data[target_col], self.data[predicted_col])],
            hovertemplate='%{text}<extra></extra>'
        ))
        
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Linha Perfeita',
            line=dict(color='red', dash='dash', width=2)
        ))
        
        fig.update_layout(
            title='Preços Reais vs Preditos',
            title_x=0.5,
            xaxis_title='Preço Real ($)',
            yaxis_title='Preço Predito ($)',
            template='plotly_white',
            width=700,
            height=600
        )
        
        return fig
    
    def create_feature_importance_plot(self, importance_dict: Dict[str, float]) -> go.Figure:
        
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        features, importance = zip(*sorted_features)
        
        fig = go.Figure(data=go.Bar(
            x=list(importance),
            y=list(features),
            orientation='h',
            marker_color='lightgreen',
            text=[f'{imp:.3f}' for imp in importance],
            textposition='outside'
        ))
        
        fig.update_layout(
            title='Importância das Características para Predição de Preço',
            title_x=0.5,
            xaxis_title='Importância',
            yaxis_title='Características',
            template='plotly_white',
            height=600
        )
        
        return fig
    
    def create_house_characteristics_analysis(self, target_col: str = 'SalePrice') -> go.Figure:
        
        characteristics = ['BedroomAbvGr', 'FullBath', 'HalfBath', 'GarageCars']
        available_chars = [col for col in characteristics if col in self.data.columns]
        
        if not available_chars:
            return go.Figure()
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f'Preço por {char}' for char in available_chars[:4]]
        )
        
        positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
        
        for i, char in enumerate(available_chars[:4]):
            char_means = self.data.groupby(char)[target_col].mean()
            
            fig.add_trace(
                go.Bar(x=char_means.index, y=char_means.values,
                      name=f'{char}', marker_color=px.colors.qualitative.Set1[i],
                      showlegend=False),
                row=positions[i][0], col=positions[i][1]
            )
        
        fig.update_layout(
            title_text="Análise das Características das Casas",
            title_x=0.5,
            height=700,
            template='plotly_white'
        )
        
        return fig
    
    def save_all_plots(self, output_dir: str = "plots"):
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        plots = {
            'price_distribution': self.create_price_distribution_plot(),
            'correlation_heatmap': self.create_correlation_heatmap(),
            'neighborhood_analysis': self.create_neighborhood_analysis(),
            'house_characteristics': self.create_house_characteristics_analysis()
        }
        
        for name, fig in plots.items():
            if fig.data:
                fig.write_html(f"{output_dir}/{name}.html")
                print(f"Plot salvo: {output_dir}/{name}.html")
    
    def show_all_plots(self):
        
        print("Gerando visualizações interativas...")
        
        fig1 = self.create_price_distribution_plot()
        fig1.show()
        
        fig2 = self.create_correlation_heatmap()
        fig2.show()
        
        fig3 = self.create_neighborhood_analysis()
        fig3.show()
        
        fig4 = self.create_house_characteristics_analysis()
        fig4.show()

def main():
    print("Módulo de visualizações interativas criado com sucesso!")
    print("Para usar: visualizer = InteractiveVisualizer(data)")

if __name__ == "__main__":
    main()