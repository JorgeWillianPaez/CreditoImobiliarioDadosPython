import dash
from dash import dcc, html, Input, Output, callback
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash_bootstrap_components as dbc
import numpy as np

app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

class HousingDashboard:
    
    def __init__(self, data: pd.DataFrame):
        self.data = data
        self.app = app
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        
        header = dbc.Container([
            dbc.Row([
                dbc.Col([
                    html.H1("📊 Análise do Mercado Imobiliário - Ames, Iowa", 
                           className="text-center mb-4",
                           style={'color': '#2c3e50', 'fontWeight': 'bold'}),
                    html.Hr(),
                    html.P("Dashboard interativo para explorar dados do mercado imobiliário",
                          className="text-center text-muted")
                ])
            ])
        ], fluid=True)
        
        metrics_cards = self.create_metrics_cards()
        
        filters = self.create_filters()
        
        main_charts = self.create_main_charts()
        
        self.app.layout = dbc.Container([
            header,
            metrics_cards,
            html.Br(),
            filters,
            html.Br(),
            main_charts
        ], fluid=True)
    
    def create_metrics_cards(self):
        
        if 'SalePrice' in self.data.columns:
            avg_price = self.data['SalePrice'].mean()
            median_price = self.data['SalePrice'].median()
            total_sales = len(self.data)
            max_price = self.data['SalePrice'].max()
        else:
            avg_price = median_price = total_sales = max_price = 0
        
        cards = dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("💰", className="card-title"),
                        html.H5(f"${avg_price:,.0f}", className="card-text"),
                        html.P("Preço Médio", className="card-text text-muted")
                    ])
                ], color="primary", outline=True)
            ], width=3),
            
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("📊", className="card-title"),
                        html.H5(f"${median_price:,.0f}", className="card-text"),
                        html.P("Preço Mediano", className="card-text text-muted")
                    ])
                ], color="success", outline=True)
            ], width=3),
            
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("🏠", className="card-title"),
                        html.H5(f"{total_sales:,}", className="card-text"),
                        html.P("Total de Vendas", className="card-text text-muted")
                    ])
                ], color="info", outline=True)
            ], width=3),
            
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("💎", className="card-title"),
                        html.H5(f"${max_price:,.0f}", className="card-text"),
                        html.P("Preço Máximo", className="card-text text-muted")
                    ])
                ], color="warning", outline=True)
            ], width=3)
        ])
        
        return cards
    
    def create_filters(self):
        
        neighborhoods = ['Todos'] + sorted(self.data['Neighborhood'].unique().tolist()) if 'Neighborhood' in self.data.columns else ['Todos']
        
        if 'YrSold' in self.data.columns:
            year_range = [self.data['YrSold'].min(), self.data['YrSold'].max()]
        else:
            year_range = [2006, 2010]
        
        if 'SalePrice' in self.data.columns:
            price_range = [self.data['SalePrice'].min(), self.data['SalePrice'].max()]
        else:
            price_range = [0, 1000000]
        
        filters = dbc.Card([
            dbc.CardHeader(html.H5("🔍 Filtros", className="mb-0")),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Label("Bairro:", className="fw-bold"),
                        dcc.Dropdown(
                            id='neighborhood-filter',
                            options=[{'label': n, 'value': n} for n in neighborhoods],
                            value='Todos'
                        )
                    ], width=4),
                    
                    dbc.Col([
                        html.Label("Ano de Venda:", className="fw-bold"),
                        dcc.RangeSlider(
                            id='year-filter',
                            min=year_range[0],
                            max=year_range[1],
                            value=year_range,
                            marks={year: str(year) for year in range(year_range[0], year_range[1]+1)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], width=4),
                    
                    dbc.Col([
                        html.Label("Faixa de Preço ($):", className="fw-bold"),
                        dcc.RangeSlider(
                            id='price-filter',
                            min=price_range[0],
                            max=price_range[1],
                            value=price_range,
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], width=4)
                ])
            ])
        ])
        
        return filters
    
    def create_main_charts(self):
        
        charts = html.Div([
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H5("📈 Distribuição de Preços")),
                        dbc.CardBody([
                            dcc.Graph(id='price-distribution')
                        ])
                    ])
                ], width=6),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H5("🏘️ Preços por Bairro")),
                        dbc.CardBody([
                            dcc.Graph(id='neighborhood-prices')
                        ])
                    ])
                ], width=6)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H5("🔗 Correlações")),
                        dbc.CardBody([
                            dcc.Graph(id='correlation-heatmap')
                        ])
                    ])
                ], width=6),
                
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H5("📊 Características vs Preço")),
                        dbc.CardBody([
                            html.Label("Selecione uma característica:", className="fw-bold"),
                            dcc.Dropdown(
                                id='feature-dropdown',
                                options=[
                                    {'label': 'Área de Habitação', 'value': 'GrLivArea'},
                                    {'label': 'Qualidade Geral', 'value': 'OverallQual'},
                                    {'label': 'Ano de Construção', 'value': 'YearBuilt'},
                                    {'label': 'Vagas na Garagem', 'value': 'GarageCars'},
                                    {'label': 'Número de Quartos', 'value': 'BedroomAbvGr'}
                                ],
                                value='GrLivArea'
                            ),
                            html.Br(),
                            dcc.Graph(id='feature-scatter')
                        ])
                    ])
                ], width=6)
            ], className="mb-4"),
            
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(html.H5("📅 Tendências Temporais")),
                        dbc.CardBody([
                            dcc.Graph(id='temporal-trends')
                        ])
                    ])
                ], width=12)
            ])
        ])
        
        return charts
    
    def setup_callbacks(self):
        
        @self.app.callback(
            [Output('price-distribution', 'figure'),
             Output('neighborhood-prices', 'figure'),
             Output('correlation-heatmap', 'figure'),
             Output('feature-scatter', 'figure'),
             Output('temporal-trends', 'figure')],
            [Input('neighborhood-filter', 'value'),
             Input('year-filter', 'value'),
             Input('price-filter', 'value'),
             Input('feature-dropdown', 'value')]
        )
        def update_charts(neighborhood, year_range, price_range, selected_feature):
            filtered_data = self.filter_data(neighborhood, year_range, price_range)
            
            fig1 = self.create_price_distribution_chart(filtered_data)
            
            fig2 = self.create_neighborhood_chart(filtered_data)
            
            fig3 = self.create_correlation_chart(filtered_data)
            
            fig4 = self.create_feature_scatter_chart(filtered_data, selected_feature)
            
            fig5 = self.create_temporal_trends_chart(filtered_data)
            
            return fig1, fig2, fig3, fig4, fig5
    
    def filter_data(self, neighborhood, year_range, price_range):
        
        filtered_data = self.data.copy()
        
        if neighborhood != 'Todos' and 'Neighborhood' in filtered_data.columns:
            filtered_data = filtered_data[filtered_data['Neighborhood'] == neighborhood]
        
        if 'YrSold' in filtered_data.columns:
            filtered_data = filtered_data[
                (filtered_data['YrSold'] >= year_range[0]) & 
                (filtered_data['YrSold'] <= year_range[1])
            ]
        
        if 'SalePrice' in filtered_data.columns:
            filtered_data = filtered_data[
                (filtered_data['SalePrice'] >= price_range[0]) & 
                (filtered_data['SalePrice'] <= price_range[1])
            ]
        
        return filtered_data
    
    def create_price_distribution_chart(self, data):
        
        if 'SalePrice' not in data.columns or len(data) == 0:
            return go.Figure()
        
        fig = px.histogram(data, x='SalePrice', nbins=30, 
                          title='Distribuição de Preços',
                          labels={'SalePrice': 'Preço de Venda ($)', 'count': 'Frequência'})
        fig.update_layout(template='plotly_white')
        return fig
    
    def create_neighborhood_chart(self, data):
        
        if 'Neighborhood' not in data.columns or 'SalePrice' not in data.columns or len(data) == 0:
            return go.Figure()
        
        neighborhood_avg = data.groupby('Neighborhood')['SalePrice'].mean().sort_values(ascending=False).head(15)
        
        fig = px.bar(x=neighborhood_avg.index, y=neighborhood_avg.values,
                    title='Preço Médio por Bairro (Top 15)',
                    labels={'x': 'Bairro', 'y': 'Preço Médio ($)'})
        fig.update_layout(template='plotly_white', xaxis_tickangle=-45)
        return fig
    
    def create_correlation_chart(self, data):
        
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return go.Figure()
        
        important_cols = []
        for col in ['SalePrice', 'OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 
                   'FullBath', 'YearBuilt', 'TotRmsAbvGrd']:
            if col in numeric_cols:
                important_cols.append(col)
        
        if len(important_cols) < 2:
            important_cols = numeric_cols[:8].tolist()
        
        corr_matrix = data[important_cols].corr()
        
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                       title='Matriz de Correlação')
        fig.update_layout(template='plotly_white')
        return fig
    
    def create_feature_scatter_chart(self, data, feature):
        
        if feature not in data.columns or 'SalePrice' not in data.columns or len(data) == 0:
            return go.Figure()
        
        fig = px.scatter(data, x=feature, y='SalePrice',
                        title=f'{feature} vs Preço de Venda',
                        labels={'SalePrice': 'Preço de Venda ($)'},
                        trendline="ols")
        fig.update_layout(template='plotly_white')
        return fig
    
    def create_temporal_trends_chart(self, data):
        
        if 'YrSold' not in data.columns or 'SalePrice' not in data.columns or len(data) == 0:
            return go.Figure()
        
        yearly_data = data.groupby('YrSold').agg({
            'SalePrice': ['mean', 'count']
        }).round(2)
        
        yearly_data.columns = ['Preço_Médio', 'Número_Vendas']
        yearly_data = yearly_data.reset_index()
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Scatter(x=yearly_data['YrSold'], y=yearly_data['Preço_Médio'],
                      mode='lines+markers', name='Preço Médio',
                      line=dict(color='blue', width=3)),
            secondary_y=False,
        )
        
        fig.add_trace(
            go.Bar(x=yearly_data['YrSold'], y=yearly_data['Número_Vendas'],
                  name='Número de Vendas', opacity=0.6),
            secondary_y=True,
        )
        
        fig.update_xaxes(title_text="Ano")
        fig.update_yaxes(title_text="Preço Médio ($)", secondary_y=False)
        fig.update_yaxes(title_text="Número de Vendas", secondary_y=True)
        fig.update_layout(title_text="Tendências de Preços e Vendas ao Longo do Tempo",
                         template='plotly_white')
        
        return fig
    
    def run(self, debug=True, port=8050):
        print(f"Dashboard executando em: http://localhost:{port}")
        self.app.run_server(debug=debug, port=port)

def create_sample_data():
    np.random.seed(42)
    
    neighborhoods = ['Downtown', 'Suburbs', 'North End', 'South Side', 'East Village']
    n_samples = 1000
    
    data = {
        'SalePrice': np.random.normal(180000, 50000, n_samples),
        'Neighborhood': np.random.choice(neighborhoods, n_samples),
        'YrSold': np.random.choice(range(2006, 2011), n_samples),
        'OverallQual': np.random.choice(range(1, 11), n_samples),
        'GrLivArea': np.random.normal(1500, 500, n_samples),
        'GarageCars': np.random.choice(range(0, 4), n_samples),
        'YearBuilt': np.random.choice(range(1950, 2010), n_samples),
        'BedroomAbvGr': np.random.choice(range(1, 6), n_samples),
        'FullBath': np.random.choice(range(1, 4), n_samples),
        'TotalBsmtSF': np.random.normal(1000, 300, n_samples),
        'TotRmsAbvGrd': np.random.choice(range(4, 12), n_samples)
    }
    
    data['SalePrice'] = np.abs(data['SalePrice'])
    data['GrLivArea'] = np.abs(data['GrLivArea'])
    data['TotalBsmtSF'] = np.abs(data['TotalBsmtSF'])
    
    return pd.DataFrame(data)

def main():
    
    sample_data = create_sample_data()
    dashboard = HousingDashboard(sample_data)
    
    print("Dashboard criado com dados de exemplo!")
    print("Para usar com dados reais:")
    print("dashboard = HousingDashboard(seus_dados)")
    print("dashboard.run()")

if __name__ == "__main__":
    main()