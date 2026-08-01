import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, SAGEConv, GraphConv, GATConv

__all__ = ['GraphSAGEBotnetDetector', 'GCNBotnetDetector', 'GATBotnetDetector', 'MLPBotnetDetector']


class GraphSAGEBotnetDetector(nn.Module):
    """
    Modelo GraphSAGE Heterogéneo explícito.
    Utiliza HeteroConv para controlar el paso de mensajes entre hosts y puertos
    evitando problemas de dimensiones y trazado de grafos de PyG.
    """
    def __init__(self, hidden_channels, out_channels, dropout=0.3):
        super(GraphSAGEBotnetDetector, self).__init__()
        
        # Primera capa HeteroConv con SAGEConv
        self.conv1 = HeteroConv({
            ('host', 'communicates_with', 'host'): SAGEConv(4, hidden_channels),
            ('host', 'uses_port', 'port'): SAGEConv((4, 1), hidden_channels),
            ('port', 'associated_with', 'host'): SAGEConv((1, 4), hidden_channels)
        }, aggr='sum')
        
        # Segunda capa HeteroConv con SAGEConv
        self.conv2 = HeteroConv({
            ('host', 'communicates_with', 'host'): SAGEConv(hidden_channels, hidden_channels),
            ('host', 'uses_port', 'port'): SAGEConv((hidden_channels, hidden_channels), hidden_channels),
            ('port', 'associated_with', 'host'): SAGEConv((hidden_channels, hidden_channels), hidden_channels)
        }, aggr='sum')
        
        # Clasificador MLP final para los nodos tipo 'host'
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, x_dict, edge_index_dict):
        # 1. Primera capa de convolución + activación + dropout
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        x_dict = {key: F.dropout(x, p=0.2, training=self.training) for key, x in x_dict.items()}
        
        # 2. Segunda capa de convolución + activación
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        
        # 3. Clasificación de nodos 'host'
        return self.classifier(x_dict['host'])


class GCNBotnetDetector(nn.Module):
    """
    Modelo GCN Heterogéneo explícito usando GraphConv.
    """
    def __init__(self, hidden_channels, out_channels, dropout=0.3):
        super(GCNBotnetDetector, self).__init__()
        
        self.conv1 = HeteroConv({
            ('host', 'communicates_with', 'host'): GraphConv(4, hidden_channels),
            ('host', 'uses_port', 'port'): GraphConv((4, 1), hidden_channels),
            ('port', 'associated_with', 'host'): GraphConv((1, 4), hidden_channels)
        }, aggr='sum')
        
        self.conv2 = HeteroConv({
            ('host', 'communicates_with', 'host'): GraphConv(hidden_channels, hidden_channels),
            ('host', 'uses_port', 'port'): GraphConv((hidden_channels, hidden_channels), hidden_channels),
            ('port', 'associated_with', 'host'): GraphConv((hidden_channels, hidden_channels), hidden_channels)
        }, aggr='sum')
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, x_dict, edge_index_dict):
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        x_dict = {key: F.dropout(x, p=0.2, training=self.training) for key, x in x_dict.items()}
        
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        return self.classifier(x_dict['host'])


class GATBotnetDetector(nn.Module):
    """
    Modelo GAT Heterogéneo explícito.
    """
    def __init__(self, hidden_channels, out_channels, num_heads=2, dropout=0.3):
        super(GATBotnetDetector, self).__init__()
        
        self.conv1 = HeteroConv({
            ('host', 'communicates_with', 'host'): GATConv(4, hidden_channels, heads=num_heads, concat=True, dropout=dropout, add_self_loops=False),
            ('host', 'uses_port', 'port'): GATConv((4, 1), hidden_channels, heads=num_heads, concat=True, dropout=dropout, add_self_loops=False),
            ('port', 'associated_with', 'host'): GATConv((1, 4), hidden_channels, heads=num_heads, concat=True, dropout=dropout, add_self_loops=False)
        }, aggr='sum')
        
        self.conv2 = HeteroConv({
            ('host', 'communicates_with', 'host'): GATConv(hidden_channels * num_heads, hidden_channels, heads=1, concat=False, dropout=dropout, add_self_loops=False),
            ('host', 'uses_port', 'port'): GATConv((hidden_channels * num_heads, hidden_channels * num_heads), hidden_channels, heads=1, concat=False, dropout=dropout, add_self_loops=False),
            ('port', 'associated_with', 'host'): GATConv((hidden_channels * num_heads, hidden_channels * num_heads), hidden_channels, heads=1, concat=False, dropout=dropout, add_self_loops=False)
        }, aggr='sum')
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, x_dict, edge_index_dict):
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.elu(x) for key, x in x_dict.items()}
        x_dict = {key: F.dropout(x, p=0.2, training=self.training) for key, x in x_dict.items()}
        
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {key: F.elu(x) for key, x in x_dict.items()}
        return self.classifier(x_dict['host'])


class MLPBotnetDetector(nn.Module):
    """
    Modelo MLP (No Grafo) - Baseline sin Grafos.
    Procesa únicamente las características del nodo host.
    """
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.3):
        super(MLPBotnetDetector, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, out_channels)
        )

    def forward(self, x):
        return self.classifier(x)
