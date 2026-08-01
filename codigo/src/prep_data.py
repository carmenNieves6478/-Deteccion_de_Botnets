import os
import random
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from torch_geometric.data import HeteroData
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


def set_seed(seed=42):
    """Establece semillas globales para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(42)

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    RAW_DIR = PROJECT_ROOT / "datos" / "raw"
    PROCESSED_DIR = PROJECT_ROOT / "datos" / "processed"
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    ctu13_file = RAW_DIR / "capture20110810.binetflow"
    print(f"Cargando dataset original desde: {ctu13_file} ...")
    df = pd.read_csv(ctu13_file)
    print(f"Dataset cargado con éxito. Dimensiones: {df.shape}")

    df['is_botnet'] = df['Label'].astype(str).str.contains('Botnet', case=False).astype(int)
    print(f"Flujos: Benignos: {sum(df['is_botnet'] == 0)}, Botnets: {sum(df['is_botnet'] == 1)}")

    df['Sport'] = df['Sport'].fillna('0').astype(str)
    df['Dport'] = df['Dport'].fillna('0').astype(str)

    proto_encoder = LabelEncoder()
    df['Proto_encoded'] = proto_encoder.fit_transform(df['Proto'].astype(str))

    # Construir inventario de hosts y puertos
    hosts = pd.concat([df['SrcAddr'], df['DstAddr']]).unique()
    host_to_idx = {ip: idx for idx, ip in enumerate(hosts)}
    num_hosts = len(hosts)
    print(f"Total Nodos Host (IPs): {num_hosts}")

    ports = pd.concat([df['Sport'], df['Dport']]).unique()
    port_to_idx = {port: idx for idx, port in enumerate(ports)}
    num_ports = len(ports)
    print(f"Total Nodos Puerto: {num_ports}")

    # Generar etiquetas por host
    host_labels = np.zeros(num_hosts)
    botnet_srcs = df[df['is_botnet'] == 1]['SrcAddr'].unique()
    botnet_dsts = df[df['is_botnet'] == 1]['DstAddr'].unique()
    botnet_ips = set(botnet_srcs).union(set(botnet_dsts))

    for ip in botnet_ips:
        host_labels[host_to_idx[ip]] = 1

    y_host = torch.tensor(host_labels, dtype=torch.long)
    print(f"Hosts benignos: {int(sum(host_labels == 0))}, Hosts Botnets: {int(sum(host_labels == 1))}")

    # ============================================================
    # SPLIT ESTRATIFICADO 70/15/15 **ANTES** de calcular features
    # ============================================================
    indices = np.arange(num_hosts)
    train_idx, temp_idx = train_test_split(
        indices, test_size=0.3, stratify=host_labels, random_state=42
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=host_labels[temp_idx], random_state=42
    )

    train_mask = torch.zeros(num_hosts, dtype=torch.bool)
    val_mask = torch.zeros(num_hosts, dtype=torch.bool)
    test_mask = torch.zeros(num_hosts, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    print(f"Split: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

    # ============================================================
    # FEATURES DE HOST: calculadas SOLO con flujos de entrenamiento
    # ============================================================
    train_ips = set(hosts[i] for i in train_idx)
    df_train = df[df['SrcAddr'].isin(train_ips) | df['DstAddr'].isin(train_ips)]
    print(f"Flujos de entrenamiento para features: {len(df_train)}")

    host_features = np.zeros((num_hosts, 4))
    src_counts = df_train['SrcAddr'].value_counts()
    dst_counts = df_train['DstAddr'].value_counts()
    src_bytes = df_train.groupby('SrcAddr')['TotBytes'].sum()
    dst_bytes = df_train.groupby('DstAddr')['TotBytes'].sum()

    for ip, idx in host_to_idx.items():
        host_features[idx, 0] = src_counts.get(ip, 0)
        host_features[idx, 1] = dst_counts.get(ip, 0)
        host_features[idx, 2] = src_bytes.get(ip, 0)
        host_features[idx, 3] = dst_bytes.get(ip, 0)

    # Scaler fit SOLO en nodos de entrenamiento
    host_scaler = StandardScaler()
    host_scaler.fit(host_features[train_idx])
    host_features = host_scaler.transform(host_features)
    x_host = torch.tensor(host_features, dtype=torch.float)

    # Features de puertos (también solo de df_train)
    port_features = np.zeros((num_ports, 1))
    sport_counts = df_train['Sport'].value_counts()
    dport_counts = df_train['Dport'].value_counts()

    for port, idx in port_to_idx.items():
        port_features[idx, 0] = sport_counts.get(port, 0) + dport_counts.get(port, 0)

    train_ports = set(df_train['Sport']).union(set(df_train['Dport']))
    train_port_idx = [port_to_idx[p] for p in train_ports if p in port_to_idx]

    port_scaler = StandardScaler()
    if train_port_idx:
        port_scaler.fit(port_features[train_port_idx])
        port_features = port_scaler.transform(port_features)
    x_port = torch.tensor(port_features, dtype=torch.float)

    # ============================================================
    # ARISTAS
    # ============================================================
    src_host_idx = df['SrcAddr'].map(host_to_idx).values
    dst_host_idx = df['DstAddr'].map(host_to_idx).values
    edge_index_host_host = torch.tensor(np.array([src_host_idx, dst_host_idx]), dtype=torch.long)

    # Edge features (escaladas solo en train)
    edge_features_hh = df[['Dur', 'TotPkts', 'TotBytes', 'Proto_encoded']].copy()
    edge_scaler = StandardScaler()
    train_edge_mask = df['SrcAddr'].isin(train_ips) | df['DstAddr'].isin(train_ips)
    edge_scaler.fit(edge_features_hh.loc[train_edge_mask, ['Dur', 'TotPkts', 'TotBytes']])
    edge_features_hh[['Dur', 'TotPkts', 'TotBytes']] = edge_scaler.transform(
        edge_features_hh[['Dur', 'TotPkts', 'TotBytes']]
    )
    edge_attr_hh = torch.tensor(edge_features_hh.values, dtype=torch.float)

    # Aristas Host-Puerto
    src_port_idx = df['Sport'].map(port_to_idx).values
    dst_port_idx = df['Dport'].map(port_to_idx).values

    edge_index_host_port = torch.tensor(np.array(
        [np.concatenate([src_host_idx, dst_host_idx]),
         np.concatenate([src_port_idx, dst_port_idx])]
    ), dtype=torch.long)

    edge_index_port_host = torch.tensor(np.array(
        [np.concatenate([src_port_idx, dst_port_idx]),
         np.concatenate([src_host_idx, dst_host_idx])]
    ), dtype=torch.long)

    # ============================================================
    # CONSTRUIR HeteroData
    # ============================================================
    data = HeteroData()

    data['host'].x = x_host
    data['host'].y = y_host
    data['host'].train_mask = train_mask
    data['host'].val_mask = val_mask
    data['host'].test_mask = test_mask

    data['port'].x = x_port

    data['host', 'communicates_with', 'host'].edge_index = edge_index_host_host
    data['host', 'communicates_with', 'host'].edge_attr = edge_attr_hh

    data['host', 'uses_port', 'port'].edge_index = edge_index_host_port
    data['port', 'associated_with', 'host'].edge_index = edge_index_port_host

    print("\nEstructura final del Grafo Heterogéneo:")
    print(data)

    output_path = PROCESSED_DIR / "ctu13_scenario1_graph.pt"
    torch.save(data, output_path)
    print(f"\nGrafo heterogéneo guardado con éxito en: {output_path}")


if __name__ == '__main__':
    main()
