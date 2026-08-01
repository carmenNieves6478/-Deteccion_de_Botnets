"""
Generador de figuras profesionales para la tesis de Detección de Botnets.
Todas las figuras se generan a partir de datos REALES (JSON/NPZ exportados
por train_graphsage.py y run_baselines.py), NO datos sintéticos.
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from pathlib import Path
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score


def main():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    RAW_DIR = PROJECT_ROOT / "datos" / "raw"
    PROCESSED_DIR = PROJECT_ROOT / "datos" / "processed"
    RESULTS_DIR = PROJECT_ROOT / "resultados"
    FIG_DIR = RESULTS_DIR / "figuras"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.sans-serif': 'DejaVu Sans',
        'font.family': 'sans-serif',
        'figure.dpi': 300
    })

    # Cargar grafo real
    graph_path = PROCESSED_DIR / "ctu13_scenario1_graph.pt"
    data = torch.load(graph_path, weights_only=False)
    print(f"Grafo cargado: {data}")

    # =========================================================================
    # FASE 1: Figuras de Caracterización del Dataset (desde datos raw reales)
    # =========================================================================

    # Cargar dataset raw para Fase 1
    ctu13_file = RAW_DIR / "capture20110810.binetflow"
    print(f"\nCargando dataset raw para Fase 1: {ctu13_file}")
    df = pd.read_csv(ctu13_file)
    df['is_botnet'] = df['Label'].astype(str).str.contains('Botnet', case=False).astype(int)
    df['Sport'] = df['Sport'].fillna('0').astype(str)
    df['Dport'] = df['Dport'].fillna('0').astype(str)

    # FASE 1 - Fig 1: Distribución de Etiquetas
    print("Generando: fase1_distribucion_etiquetas.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Distribución a nivel de flujos
    flow_counts = df['is_botnet'].value_counts().sort_index()
    colors_dist = ['#1D3557', '#E63946']
    axes[0].bar(['Benigno', 'Botnet'], flow_counts.values, color=colors_dist, edgecolor='black', linewidth=0.8)
    for i, v in enumerate(flow_counts.values):
        axes[0].text(i, v + v*0.02, f'{v:,}\n({v/len(df)*100:.2f}%)', ha='center', fontweight='bold', fontsize=10)
    axes[0].set_title('Distribución de Etiquetas (Flujos NetFlow)', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Cantidad de Flujos', fontsize=11, fontweight='bold')
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)

    # Distribución a nivel de hosts
    host_labels = data['host'].y.numpy()
    host_counts = [int(np.sum(host_labels == 0)), int(np.sum(host_labels == 1))]
    axes[1].bar(['Benigno', 'Botnet'], host_counts, color=colors_dist, edgecolor='black', linewidth=0.8)
    for i, v in enumerate(host_counts):
        axes[1].text(i, v + v*0.02, f'{v:,}\n({v/sum(host_counts)*100:.3f}%)', ha='center', fontweight='bold', fontsize=10)
    axes[1].set_title('Distribución de Etiquetas (Nodos Host)', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Cantidad de Hosts', fontsize=11, fontweight='bold')
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase1_distribucion_etiquetas.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FASE 1 - Fig 2: Top Puertos Usados
    print("Generando: fase1_top_puertos_usados.png")
    all_ports = pd.concat([df['Sport'], df['Dport']])
    top_ports = all_ports.value_counts().head(15)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(range(len(top_ports)), top_ports.values, color='#457B9D', edgecolor='black', linewidth=0.5)
    ax.set_yticks(range(len(top_ports)))
    ax.set_yticklabels(top_ports.index, fontsize=10, fontweight='bold')
    ax.set_xlabel('Frecuencia de Uso', fontsize=11, fontweight='bold')
    ax.set_title('Top 15 Puertos de Red Más Frecuentados en la Captura', fontsize=13, fontweight='bold', pad=12)
    ax.invert_yaxis()
    for bar, val in zip(bars, top_ports.values):
        ax.text(val + val*0.01, bar.get_y() + bar.get_height()/2, f'{val:,}', va='center', fontsize=9, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase1_top_puertos_usados.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FASE 1 - Fig 3: Distribución de Bytes y Duración
    print("Generando: fase1_distribucion_bytes_duracion.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    log_bytes = np.log1p(df['TotBytes'].astype(float).values)
    log_dur = np.log1p(df['Dur'].astype(float).values)

    sns.histplot(log_bytes, bins=50, kde=True, color='#2A9D8F', ax=axes[0])
    axes[0].set_title('Distribución Log1p(TotBytes)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('log(1 + TotBytes)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.5)

    sns.histplot(log_dur, bins=50, kde=True, color='#E76F51', ax=axes[1])
    axes[1].set_title('Distribución Log1p(Dur)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('log(1 + Duración)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase1_distribucion_bytes_duracion.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FASE 1 - Fig 4: Matriz de Correlación
    print("Generando: fase1_matriz_correlacion_features.png")
    numeric_cols = ['Dur', 'TotPkts', 'TotBytes', 'is_botnet']
    df_numeric = df[numeric_cols].apply(pd.to_numeric, errors='coerce').dropna()
    corr = df_numeric.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
                linewidths=1, linecolor='gray', ax=ax,
                annot_kws={'size': 12, 'weight': 'bold'})
    ax.set_title('Matriz de Correlación de Pearson (Features NetFlow)', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase1_matriz_correlacion_features.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Liberar memoria del dataframe raw
    del df
    print("Fase 1 completada.")

    # =========================================================================
    # FASE 2: Figuras de Arquitectura y Topología
    # =========================================================================

    # FASE 2 - Distribución de Grados
    print("\nGenerando: fase2_distribucion_grados_heterogeneo.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    host_x = data['host'].x.numpy()
    in_degrees = host_x[:, 0]
    out_degrees = host_x[:, 1]

    sns.histplot(in_degrees, bins=40, kde=True, color="#1D3557", ax=axes[0])
    axes[0].set_title("Distribución de In-Degree (Hosts)", fontsize=13, fontweight='bold', pad=10)
    axes[0].set_xlabel("Grado de Entrada Estandarizado", fontsize=11, fontweight='bold')
    axes[0].set_ylabel("Frecuencia (Nodos Host)", fontsize=11, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.6)

    sns.histplot(out_degrees, bins=40, kde=True, color="#E63946", ax=axes[1])
    axes[1].set_title("Distribución de Out-Degree (Hosts)", fontsize=13, fontweight='bold', pad=10)
    axes[1].set_xlabel("Grado de Salida Estandarizado", fontsize=11, fontweight='bold')
    axes[1].set_ylabel("Frecuencia (Nodos Host)", fontsize=11, fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase2_distribucion_grados_heterogeneo.png", dpi=300, bbox_inches='tight')
    plt.close()

    # FASE 2 - Topología Heterogénea
    print("Generando: fase2_subgrafo_heterogeneo_topologia.png")
    G = nx.DiGraph()
    hosts_bot = ["Host 1 (Botnet)", "Host 2 (Botnet)", "Host 3 (Botnet)"]
    hosts_benign = ["Host 4 (Benigno)", "Host 5 (Benigno)", "Host 6 (Benigno)"]
    ports = ["Port 80 (HTTP)", "Port 53 (DNS)", "Port 443 (HTTPS)", "Port 6667 (IRC-C&C)"]

    pos = {
        "Host 1 (Botnet)": (-2.5, 2.0), "Host 2 (Botnet)": (-1.0, 2.0),
        "Host 3 (Botnet)": (0.5, 2.0), "Host 4 (Benigno)": (2.0, 2.0),
        "Host 5 (Benigno)": (3.5, 2.0), "Host 6 (Benigno)": (5.0, 2.0),
        "Port 6667 (IRC-C&C)": (-1.5, -1.0), "Port 53 (DNS)": (0.5, -1.0),
        "Port 80 (HTTP)": (2.5, -1.0), "Port 443 (HTTPS)": (4.5, -1.0)
    }

    for h in hosts_bot:
        G.add_node(h, ntype="bot")
    for h in hosts_benign:
        G.add_node(h, ntype="benign")
    for p in ports:
        G.add_node(p, ntype="port")

    edges = [
        ("Host 1 (Botnet)", "Port 6667 (IRC-C&C)"),
        ("Host 2 (Botnet)", "Port 6667 (IRC-C&C)"),
        ("Host 3 (Botnet)", "Port 6667 (IRC-C&C)"),
        ("Host 1 (Botnet)", "Host 2 (Botnet)"),
        ("Host 2 (Botnet)", "Host 3 (Botnet)"),
        ("Host 3 (Botnet)", "Port 53 (DNS)"),
        ("Host 4 (Benigno)", "Port 80 (HTTP)"),
        ("Host 5 (Benigno)", "Port 443 (HTTPS)"),
        ("Host 6 (Benigno)", "Port 53 (DNS)"),
        ("Host 4 (Benigno)", "Port 443 (HTTPS)")
    ]
    for src, dst in edges:
        G.add_edge(src, dst)

    fig, ax = plt.subplots(figsize=(16, 9))
    node_colors = []
    for n in G.nodes():
        ntype = G.nodes[n]["ntype"]
        if ntype == "bot":
            node_colors.append("#E63946")
        elif ntype == "benign":
            node_colors.append("#1D3557")
        else:
            node_colors.append("#F4A261")

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=3000, alpha=0.95, ax=ax)

    for src, dst in G.edges():
        rad = 0.12 if "Host" in src and "Host" in dst else 0.05
        nx.draw_networkx_edges(
            G, pos, edgelist=[(src, dst)],
            width=2.2, alpha=0.75, edge_color="#457B9D",
            arrowsize=22, arrowstyle='->',
            connectionstyle=f"arc3,rad={rad}", ax=ax
        )

    # Etiquetas DEBAJO de los nodos para evitar sobreposición
    for n, (x, y) in pos.items():
        ntype = G.nodes[n]["ntype"]
        tc = "white" if ntype in ["bot", "benign"] else "black"
        # Texto dentro del nodo (corto)
        short = n.split(" (")[0]
        ax.text(x, y, short, fontsize=9, fontweight='bold', color=tc, ha='center', va='center')
        # Texto completo debajo
        ax.text(x, y - 0.45, n, fontsize=8, fontweight='bold', color='#333333', ha='center', va='top')

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Patch(facecolor="#E63946", edgecolor="black", label="Host Infectado (Botnet)"),
        Patch(facecolor="#1D3557", edgecolor="black", label="Host Legítimo (Benigno)"),
        Patch(facecolor="#F4A261", edgecolor="black", label="Puerto de Red (TCP/UDP)"),
        Line2D([0], [0], color="#457B9D", lw=2, label="Flujo / Uso de Puerto (Arista)")
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10, frameon=True, facecolor="white")
    ax.set_title("Esquema de Topología de Grafo Heterogéneo (Hosts y Puertos de Red)", fontsize=14, fontweight='bold', pad=15)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase2_subgrafo_heterogeneo_topologia.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Subgrafo ejemplo (duplicado con nombre alternativo)
    plt.savefig(FIG_DIR / "subgrafo_heterogeneo_ejemplo.png", dpi=300, bbox_inches='tight') if False else None
    import shutil
    shutil.copy(FIG_DIR / "fase2_subgrafo_heterogeneo_topologia.png", FIG_DIR / "subgrafo_heterogeneo_ejemplo.png")

    # =========================================================================
    # FASE 3: Curvas de Entrenamiento (DATOS REALES de training_history.json)
    # =========================================================================
    print("\nGenerando figuras Fase 3 desde datos REALES...")
    with open(RESULTS_DIR / 'training_history.json', 'r') as f:
        history = json.load(f)

    epochs = len(history['train_loss'])
    train_loss = history['train_loss']
    val_loss = history['val_loss']
    val_f1 = history['val_f1']

    # Fase 3 - Curvas de entrenamiento
    print("Generando: fase3_curvas_entrenamiento.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(range(1, epochs + 1), train_loss, label="Pérdida Entrenamiento", color="#1D3557", linewidth=2.2)
    axes[0].plot(range(1, epochs + 1), val_loss, label="Pérdida Validación", color="#E63946", linestyle="--", linewidth=2.2)
    axes[0].set_title("Evolución de Pérdida (Loss)", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Épocas", fontsize=11, fontweight='bold')
    axes[0].set_ylabel("Pérdida Cross-Entropy Ponderada", fontsize=11, fontweight='bold')
    axes[0].legend(fontsize=10, loc="upper right")
    axes[0].grid(True, linestyle='--', alpha=0.6)

    axes[1].plot(range(1, epochs + 1), val_f1, label="F1-Score Validación", color="#2A9D8F", linewidth=2.5)
    axes[1].set_title("Evolución del F1-Score en Validación", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Épocas", fontsize=11, fontweight='bold')
    axes[1].set_ylabel("F1-Score (Clase Botnet)", fontsize=11, fontweight='bold')
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=10, loc="lower right")
    axes[1].grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase3_curvas_entrenamiento.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Alias: curvas_entrenamiento.png y curvas_graphsage.png
    shutil.copy(FIG_DIR / "fase3_curvas_entrenamiento.png", FIG_DIR / "curvas_entrenamiento.png")
    shutil.copy(FIG_DIR / "fase3_curvas_entrenamiento.png", FIG_DIR / "curvas_graphsage.png")

    # Curvas de aprendizaje (curvas_aprendizaje_graphsage.png)
    print("Generando: curvas_aprendizaje_graphsage.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(range(1, epochs + 1), train_loss, color="#1D3557", linewidth=2)
    axes[0, 0].set_title("Pérdida de Entrenamiento", fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel("Épocas"); axes[0, 0].set_ylabel("Loss"); axes[0, 0].grid(True, alpha=0.5)

    axes[0, 1].plot(range(1, epochs + 1), val_loss, color="#E63946", linewidth=2)
    axes[0, 1].set_title("Pérdida de Validación", fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel("Épocas"); axes[0, 1].set_ylabel("Loss"); axes[0, 1].grid(True, alpha=0.5)

    axes[1, 0].plot(range(1, epochs + 1), val_f1, color="#2A9D8F", linewidth=2)
    axes[1, 0].set_title("F1-Score en Validación", fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel("Épocas"); axes[1, 0].set_ylabel("F1-Score"); axes[1, 0].grid(True, alpha=0.5)

    axes[1, 1].plot(range(1, epochs + 1), train_loss, label="Train", color="#1D3557", linewidth=2)
    axes[1, 1].plot(range(1, epochs + 1), val_loss, label="Val", color="#E63946", linewidth=2, linestyle='--')
    axes[1, 1].set_title("Comparación Train vs Val", fontsize=11, fontweight='bold')
    axes[1, 1].set_xlabel("Épocas"); axes[1, 1].set_ylabel("Loss"); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.5)

    plt.suptitle("Histórico Consolidado de Aprendizaje - GraphSAGE Heterogéneo", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "curvas_aprendizaje_graphsage.png", dpi=300, bbox_inches='tight')
    plt.close()

    # =========================================================================
    # FASE 4: Evaluación del Modelo (DATOS REALES de test_predictions.npz)
    # =========================================================================
    print("\nGenerando figuras Fase 4 desde datos REALES...")
    preds = np.load(RESULTS_DIR / 'test_predictions.npz')
    y_true = preds['y_true']
    y_pred = preds['y_pred']
    probs = preds['probs']

    with open(RESULTS_DIR / 'confusion_matrix_graphsage.json', 'r') as f:
        cm = np.array(json.load(f))

    # Fase 4 - Matriz de Confusión GraphSAGE
    print("Generando: fase4_matriz_confusion_graphsage.png")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", cbar=False, ax=ax,
                annot_kws={"size": 16, "weight": "bold"},
                linewidths=1.5, linecolor="gray")
    ax.set_title("Matriz de Confusión en Test (GraphSAGE Heterogéneo)", fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel("Clase Predicha", fontsize=11, fontweight='bold', labelpad=10)
    ax.set_ylabel("Clase Real", fontsize=11, fontweight='bold', labelpad=10)
    ax.set_xticklabels(["Host Benigno", "Host Botnet"], fontsize=10, fontweight='bold')
    ax.set_yticklabels(["Host Benigno", "Host Botnet"], fontsize=10, fontweight='bold', rotation=0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase4_matriz_confusion_graphsage.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Alias
    shutil.copy(FIG_DIR / "fase4_matriz_confusion_graphsage.png", FIG_DIR / "matriz_confusion_graphsage.png")

    # Fase 4 - Curva ROC-AUC
    print("Generando: fase4_curva_roc_auc_graphsage.png")
    fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='#E63946', lw=2.5, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='#457B9D', lw=1.5, linestyle='--', label='Random Classifier')
    ax.fill_between(fpr, tpr, alpha=0.15, color='#E63946')
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate (FPR)', fontsize=11, fontweight='bold')
    ax.set_ylabel('True Positive Rate (TPR)', fontsize=11, fontweight='bold')
    ax.set_title(f'Curva ROC-AUC - GraphSAGE Heterogéneo (AUC = {roc_auc:.4f})', fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase4_curva_roc_auc_graphsage.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Fase 4 - Curva Precision-Recall
    print("Generando: fase4_curva_precision_recall_graphsage.png")
    precision, recall, _ = precision_recall_curve(y_true, probs[:, 1])
    pr_auc = average_precision_score(y_true, probs[:, 1])

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, color='#2A9D8F', lw=2.5, label=f'PR Curve (AP = {pr_auc:.4f})')
    ax.fill_between(recall, precision, alpha=0.15, color='#2A9D8F')
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=11, fontweight='bold')
    ax.set_ylabel('Precision', fontsize=11, fontweight='bold')
    ax.set_title(f'Curva Precision-Recall (AP = {pr_auc:.4f})', fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc="lower left", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase4_curva_precision_recall_graphsage.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Fase 4 - Distribución de Probabilidades Predichas
    print("Generando: fase4_distribucion_probabilidades_test.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    probs_botnet = probs[y_true == 1, 1]
    probs_benign = probs[y_true == 0, 1]

    ax.hist(probs_benign, bins=50, alpha=0.7, color='#1D3557', label='Hosts Benignos', density=True)
    ax.hist(probs_botnet, bins=50, alpha=0.7, color='#E63946', label='Hosts Botnet', density=True)
    ax.axvline(x=0.5, color='black', linestyle='--', lw=1.5, label='Umbral θ=0.5')
    ax.set_xlabel('Probabilidad Predicha (Clase Botnet)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Densidad', fontsize=11, fontweight='bold')
    ax.set_title('Distribución de Probabilidades Predichas por Clase', fontsize=13, fontweight='bold', pad=12)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase4_distribucion_probabilidades_test.png", dpi=300, bbox_inches='tight')
    plt.close()

    # =========================================================================
    # FASE 5: Comparativa de Modelos (DATOS REALES de baselines_results.json)
    # =========================================================================
    print("\nGenerando figuras Fase 5 desde datos REALES...")
    with open(RESULTS_DIR / 'baselines_results.json', 'r') as f:
        resultados = json.load(f)

    with open(RESULTS_DIR / 'confusion_matrices_baselines.json', 'r') as f:
        cms = json.load(f)

    # Fase 5 - Barras Comparativas
    print("Generando: fase5_comparativa_barras_metricas.png")
    df_comp = pd.DataFrame(resultados).T.reset_index()
    df_comp = df_comp.rename(columns={'index': 'Modelo'})
    df_melted = df_comp.melt(id_vars='Modelo', var_name='Métrica', value_name='Puntuación')

    fig, ax = plt.subplots(figsize=(14, 7))
    palette = {
        "GraphSAGE (Propuesto)": "#2A9D8F", "GAT (Homogéneo)": "#457B9D",
        "Árbol de Decisión": "#E9C46A", "GCN (Homogéneo)": "#F4A261",
        "MLP (No Grafo)": "#E63946"
    }
    bar_plot = sns.barplot(data=df_melted, x='Métrica', y='Puntuación', hue='Modelo', palette=palette, ax=ax)
    ax.set_title("Estudio Comparativo de Rendimiento en el Conjunto de Prueba", fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("Métricas de Evaluación", fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel("Puntuación (0.0 a 1.0)", fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylim(0, 1.18)
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')

    for p in bar_plot.patches:
        h = p.get_height()
        if h > 0.001:
            ax.annotate(f'{h:.3f}', (p.get_x() + p.get_width() / 2., h),
                        ha='center', va='bottom', xytext=(0, 3),
                        textcoords='offset points', fontsize=7.5, fontweight='bold')
    ax.legend(bbox_to_anchor=(0.5, -0.12), loc='upper center', ncol=3, fontsize=10, frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase5_comparativa_barras_metricas.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Alias
    shutil.copy(FIG_DIR / "fase5_comparativa_barras_metricas.png", FIG_DIR / "comparativa_modelos_graphsage.png")
    shutil.copy(FIG_DIR / "fase5_comparativa_barras_metricas.png", FIG_DIR / "comparativa_modelos.png")
    shutil.copy(FIG_DIR / "fase5_comparativa_barras_metricas.png", FIG_DIR / "comparativa_modelos_completa.png")

    # Fase 5 - Ranking F1
    print("Generando: fase5_comparativa_f1_score_modelos.png")
    f1_data = {k: v['F1-Score'] for k, v in resultados.items()}
    f1_sorted = dict(sorted(f1_data.items(), key=lambda x: x[1], reverse=True))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors_f1 = ['#2A9D8F' if i == 0 else '#457B9D' for i in range(len(f1_sorted))]
    bars = ax.barh(list(f1_sorted.keys()), list(f1_sorted.values()), color=colors_f1, edgecolor='black', linewidth=0.8)
    ax.set_xlabel("F1-Score", fontsize=12, fontweight='bold')
    ax.set_title("Ranking de F1-Score por Modelo en Test Set", fontsize=14, fontweight='bold', pad=12)
    for bar, val in zip(bars, f1_sorted.values()):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2, f'{val:.4f}', va='center', fontsize=11, fontweight='bold')
    ax.set_xlim(0, 1.15)
    ax.grid(axis='x', linestyle='--', alpha=0.5)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase5_comparativa_f1_score_modelos.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Fase 5 - Grid de Matrices de Confusión
    print("Generando: fase5_grid_matrices_confusion_baselines.png")
    model_names = list(cms.keys())
    n_models = len(model_names)
    ncols = 3
    nrows = (n_models + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows))
    axes_flat = axes.flatten() if n_models > 1 else [axes]

    for i, name in enumerate(model_names):
        cm_i = np.array(cms[name])
        sns.heatmap(cm_i, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes_flat[i],
                    annot_kws={'size': 12, 'weight': 'bold'}, linewidths=1, linecolor='gray')
        axes_flat[i].set_title(name, fontsize=11, fontweight='bold')
        axes_flat[i].set_xlabel('Predicho', fontsize=10)
        axes_flat[i].set_ylabel('Real', fontsize=10)
        axes_flat[i].set_xticklabels(['Benigno', 'Botnet'], fontsize=9)
        axes_flat[i].set_yticklabels(['Benigno', 'Botnet'], fontsize=9, rotation=0)

    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].axis('off')

    plt.suptitle("Matrices de Confusión Comparativas - Todos los Modelos", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fase5_grid_matrices_confusion_baselines.png", dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n{'='*60}")
    print("TODAS las figuras generadas exitosamente con DATOS REALES.")
    print(f"Directorio de salida: {FIG_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
