import os
import sys
import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix
)


def set_seed(seed=42):
    """Establece semillas globales para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def main():
    set_seed(42)

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.append(str(Path(__file__).parent))
    from graphsage_model import (
        GraphSAGEBotnetDetector, GCNBotnetDetector,
        GATBotnetDetector, MLPBotnetDetector
    )

    PROCESSED_DIR = PROJECT_ROOT / "datos" / "processed"
    RESULTS_DIR = PROJECT_ROOT / "resultados"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Usando dispositivo: {device}")

    graph_path = PROCESSED_DIR / "ctu13_scenario1_graph.pt"
    data = torch.load(graph_path, weights_only=False)
    data = data.to(device)

    # Pesos de clase SOLO del train set
    train_mask = data['host'].train_mask
    train_labels = data['host'].y[train_mask].cpu().numpy()
    class_counts = np.bincount(train_labels)
    total_samples = len(train_labels)
    weights = total_samples / (2.0 * class_counts)
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    confusion_matrices = {}

    def train_and_evaluate(model_name, model, epochs=100):
        print(f"\n--- Entrenando Modelo: {model_name} ---")
        optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )

        best_val_f1 = -1.0
        best_weights = None

        for epoch in range(1, epochs + 1):
            model.train()
            optimizer.zero_grad()

            if model_name == "MLP (No Grafo)":
                out = model(data['host'].x)
            else:
                out = model(data.x_dict, data.edge_index_dict)

            loss = criterion(
                out[data['host'].train_mask],
                data['host'].y[data['host'].train_mask]
            )
            loss.backward()
            optimizer.step()

            # Validación
            model.eval()
            with torch.no_grad():
                if model_name == "MLP (No Grafo)":
                    val_out = model(data['host'].x)
                else:
                    val_out = model(data.x_dict, data.edge_index_dict)

                val_loss = criterion(
                    val_out[data['host'].val_mask],
                    data['host'].y[data['host'].val_mask]
                ).item()
                val_pred = val_out[data['host'].val_mask].argmax(dim=-1).cpu().numpy()
                y_val_true = data['host'].y[data['host'].val_mask].cpu().numpy()
                val_f1 = f1_score(y_val_true, val_pred, zero_division=0)

            scheduler.step(val_loss)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if epoch % 20 == 0:
                print(
                    f"Epoch {epoch:03d} | Train Loss: {loss.item():.4f} | "
                    f"Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}"
                )

        # Inferencia en Test con mejores pesos
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
        model.eval()

        with torch.no_grad():
            if model_name == "MLP (No Grafo)":
                test_out = model(data['host'].x)
            else:
                test_out = model(data.x_dict, data.edge_index_dict)
            test_pred = test_out[data['host'].test_mask].argmax(dim=-1).cpu().numpy()
            y_test_true = data['host'].y[data['host'].test_mask].cpu().numpy()

        acc = accuracy_score(y_test_true, test_pred)
        prec = precision_score(y_test_true, test_pred, zero_division=0)
        rec = recall_score(y_test_true, test_pred, zero_division=0)
        f1 = f1_score(y_test_true, test_pred, zero_division=0)

        cm = confusion_matrix(y_test_true, test_pred)
        confusion_matrices[model_name] = cm.tolist()

        print(
            f"Resultados Test {model_name}: "
            f"Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}"
        )
        return {
            'Accuracy': float(acc),
            'Precision': float(prec),
            'Recall': float(rec),
            'F1-Score': float(f1)
        }

    resultados = {}

    # 1. GraphSAGE (Propuesto)
    sage_model = GraphSAGEBotnetDetector(
        hidden_channels=16, out_channels=2, dropout=0.3
    ).to(device)
    resultados['GraphSAGE (Propuesto)'] = train_and_evaluate(
        "GraphSAGE (Propuesto)", sage_model
    )

    # 2. GCN (Baseline)
    gcn_model = GCNBotnetDetector(
        hidden_channels=16, out_channels=2, dropout=0.3
    ).to(device)
    resultados['GCN (Homogéneo)'] = train_and_evaluate("GCN (Homogéneo)", gcn_model)

    # 3. GAT (Baseline)
    gat_model = GATBotnetDetector(
        hidden_channels=16, out_channels=2, num_heads=2, dropout=0.3
    ).to(device)
    resultados['GAT (Homogéneo)'] = train_and_evaluate("GAT (Homogéneo)", gat_model)

    # 4. MLP (Baseline sin grafos)
    mlp_model = MLPBotnetDetector(
        in_channels=data['host'].x.size(1),
        hidden_channels=16,
        out_channels=2,
        dropout=0.3
    ).to(device)
    resultados['MLP (No Grafo)'] = train_and_evaluate("MLP (No Grafo)", mlp_model)

    # 5. Árbol de Decisión (Baseline sin grafos)
    print("\n--- Entrenando Modelo: Árbol de Decisión ---")
    X_train = data['host'].x[data['host'].train_mask].cpu().numpy()
    y_train = data['host'].y[data['host'].train_mask].cpu().numpy()
    X_test = data['host'].x[data['host'].test_mask].cpu().numpy()
    y_test = data['host'].y[data['host'].test_mask].cpu().numpy()

    dt_classifier = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    dt_classifier.fit(X_train, y_train)

    dt_pred = dt_classifier.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_pred)
    dt_prec = precision_score(y_test, dt_pred, zero_division=0)
    dt_rec = recall_score(y_test, dt_pred, zero_division=0)
    dt_f1 = f1_score(y_test, dt_pred, zero_division=0)

    cm_dt = confusion_matrix(y_test, dt_pred)
    confusion_matrices['Árbol de Decisión'] = cm_dt.tolist()

    print(
        f"Resultados Test Árbol de Decisión: "
        f"Acc: {dt_acc:.4f} | Prec: {dt_prec:.4f} | Rec: {dt_rec:.4f} | F1: {dt_f1:.4f}"
    )
    resultados['Árbol de Decisión'] = {
        'Accuracy': float(dt_acc),
        'Precision': float(dt_prec),
        'Recall': float(dt_rec),
        'F1-Score': float(dt_f1)
    }

    # ============================================================
    # EXPORTAR RESULTADOS
    # ============================================================
    with open(RESULTS_DIR / 'baselines_results.json', 'w') as f:
        json.dump(resultados, f, indent=2)

    with open(RESULTS_DIR / 'confusion_matrices_baselines.json', 'w') as f:
        json.dump(confusion_matrices, f, indent=2)

    print("\n================ TABLA COMPARATIVA DE MODELOS ================")
    print(f"{'Modelo':<30} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 80)
    for model_name, metrics in resultados.items():
        print(
            f"{model_name:<30} | {metrics['Accuracy']:<10.4f} | "
            f"{metrics['Precision']:<10.4f} | {metrics['Recall']:<10.4f} | "
            f"{metrics['F1-Score']:<10.4f}"
        )

    report_path = RESULTS_DIR / "tabla_comparativa.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Comparativa de Modelos de Detección de Botnets (CTU-13)\n\n")
        f.write("| Modelo | Accuracy | Precision | Recall | F1-Score |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")
        for model_name, metrics in resultados.items():
            f.write(
                f"| {model_name} | {metrics['Accuracy']:.4f} | "
                f"{metrics['Precision']:.4f} | {metrics['Recall']:.4f} | "
                f"{metrics['F1-Score']:.4f} |\n"
            )
    print(f"\nTabla guardada en: {report_path}")


if __name__ == '__main__':
    main()
