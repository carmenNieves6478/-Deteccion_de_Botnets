import os
import sys
import json
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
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
    from graphsage_model import GraphSAGEBotnetDetector

    PROCESSED_DIR = PROJECT_ROOT / "datos" / "processed"
    RESULTS_DIR = PROJECT_ROOT / "resultados"
    (RESULTS_DIR / "figuras").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "modelos").mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo activo: {device}")

    graph_path = PROCESSED_DIR / "ctu13_scenario1_graph.pt"
    data = torch.load(graph_path, weights_only=False)
    print("Grafo heterogéneo cargado:")
    print(data)

    data = data.to(device)

    # ============================================================
    # Pesos de clase calculados SOLO a partir del train set
    # ============================================================
    train_mask = data['host'].train_mask
    train_labels = data['host'].y[train_mask].cpu().numpy()
    class_counts = np.bincount(train_labels)
    total_samples = len(train_labels)
    weights = total_samples / (2.0 * class_counts)
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"Pesos de clase (train only): {weights}")

    model = GraphSAGEBotnetDetector(
        hidden_channels=16,
        out_channels=2,
        dropout=0.3
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10
    )

    print(model)

    def train():
        model.train()
        optimizer.zero_grad()
        out = model(data.x_dict, data.edge_index_dict)
        loss = criterion(
            out[data['host'].train_mask],
            data['host'].y[data['host'].train_mask]
        )
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def evaluate(mask):
        model.eval()
        out = model(data.x_dict, data.edge_index_dict)
        loss = criterion(out[mask], data['host'].y[mask]).item()
        pred = out[mask].argmax(dim=-1)

        y_true = data['host'].y[mask].cpu().numpy()
        y_pred = pred.cpu().numpy()

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        return loss, prec, rec, f1

    epochs = 100
    history = {'train_loss': [], 'val_loss': [], 'val_f1': []}
    best_val_f1 = -1.0
    best_model_path = RESULTS_DIR / "modelos" / "best_graphsage_model.pth"

    print("\nIniciando entrenamiento de GraphSAGE Heterogéneo...")
    for epoch in range(1, epochs + 1):
        loss = train()
        val_loss, val_prec, val_rec, val_f1 = evaluate(data['host'].val_mask)

        history['train_loss'].append(loss)
        history['val_loss'].append(val_loss)
        history['val_f1'].append(val_f1)

        scheduler.step(val_loss)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | Loss: {loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val F1: {val_f1:.4f}"
            )

    # Exportar historial de entrenamiento
    with open(RESULTS_DIR / 'training_history.json', 'w') as f:
        json.dump(history, f)
    print(f"Historial guardado en: {RESULTS_DIR / 'training_history.json'}")

    # ============================================================
    # EVALUACIÓN FINAL EN TEST
    # ============================================================
    model.load_state_dict(torch.load(best_model_path, weights_only=False))
    model.eval()

    with torch.no_grad():
        out = model(data.x_dict, data.edge_index_dict)
        test_mask = data['host'].test_mask
        pred = out[test_mask].argmax(dim=-1)
        probs = F.softmax(out[test_mask], dim=-1).cpu().numpy()
        y_true = data['host'].y[test_mask].cpu().numpy()
        y_pred = pred.cpu().numpy()

    # Exportar predicciones y probabilidades
    np.savez(
        RESULTS_DIR / 'test_predictions.npz',
        y_true=y_true, y_pred=y_pred, probs=probs
    )
    print(f"Predicciones guardadas en: {RESULTS_DIR / 'test_predictions.npz'}")

    print("\n================ EVALUACIÓN FINAL EN TEST ================")
    print("Reporte de Clasificación:")
    print(classification_report(
        y_true, y_pred,
        target_names=["Benigno", "Botnet"],
        zero_division=0
    ))

    cm = confusion_matrix(y_true, y_pred)
    print("Matriz de Confusión:")
    print(cm)

    # Exportar matriz de confusión
    with open(RESULTS_DIR / 'confusion_matrix_graphsage.json', 'w') as f:
        json.dump(cm.tolist(), f)

    # Guardar curvas rápidas
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), history['train_loss'], label='Loss Entrenamiento')
    plt.plot(range(1, epochs + 1), history['val_loss'], label='Loss Validación')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Pérdidas de GraphSAGE Heterogéneo')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), history['val_f1'], label='F1-Score Validación', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('F1-Score')
    plt.title('Evolución F1-Score')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    fig_path = RESULTS_DIR / "figuras" / "curvas_graphsage.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"\nCurvas guardadas en: {fig_path}")
    plt.close()


if __name__ == '__main__':
    main()
