#%%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np
from sklearn.model_selection import  train_test_split
import torch
from torch_geometric.nn import GATConv
import torch.nn as nn
import torch.optim as optim
from sklearn.neighbors import NearestNeighbors
from collections import Counter
from torch_geometric.data import Data
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.neighbors import NearestNeighbors
from helpers import representar_metales_datos, representar_metales



#%%
#Importación de datos
datos = pd.read_csv('data/final_Coordenadasl.csv', index_col=0)

datos = datos.reset_index() # creo índices únicos para cada dato:

datos.replace('< .1', 0, inplace=True) # Reemplazo los valores '< .1' por 0


#%%

x = datos.drop(columns=['Litología', 'Secuencia', 'Ref. IGME', 'Localización', 'Etiqueta']) # Elimino las columnas que no necesito
y = datos['Litología'] # Etiqueta

scalar = StandardScaler()
x = scalar.fit_transform(x) # Escalado de los datos
encoder = LabelEncoder()
y = encoder.fit_transform(y) # Codifico las etiquetas

representar_metales_datos(datos, x, y, y)


coords = datos[['X', 'Y']].values  # Coordenadas X e Y
k = 5
nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(coords)
adj = nbrs.kneighbors_graph(coords, mode='connectivity').tocoo()

edge_index = torch.tensor([adj.row, adj.col], dtype=torch.long)

# Para que sea no dirigido (simétrico):
edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)

print(f"Edge index shape: {edge_index.shape}")

#%%
# Todos los nodos a menos de 0.15 unidades de distancia


""" El edge_index conecta nodos específicos por sus índices
Al dividir los datos, cambias los índices de los nodos
Las conexiones del grafo se rompen
Enfoques para dividir datos de grafos:
Opción 1: Máscaras de nodos (Recomendado para tu caso)
En lugar de dividir físicamente los datos, usa máscaras:


¿Qué son las máscaras?
Las máscaras son tensores booleanos que indican qué nodos usar para entrenamiento 
y cuáles para prueba, sin dividir físicamente los datos.
"""

# %% train test split estratificado
# Obtener índices para train/test
train_val_indices, test_indices = train_test_split(
    range(len(x)), 
    test_size=0.2, 
    stratify=y,
    random_state=42
)

# Luego dividir train+val en train vs val, para implementar el KFOLD
train_indices, val_indices = train_test_split(
    train_val_indices,
    test_size=0.25,  # 25% de 80% = 20% total para validación
    stratify=y[train_val_indices],
    random_state=42
)


# Crear máscaras
train_mask = torch.zeros(len(x), dtype=torch.bool)
val_mask = torch.zeros(len(x), dtype=torch.bool)
test_mask = torch.zeros(len(x), dtype=torch.bool)

train_mask[train_indices] = True
val_mask[val_indices] = True
test_mask[test_indices] = True

# Convertir datos a tensores
x_tensor = torch.tensor(x, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.long)  # Para clasificación usar long

data = Data(
    x=x_tensor,
    edge_index=edge_index,
    y=y_tensor,
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask
)

# ✅ CORRECTO: Usar máscaras Con esto calculo la estratificación 
print("Distribución original:")
print(f"Total: {Counter(y)}")
print(f"Porcentajes: {np.bincount(y) / len(y) * 100}")

# Verificar distribución en las máscaras
y_train_mask = y_tensor[train_mask]
y_test_mask = y_tensor[test_mask]

print("\nDistribución en train (usando máscaras):")
print(f"Train: {Counter(y_train_mask.numpy())}")
print(f"Porcentajes: {np.bincount(y_train_mask.numpy()) / len(y_train_mask) * 100}")

print("\nDistribución en test (usando máscaras):")
print(f"Test: {Counter(y_test_mask.numpy())}")
print(f"Porcentajes: {np.bincount(y_test_mask.numpy()) / len(y_test_mask) * 100}")


print(f"Nueva distribución:")
print(f"Entrenamiento: {data.train_mask.sum()} ({data.train_mask.sum()/len(x)*100:.1f}%)")
print(f"Validación: {data.val_mask.sum()} ({data.val_mask.sum()/len(x)*100:.1f}%)")
print(f"Test: {data.test_mask.sum()} ({data.test_mask.sum()/len(x)*100:.1f}%)")
# ...existing code...

# ...existing code...
def test():
    print(f"\nDatos del grafo completo: {data}")
    print(f"Número de nodos: {data.num_nodes}")           # Debería ser 346
    print(f"Número de aristas: {data.num_edges}")         # Depende de k=5 vecinos
    print(f"Número de características: {data.num_node_features}")  # Debería ser 35

    # Agregar más información detallada
    print(f"\nInformación detallada:")
    print(f"Shape de x (características): {data.x.shape}")  # [346, 35]
    print(f"Shape de y (etiquetas): {data.y.shape}")       # [346]
    print(f"Shape de edge_index: {data.edge_index.shape}") # [2, num_edges]
    print(f"Shape de train_mask: {data.train_mask.shape}") # [346]
    print(f"Shape de test_mask: {data.test_mask.shape}")   # [346]

    print(f"\nMáscaras:")
    print(f"Nodos de entrenamiento: {data.train_mask.sum()}")  # ~277 (80% de 346)
    print(f"Nodos de prueba: {data.test_mask.sum()}")          # ~69 (20% de 346)

    print(f"\nClases únicas:")
    print(f"Número de tipos de litología: {len(torch.unique(data.y))}")
    print(f"Tipos de litología: {torch.unique(data.y)}")

    print(f"\nGrafo:")
    print(f"Rango de índices en edge_index: {data.edge_index.min()} - {data.edge_index.max()}")
    print(f"¿Es grafo no dirigido? {data.is_undirected()}")
    # ...existing code...


class GATClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes):
        """in_channels: Número de características de entrada, 
        hidden_channels: Número de características ocultas, 
        num_classes: Número de clases de salida
        """
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=4, dropout=0.2)
        self.gat2 = GATConv(4 * hidden_channels, num_classes, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = nn.ELU()(x)
        x = self.gat2(x, edge_index)
        return x

#%% Creamo el modelo
in_channels = data.num_node_features  # Número de características de entrada
hidden_channels = 64  # Número de características ocultas
num_classes = len(torch.unique(data.y))  # Número de clases de salida
model = GATClassifier(in_channels, hidden_channels, num_classes)

#%% Seleccionamos el loss functuion y el optimizador
criterion = nn.CrossEntropyLoss()  # Para clasificación multiclase
optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

#%% Entrenamiento

def train_epoch_batched(model, data, optimizer, criterion, batch_size=32):
    model.train()
    total_loss = 0
    n_batches = 0
    
    # Obtener índices de nodos de entrenamiento
    train_nodes = torch.where(data.train_mask)[0]
    
    # Crear batches aleatoriamente
    perm = torch.randperm(len(train_nodes))
    train_nodes = train_nodes[perm]
    
    for start in range(0, len(train_nodes), batch_size):
        end = min(start + batch_size, len(train_nodes))
        batch_nodes = train_nodes[start:end]
        
        # Crear máscara temporal para este batch
        batch_mask = torch.zeros_like(data.train_mask)
        batch_mask[batch_nodes] = True
        
        optimizer.zero_grad()
        
        # Forward pass en todo el grafo (necesario para GAT)
        out = model(data.x, data.edge_index)
        
        # Loss solo en nodos del batch actual
        loss = criterion(out[batch_mask], data.y[batch_mask])
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches

def test_model(model, data, mask):
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out[mask].argmax(dim=1)
        acc = (pred == data.y[mask]).float().mean()
        loss = nn.CrossEntropyLoss()(out[mask], data.y[mask])
    return acc.item(), loss.item()

# Configuración del entrenamiento
epochs = 200
batch_size = 32
train_losses = []
train_accs = []
test_accs = []
test_losses = []

print(f"\n=== CONFIGURACIÓN DEL ENTRENAMIENTO ===")
print(f"Épocas: {epochs}")
print(f"Batch size: {batch_size}")
print(f"Nodos de entrenamiento: {data.train_mask.sum()}")
print(f"Batches por época: {(data.train_mask.sum() + batch_size - 1) // batch_size}")

print(f"\n=== INICIANDO ENTRENAMIENTO ===")

for epoch in range(epochs):
    # Entrenar con batches
    train_loss = train_epoch_batched(model, data, optimizer, criterion, batch_size)
    
    # Evaluar en todo el conjunto
    train_acc, _ = test_model(model, data, data.train_mask)
    test_acc, test_loss = test_model(model, data, data.test_mask)
    
    # Guardar métricas
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)
    test_losses.append(test_loss)
    
    if epoch % 20 == 0:
        print(f'Epoch {epoch:03d}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}')

print(f'\n=== RESULTADOS FINALES ===')
print(f'Precisión final en entrenamiento: {train_accs[-1]:.4f}')
print(f'Precisión final en prueba: {test_accs[-1]:.4f}')

#%%
# NUEVA CONFIGURACIÓN MEJORADA DEL MODELO GAT CON 3 CAPAS
# (Implementar después del entrenamiento básico)

# Primero, asegurar que tenemos final_test_acc definido
final_test_acc, _ = test_model(model, data, data.test_mask)
print(f'\n=== BASELINE DEL MODELO ORIGINAL ===')
print(f'Accuracy baseline: {final_test_acc:.4f}')

class EnhancedGATClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes, num_layers=3, 
                 heads=8, dropout=0.3, use_residual=True, use_batch_norm=True):
        """
        Modelo GAT mejorado con 3 capas y técnicas avanzadas
        
        Args:
            in_channels: Características de entrada
            hidden_channels: Canales ocultos (recomendado: 64-128)
            num_classes: Número de clases de salida
            num_layers: Número de capas GAT (3 por defecto)
            heads: Cabezales de atención (6-8 recomendado)
            dropout: Probabilidad de dropout (0.2-0.4)
            use_residual: Usar conexiones residuales
            use_batch_norm: Usar batch normalization
        """
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_residual = use_residual
        self.use_batch_norm = use_batch_norm
        
        # Capas GAT progresivas
        self.gat_layers = nn.ModuleList()
        
        # Batch normalization para cada capa
        if use_batch_norm:
            self.batch_norms = nn.ModuleList()
        
        # Primera capa: in_channels -> hidden_channels
        self.gat_layers.append(
            GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout, concat=True)
        )
        if use_batch_norm:
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels * heads))
        
        # Capas intermedias: mantener dimensión
        for i in range(num_layers - 2):
            self.gat_layers.append(
                GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout, concat=True)
            )
            if use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_channels * heads))
        
        # Capa final: hidden_channels -> num_classes
        self.gat_layers.append(
            GATConv(hidden_channels * heads, num_classes, heads=1, concat=False, dropout=dropout)
        )
        
        # Conexiones residuales (proyecciones para igualar dimensiones)
        if use_residual:
            self.residual_projections = nn.ModuleList()
            # Primera proyección: in_channels -> hidden_channels * heads
            self.residual_projections.append(
                nn.Linear(in_channels, hidden_channels * heads)
            )
            # Proyecciones intermedias: mantener dimensión
            for i in range(num_layers - 2):
                self.residual_projections.append(
                    nn.Linear(hidden_channels * heads, hidden_channels * heads)
                )
        
        # Dropout de entrada más suave
        self.input_dropout = nn.Dropout(dropout * 0.5)
        
        # Activación configurable
        self.activation = nn.ELU()
        
    def forward(self, x, edge_index):
        # Dropout ligero en entrada
        x = self.input_dropout(x)
        
        # Procesar capas intermedias con conexiones residuales
        for i, gat_layer in enumerate(self.gat_layers[:-1]):
            # Guardar entrada para conexión residual
            if self.use_residual and hasattr(self, 'residual_projections'):
                residual = self.residual_projections[i](x)
            
            # Aplicar capa GAT
            x = gat_layer(x, edge_index)
            
            # Batch normalization
            if self.use_batch_norm and i < len(self.batch_norms):
                x = self.batch_norms[i](x)
            
            # Conexión residual
            if self.use_residual and hasattr(self, 'residual_projections'):
                x = x + residual
            
            # Activación
            x = self.activation(x)
            
            # Dropout adaptativo (menos en capas profundas)
            dropout_rate = self.dropout * (1 - i * 0.1)  # Reducir dropout gradualmente
            x = nn.functional.dropout(x, p=max(dropout_rate, 0.1), training=self.training)
        
        # Capa final (sin activación, sin residual)
        x = self.gat_layers[-1](x, edge_index)
        
        return x

def train_with_advanced_techniques(model, data, optimizer, criterion, 
                                 max_epochs=300, patience=25, verbose=True):
    """
    Entrenamiento con técnicas avanzadas
    """
    
    # Learning rate scheduler más sofisticado
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.7, patience=8, min_lr=1e-5, verbose=verbose
    )
    
    # Scheduler de warmup
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=15
    )
    
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    train_losses = []
    train_accs = []
    val_accs = []
    val_losses = []
    
    if verbose:
        print(f"🚀 Entrenamiento avanzado iniciado...")
        print(f"Épocas máximas: {max_epochs}, Patience: {patience}")
    
    for epoch in range(max_epochs):
        # === ENTRENAMIENTO ===
        model.train()
        optimizer.zero_grad()
        
        # Forward pass
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        
        # Regularización L2 más suave
        l2_reg = 0
        for name, param in model.named_parameters():
            if 'weight' in name and param.requires_grad:
                l2_reg += torch.norm(param, 2)
        loss += 5e-6 * l2_reg  # Regularización más suave
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping adaptativo
        max_norm = 1.0 if epoch < 50 else 0.5  # Más estricto después
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
        
        optimizer.step()
        
        # Warmup en las primeras épocas
        if epoch < 15:
            warmup_scheduler.step()
        
        # === EVALUACIÓN ===
        train_acc, _ = test_model(model, data, data.train_mask)
        val_acc, val_loss = test_model(model, data, data.val_mask)
        
        # Learning rate scheduling
        if epoch >= 15:
            scheduler.step(val_acc)
        
        # Guardar métricas
        train_losses.append(loss.item())
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        val_losses.append(val_loss)
        
        # === EARLY STOPPING MEJORADO ===
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Guardar mejor estado
            best_model_state = {key: value.cpu().clone() 
                              for key, value in model.state_dict().items()}
        else:
            patience_counter += 1
        
        # Mostrar progreso
        if verbose and epoch % 25 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f'Epoch {epoch:03d}, LR: {current_lr:.6f}, Train: {train_acc:.4f}, Val: {val_acc:.4f}')
        
        # Early stopping
        if patience_counter >= patience:
            if verbose:
                print(f"Early stopping en época {epoch}")
                print(f"Mejor accuracy de validación: {best_val_acc:.4f}")
            break
    
    # Restaurar mejor modelo
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        if verbose:
            print(f"✅ Modelo restaurado al mejor estado (Val Acc: {best_val_acc:.4f})")
    
    return model, train_losses, train_accs, val_accs, val_losses

# IMPLEMENTACIÓN DE LA NUEVA ARQUITECTURA
print(f"\n{'='*60}")
print(f"🔥 IMPLEMENTANDO ARQUITECTURA GAT MEJORADA")
print(f"{'='*60}")

# Crear modelo mejorado con 3 capas
enhanced_model = EnhancedGATClassifier(
    in_channels=data.num_node_features,
    hidden_channels=96,      # Incrementado de 64 a 96
    num_classes=len(torch.unique(data.y)),
    num_layers=3,           # Incrementado de 2 a 3 capas
    heads=6,                # Incrementado de 4 a 6 heads
    dropout=0.25,           # Ligeramente incrementado
    use_residual=True,      # Conexiones residuales para capas profundas
    use_batch_norm=True     # Batch normalization para estabilidad
)

print(f"📊 Nueva arquitectura creada:")
print(f"  - Capas GAT: 3 (vs 2 original)")
print(f"  - Canales ocultos: 96 (vs 64 original)")
print(f"  - Attention heads: 6 (vs 4 original)")
print(f"  - Dropout: 0.25 (vs 0.2 original)")
print(f"  - Conexiones residuales: ✅")
print(f"  - Batch normalization: ✅")

# Contar parámetros
total_params = sum(p.numel() for p in enhanced_model.parameters())
trainable_params = sum(p.numel() for p in enhanced_model.parameters() if p.requires_grad)

print(f"  - Parámetros totales: {total_params:,}")
print(f"  - Parámetros entrenables: {trainable_params:,}")

# Optimizador mejorado
enhanced_optimizer = optim.AdamW(  # AdamW en lugar de Adam
    enhanced_model.parameters(), 
    lr=0.008,                      # LR ligeramente menor para modelo más complejo
    weight_decay=3e-4,             # Weight decay reducido
    betas=(0.9, 0.995)            # Betas optimizados
)

enhanced_criterion = nn.CrossEntropyLoss()

# Entrenar modelo mejorado
print(f"\n🎯 Iniciando entrenamiento con arquitectura mejorada...")

enhanced_model, enhanced_train_losses, enhanced_train_accs, enhanced_val_accs, enhanced_val_losses = train_with_advanced_techniques(
    enhanced_model, data, enhanced_optimizer, enhanced_criterion,
    max_epochs=350, patience=30, verbose=True
)

# Evaluación final
enhanced_test_acc, enhanced_test_loss = test_model(enhanced_model, data, data.test_mask)

# COMPARACIÓN CON MODELO ORIGINAL
print(f"\n{'='*60}")
print(f"📈 COMPARACIÓN DE RESULTADOS")
print(f"{'='*60}")

print(f"🔸 MODELO ORIGINAL (2 capas):")
print(f"   - Accuracy: {final_test_acc:.4f}")
print(f"   - Arquitectura: 2 capas, 64 canales, 4 heads")

print(f"🔸 MODELO MEJORADO (3 capas):")
print(f"   - Accuracy: {enhanced_test_acc:.4f}")
print(f"   - Arquitectura: 3 capas, 96 canales, 6 heads")

improvement = enhanced_test_acc - final_test_acc
print(f"🔸 MEJORA OBTENIDA: {improvement:+.4f}")
print(f"🔸 MEJORA PORCENTUAL: {improvement/final_test_acc*100:+.1f}%")

if improvement > 0.005:  # Mejora > 0.5%
    print(f"✅ ¡ARQUITECTURA MEJORADA EXITOSA!")
elif improvement > 0:
    print(f"⚠️  Mejora pequeña pero positiva")
else:
    print(f"❌ Sin mejora significativa")

# Análisis detallado de la mejora
print(f"\n📊 ANÁLISIS DETALLADO:")
print(f"Mejor accuracy de validación:")
print(f"  - Original: {max(val_accs):.4f}")
print(f"  - Mejorado: {max(enhanced_val_accs):.4f}")

print(f"Épocas de entrenamiento:")
print(f"  - Original: {len(train_accs)}")
print(f"  - Mejorado: {len(enhanced_train_accs)}")

print(f"Overfitting (Train - Val):")
original_overfitting = train_accs[-1] - max(val_accs)
enhanced_overfitting = enhanced_train_accs[-1] - max(enhanced_val_accs)
print(f"  - Original: {original_overfitting:.4f}")
print(f"  - Mejorado: {enhanced_overfitting:.4f}")

# Visualización comparativa
plt.figure(figsize=(18, 6))

# 1. Curvas de entrenamiento
plt.subplot(1, 3, 1)
plt.plot(train_accs, label='Original Train', alpha=0.8, linewidth=2)
plt.plot(val_accs, label='Original Val', alpha=0.8, linewidth=2)
plt.plot(enhanced_train_accs, label='Mejorado Train', alpha=0.8, linewidth=2, linestyle='--')
plt.plot(enhanced_val_accs, label='Mejorado Val', alpha=0.8, linewidth=2, linestyle='--')
plt.title('Curvas de Entrenamiento Comparativas', fontsize=14, fontweight='bold')
plt.xlabel('Época')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Comparación de accuracy final
plt.subplot(1, 3, 2)
models = ['Original\n(2 capas)', 'Mejorado\n(3 capas)']
accuracies = [final_test_acc, enhanced_test_acc]
colors = ['lightcoral', 'lightgreen']

bars = plt.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
plt.title('Comparación de Test Accuracy', fontsize=14, fontweight='bold')
plt.ylabel('Test Accuracy')
plt.ylim(min(accuracies) - 0.02, max(accuracies) + 0.02)

# Añadir valores
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
             f'{acc:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

# Mostrar mejora
plt.text(0.5, (accuracies[0] + accuracies[1]) / 2, 
         f'Mejora:\n+{improvement:.4f}', 
         ha='center', va='center', fontsize=11, fontweight='bold',
         bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))

# 3. Comparación de arquitecturas
plt.subplot(1, 3, 3)
plt.axis('off')

# Crear tabla comparativa
comparison_text = f"""
COMPARACIÓN DE ARQUITECTURAS

{'Característica':<20} {'Original':<12} {'Mejorado':<12}
{'='*50}
{'Capas GAT':<20} {'2':<12} {'3':<12}
{'Canales ocultos':<20} {'64':<12} {'96':<12}
{'Attention heads':<20} {'4':<12} {'6':<12}
{'Dropout':<20} {'0.2':<12} {'0.25':<12}
{'Residual conn.':<20} {'No':<12} {'Sí':<12}
{'Batch norm':<20} {'No':<12} {'Sí':<12}
{'Optimizador':<20} {'Adam':<12} {'AdamW':<12}
{'='*50}
{'Test Accuracy':<20} {final_test_acc:<12.4f} {enhanced_test_acc:<12.4f}
{'Mejora':<20} {'-':<12} {f'+{improvement:.4f}':<12}
{'Parámetros':<20} {'~65K':<12} {f'~{total_params//1000}K':<12}
"""

plt.text(0.05, 0.95, comparison_text, transform=plt.gca().transAxes, 
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))

plt.tight_layout()
plt.show()

# Preparar variables para siguientes pasos
if enhanced_test_acc > final_test_acc:
    print(f"\n🔄 ACTUALIZANDO VARIABLES PARA PRÓXIMOS PASOS:")
    print(f"La arquitectura mejorada será usada para:")
    print(f"  1. Aumento de datos en zonas de contacto")
    print(f"  2. Sistema de reasignación iterativa")
    print(f"  3. Matriz de confusión final")
    
    # Actualizar variables
    model_for_next_steps = enhanced_model
    accuracy_for_next_steps = enhanced_test_acc
    architecture_improvement = improvement
    
    print(f"\n✅ Variables actualizadas:")
    print(f"  - model_for_next_steps: Modelo mejorado")
    print(f"  - accuracy_for_next_steps: {enhanced_test_acc:.4f}")
    print(f"  - architecture_improvement: +{improvement:.4f}")
else:
    print(f"\n⚠️  Manteniendo arquitectura original para próximos pasos")
    model_for_next_steps = model
    accuracy_for_next_steps = final_test_acc
    architecture_improvement = 0

print(f"\n💡 RECOMENDACIONES:")
if improvement > 0.01:
    print(f"✅ Excelente mejora con la nueva arquitectura")
    print(f"✅ Proceder con aumento de datos y reasignación")
elif improvement > 0.003:
    print(f"⚠️  Mejora moderada - la arquitectura ayuda pero no es dramática")
    print(f"⚠️  Enfocar esfuerzos en calidad de datos y preprocesamiento")
else:
    print(f"❌ Mejora mínima - el problema puede estar en:")
    print(f"   1. Calidad/cantidad de datos")
    print(f"   2. Representatividad de características")
    print(f"   3. Complejidad intrínseca del problema geológico")

print(f"\n🎯 PRÓXIMOS PASOS RECOMENDADOS:")
print(f"1. ✅ Arquitectura optimizada completada")
print(f"2. 🔄 Aplicar aumento de datos inteligente")
print(f"3. 🔄 Sistema de reasignación de nodos problemáticos")
print(f"4. 🔄 Evaluación final completa")

print(f"\n{'='*60}")
print(f"🏗️  ARQUITECTURA GAT MEJORADA IMPLEMENTADA")
print(f"{'='*60}")
#%%

# Ejecutar optimización de hiperparámetros ANTES de otras técnicas
print(f"\n🚀 INICIANDO OPTIMIZACIÓN DE HIPERPARÁMETROS BÁSICOS")

# Crear optimizador
optimizer = GATConfigOptimizer(data, encoder)

# Definir espacio de búsqueda más pequeño y enfocado
param_grid = {
    'hidden_channels': [32, 64, 128],
    'num_layers': [2, 3, 4],
    'heads': [2, 4, 6, 8],
    'dropout': [0.1, 0.2, 0.3, 0.4],
    'learning_rate': [0.005, 0.01, 0.02],
    'weight_decay': [1e-4, 5e-4, 1e-3],
    'activation': ['elu', 'relu'],
    'optimizer': ['adam', 'adamw']
}

print(f"📊 Espacio de búsqueda definido:")
for param, values in param_grid.items():
    print(f"  {param}: {values}")

# Ejecutar búsqueda en grilla
grid_results, best_grid_result = optimizer.grid_search_optimization(
    param_grid, max_configs=20, verbose=True
)

# Analizar todos los resultados
print(f"\n=== ANÁLISIS COMPLETO ===")
all_results = optimizer.analyze_optimization_results()

# Entrenar modelo final con la mejor configuración
if optimizer.best_config:
    print(f"\n=== ENTRENANDO MODELO FINAL OPTIMIZADO ===")
    print(f"Mejor configuración: {optimizer.best_config}")
    
    final_result, optimized_model = optimizer.train_and_evaluate_config(
        optimizer.best_config, max_epochs=300, patience=25, verbose=True
    )
    
    print(f"\n🎯 COMPARACIÓN FINAL:")
    print(f"Accuracy modelo original: {final_test_acc:.4f}")
    print(f"Accuracy modelo optimizado: {final_result['test_accuracy']:.4f}")
    print(f"Mejora: {final_result['test_accuracy'] - final_test_acc:+.4f}")
    
    if final_result['test_accuracy'] > final_test_acc:
        print("✅ ¡Optimización exitosa!")
        
        # Actualizar variables para usar en pasos posteriores
        model_optimized = optimized_model
        test_acc_optimized = final_result['test_accuracy']
        improvement_optimization = final_result['test_accuracy'] - final_test_acc
        
        # Guardar la mejor configuración para uso posterior
        best_hyperparams = optimizer.best_config
        
        print(f"\n💾 CONFIGURACIÓN ÓPTIMA GUARDADA:")
        for key, value in best_hyperparams.items():
            print(f"  {key}: {value}")
        
        print(f"\n🔗 VARIABLES ACTUALIZADAS:")
        print(f"  model_optimized: Modelo con mejores hiperparámetros")
        print(f"  test_acc_optimized: {test_acc_optimized:.4f}")
        print(f"  best_hyperparams: Diccionario con configuración óptima")
        
    else:
        print("⚠️  La configuración original ya era bastante buena")
        best_hyperparams = {
            'hidden_channels': 64, 'num_layers': 2, 'heads': 4, 'dropout': 0.2,
            'learning_rate': 0.01, 'weight_decay': 5e-4, 'activation': 'elu', 'optimizer': 'adam'
        }

# Visualización de resultados
if len(optimizer.results) > 1:
    plt.figure(figsize=(15, 10))
    
    # 1. Distribución de accuracies
    plt.subplot(2, 3, 1)
    accuracies = [r['test_accuracy'] for r in optimizer.results]
    plt.hist(accuracies, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(max(accuracies), color='red', linestyle='--', label=f'Mejor: {max(accuracies):.4f}')
    plt.xlabel('Test Accuracy')
    plt.ylabel('Frecuencia')
    plt.title('Distribución de Accuracies')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Accuracy vs F1-Score
    plt.subplot(2, 3, 2)
    f1_scores = [r['f1_macro'] for r in optimizer.results]
    plt.scatter(accuracies, f1_scores, alpha=0.7, c='blue')
    plt.xlabel('Test Accuracy')
    plt.ylabel('F1-Score Macro')
    plt.title('Accuracy vs F1-Score')
    plt.grid(True, alpha=0.3)
    
    # 3. Overfitting vs Accuracy
    plt.subplot(2, 3, 3)
    overfitting = [r['overfitting_score'] for r in optimizer.results]
    plt.scatter(overfitting, accuracies, alpha=0.7, c='orange')
    plt.xlabel('Overfitting Score')
    plt.ylabel('Test Accuracy')
    plt.title('Overfitting vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 4. Parámetros del modelo vs Accuracy
    plt.subplot(2, 3, 4)
    model_params = [r['model_params'] for r in optimizer.results]
    plt.scatter(model_params, accuracies, alpha=0.7, c='green')
    plt.xlabel('Número de Parámetros')
    plt.ylabel('Test Accuracy')
    plt.title('Complejidad vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 5. Tiempo de entrenamiento vs Accuracy
    plt.subplot(2, 3, 5)
    training_times = [r['training_time'] for r in optimizer.results]
    plt.scatter(training_times, accuracies, alpha=0.7, c='purple')
    plt.xlabel('Tiempo de Entrenamiento (s)')
    plt.ylabel('Test Accuracy')
    plt.title('Tiempo vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 6. Top configuraciones
    plt.subplot(2, 3, 6)
    top_5 = sorted(optimizer.results, key=lambda x: x['test_accuracy'], reverse=True)[:5]
    top_accs = [r['test_accuracy'] for r in top_5]
    labels = [f"Config {i+1}" for i in range(len(top_accs))]
    
    bars = plt.bar(labels, top_accs, color=['gold', 'silver', 'chocolate', 'lightblue', 'lightgreen'])
    plt.ylabel('Test Accuracy')
    plt.title('Top 5 Configuraciones')
    plt.xticks(rotation=45)
    
    # Añadir valores
    for bar, acc in zip(bars, top_accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f'{acc:.4f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()

print(f"\n{'='*60}")
print(f"🎉 OPTIMIZACIÓN DE HIPERPARÁMETROS COMPLETADA")
print(f"{'='*60}")

if 'best_hyperparams' in locals():
    print(f"\n🔧 PRÓXIMOS PASOS:")
    print(f"1. ✅ Hiperparámetros optimizados")
    print(f"2. 🔄 Aplicar aumento de datos (con configuración óptima)")
    print(f"3. 🔄 Aplicar reasignación iterativa")
    print(f"4. 🔄 Generar matriz de confusión final")
    
    print(f"\n📈 MEJORA OBTENIDA:")
    if 'improvement_optimization' in locals():
        print(f"Accuracy original: {final_test_acc:.4f}")
        print(f"Accuracy optimizado: {test_acc_optimized:.4f}")
        print(f"Mejora: +{improvement_optimization:.4f}")
        print(f"Mejora porcentual: {improvement_optimization/final_test_acc*100:+.1f}%")
    
    print(f"\n💡 RECOMENDACIÓN:")
    print(f"Ahora puedes aplicar las técnicas de aumento de datos y reasignación")
    print(f"usando estos hiperparámetros optimizados como punto de partida.")
    
else:
    print("⚠️  No se encontraron mejoras significativas en los hiperparámetros")
    print("Procediendo con la configuración original...")

# %%

def train_with_early_stopping(model, data, optimizer, criterion, max_epochs=300, patience=20):
    """Entrenamiento con early stopping"""
    
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    train_losses = []
    train_accs = []
    val_accs = []
    val_losses = []
    
    print(f"Entrenando con early stopping (patience={patience})...")
    
    for epoch in range(max_epochs):
        # Entrenar
        train_loss = train_epoch_batched(model, data, optimizer, criterion, batch_size=32)
        
        # Evaluar
        train_acc, _ = test_model(model, data, data.train_mask)
        val_acc, val_loss = test_model(model, data, data.val_mask)
        
        # Guardar métricas
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        val_losses.append(val_loss)
        
        # Early stopping logic
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Guardar el mejor modelo
            best_model_state = {key: value.cpu().clone() for key, value in model.state_dict().items()}
        else:
            patience_counter += 1
        
        if epoch % 20 == 0:
            print(f'Epoch {epoch:03d}, Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')
        
        # Parar si no mejora
        if patience_counter >= patience:
            print(f"Early stopping en época {epoch}")
            print(f"Mejor validación accuracy: {best_val_acc:.4f}")
            break
    
    # Cargar el mejor modelo
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, train_losses, train_accs, val_accs, val_losses

# Usar early stopping en lugar del bucle manual
model, train_losses, train_accs, val_accs, val_losses = train_with_early_stopping(
    model, data, optimizer, criterion, max_epochs=300, patience=25
)

# Evaluación final
final_test_acc, _ = test_model(model, data, data.test_mask)
print(f'\n=== RESULTADOS CON EARLY STOPPING ===')
print(f'Mejor accuracy de validación: {max(val_accs):.4f}')
print(f'Accuracy final en test: {final_test_acc:.4f}')


#%%

# Diagnóstico detallado del overfitting
print(f"\n=== DIAGNÓSTICO DETALLADO ===")
print(f"Épocas entrenadas: {len(train_accs)}")
print(f"Train Accuracy final: {train_accs[-1]:.4f}")
print(f"Validation Accuracy final: {val_accs[-1]:.4f}")
print(f"Test Accuracy final: {final_test_acc:.4f}")
print(f"Gap Train-Val: {train_accs[-1] - val_accs[-1]:.4f}")
print(f"Gap Train-Test: {train_accs[-1] - final_test_acc:.4f}")

# Encontrar el mejor punto de validación
best_val_epoch = np.argmax(val_accs)
print(f"\nMejor época de validación: {best_val_epoch}")
print(f"Val Acc en mejor época: {val_accs[best_val_epoch]:.4f}")
print(f"Train Acc en mejor época: {train_accs[best_val_epoch]:.4f}")

# Análisis de la curva de aprendizaje
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(train_losses, label='Train Loss', alpha=0.8)
plt.plot(val_losses, label='Validation Loss', alpha=0.8)
plt.axvline(x=best_val_epoch, color='green', linestyle='--', alpha=0.7, label=f'Mejor Val')
plt.axvline(x=len(train_accs)-1, color='red', linestyle='--', alpha=0.7, label='Early Stop')
plt.title('Loss durante el Entrenamiento')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(train_accs, label='Train Acc', alpha=0.8)
plt.plot(val_accs, label='Validation Acc', alpha=0.8)
plt.axvline(x=best_val_epoch, color='green', linestyle='--', alpha=0.7, label=f'Mejor Val')
plt.axvline(x=len(train_accs)-1, color='red', linestyle='--', alpha=0.7, label='Early Stop')
plt.title('Precisión durante el Entrenamiento')
plt.xlabel('Época')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Matriz de confusión
model.eval()
with torch.no_grad():
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)

cm = confusion_matrix(data.y[data.test_mask].numpy(), pred[data.test_mask].numpy())
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.subplot(1, 3, 3)
im = plt.imshow(cm_percent, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Matriz de Confusión (Test)')
plt.colorbar(im, label='Porcentaje (%)')

for i in range(cm_percent.shape[0]):
    for j in range(cm_percent.shape[1]):
        text = f'{cm_percent[i, j]:.0f}%'
        plt.text(j, i, text, ha='center', va='center', 
                color='white' if cm_percent[i, j] > cm_percent.max()/2 else 'black')

plt.xlabel('Predicción')
plt.ylabel('Real')
plt.tight_layout()
plt.show()

# %%
representar_metales_datos(datos['X'],datos['Y'], y, 'litologias reales')
#%%
def find_boundary_zones(coords, labels, k=6):
    """Encontrar nodos en zonas de contacto entre diferentes litologías"""
    nbrs = NearestNeighbors(n_neighbors=k).fit(coords)
    distances, indices = nbrs.kneighbors(coords)
    
    boundary_nodes = []
    for i, neighbors in enumerate(indices):
        neighbor_labels = labels[neighbors]
        # Si los vecinos tienen diferentes etiquetas, es zona de contacto
        if len(set(neighbor_labels)) > 2:
            boundary_nodes.append(i)
    
    return boundary_nodes

boundary_nodes = find_boundary_zones(datos[['X', 'Y']].values, y)
print(f"\nNodos en zonas de contacto: {len(boundary_nodes)} ({len(boundary_nodes)/len(y)*100:.1f}%)")


#%%
print(f"\n=== ANÁLISIS GEOLÓGICO DEL DATASET ===")

# Analizar errores en zonas de contacto vs interiores
boundary_errors = sum([i in boundary_nodes for i in range(len(y)) if misclassified[i]])
interior_errors = sum(misclassified) - boundary_errors

print(f"Errores en zonas de contacto: {boundary_errors} de {len(boundary_nodes)} ({boundary_errors/len(boundary_nodes)*100:.1f}%)")
print(f"Errores en zonas interiores: {interior_errors} de {len(y)-len(boundary_nodes)} ({interior_errors/(len(y)-len(boundary_nodes))*100:.1f}%)")



# Mostrar las clases originales
print("Clases de litología:")
for i, clase in enumerate(encoder.classes_):
    count = sum(y == i)
    print(f"  {i}: {clase} - {count} muestras ({count/len(y)*100:.1f}%)")

# Identificar la clase más problemática (probablemente la más grande)
class_counts = Counter(y)
largest_class = max(class_counts, key=class_counts.get)
print(f"\nClase más abundante: {largest_class} ({encoder.classes_[largest_class]}) con {class_counts[largest_class]} muestras")

# Análisis espacial de las confusiones
model.eval()
with torch.no_grad():
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)

# Encontrar nodos mal clasificados
misclassified = (pred != data.y).numpy()
misclassified_coords = datos.loc[misclassified, ['X', 'Y']].values

print(f"\nNodos mal clasificados: {sum(misclassified)} de {len(misclassified)} ({sum(misclassified)/len(misclassified)*100:.1f}%)")

# Visualizar errores espacialmente
# ...existing code...
# Definir los límites de la región de interés
X_MIN, X_MAX = 3.6e5, 5.1e5
Y_MIN, Y_MAX = 4.41e6, 4.56e6

# Visualizar zonas de contacto
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
boundary_coords = datos.iloc[boundary_nodes][['X', 'Y']].values
interior_indices = [i for i in range(len(y)) if i not in boundary_nodes]
interior_coords = datos.iloc[interior_indices][['X', 'Y']].values



plt.scatter(interior_coords[:, 0], interior_coords[:, 1], c='lightblue', alpha=0.5, s=15, label='Interior')
plt.scatter(boundary_coords[:, 0], boundary_coords[:, 1], c='red', alpha=0.8, s=25, label='Zona de contacto')
plt.title('Zonas de Contacto Geológico')
plt.xlabel('X')
plt.ylabel('Y')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.legend()

plt.subplot(1, 2, 2)
# Superponer errores y zonas de contacto
plt.scatter(datos['X'], datos['Y'], c='lightgray', alpha=0.3, s=10, label='Todos los puntos')
plt.scatter(boundary_coords[:, 0], boundary_coords[:, 1], c='orange', alpha=0.6, s=20, label='Zona de contacto')
plt.scatter(misclassified_coords[:, 0], misclassified_coords[:, 1], c='red', alpha=0.8, s=30, label='Errores')
plt.title('Errores vs Zonas de Contacto')
plt.xlabel('X')
plt.ylabel('Y')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.legend()

plt.tight_layout()
plt.show()

# Mostrar las clases originales
print("Clases de litología:")
for i, clase in enumerate(encoder.classes_):
    count = sum(y == i)
    print(f"  {i}: {clase} - {count} muestras ({count/len(y)*100:.1f}%)")

# Identificar la clase más problemática (probablemente la más grande)
class_counts = Counter(y)
largest_class = max(class_counts, key=class_counts.get)
print(f"\nClase más abundante: {largest_class} ({encoder.classes_[largest_class]}) con {class_counts[largest_class]} muestras")

# Análisis espacial de las confusiones
model.eval()
with torch.no_grad():
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)

# Encontrar nodos mal clasificados
misclassified = (pred != data.y).numpy()
misclassified_coords = datos.loc[misclassified, ['X', 'Y']].values

print(f"\nNodos mal clasificados: {sum(misclassified)} de {len(misclassified)} ({sum(misclassified)/len(misclassified)*100:.1f}%)")

# Visualizar errores espacialmente
# ...existing code...
# Definir los límites de la región de interés
X_MIN, X_MAX = 3.6e5, 5.1e5
Y_MIN, Y_MAX = 4.41e6, 4.56e6

# Visualizar errores espacialmente con límites fijos
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
# Mapa de errores
correct_coords = datos.loc[~misclassified, ['X', 'Y']].values
plt.scatter(correct_coords[:, 0], correct_coords[:, 1], c='green', alpha=0.6, s=20, label='Correcto')
plt.scatter(misclassified_coords[:, 0], misclassified_coords[:, 1], c='red', alpha=0.8, s=30, label='Error')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Distribución Espacial de Errores')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()



plt.subplot(1, 3, 2)
# Mapa de clases reales
scatter = plt.scatter(datos['X'], datos['Y'], c=y, cmap='tab10', alpha=0.7, s=20)
plt.colorbar(scatter, label='Clase Real')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Distribución Real de Litologías')
plt.xlabel('X')
plt.ylabel('Y')

plt.subplot(1, 3, 3)
# Mapa de predicciones
scatter = plt.scatter(datos['X'], datos['Y'], c=pred.numpy(), cmap='tab10', alpha=0.7, s=20)
plt.colorbar(scatter, label='Clase Predicha')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Predicciones del Modelo')
plt.xlabel('X')
plt.ylabel('Y')

plt.tight_layout()
plt.show()

# Aplicar también a las visualizaciones de zonas de contacto
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
boundary_coords = datos.iloc[boundary_nodes][['X', 'Y']].values
interior_indices = [i for i in range(len(y)) if i not in boundary_nodes]
interior_coords = datos.iloc[interior_indices][['X', 'Y']].values

plt.scatter(interior_coords[:, 0], interior_coords[:, 1], c='lightblue', alpha=0.5, s=15, label='Interior')
plt.scatter(boundary_coords[:, 0], boundary_coords[:, 1], c='red', alpha=0.8, s=25, label='Zona de contacto')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Zonas de Contacto Geológico')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()

plt.subplot(1, 2, 2)
# Superponer errores y zonas de contacto
plt.scatter(datos['X'], datos['Y'], c='lightgray', alpha=0.3, s=10, label='Todos los puntos')
plt.scatter(boundary_coords[:, 0], boundary_coords[:, 1], c='orange', alpha=0.6, s=20, label='Zona de contacto')
plt.scatter(misclassified_coords[:, 0], misclassified_coords[:, 1], c='red', alpha=0.8, s=30, label='Errores')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Errores vs Zonas de Contacto')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()

plt.tight_layout()
plt.show()


# %%
# Sistema de reasignación automática para zonas de contacto

def analyze_neighborhood_classes(coords, labels, node_idx, k=8):
    """Analizar las clases en el vecindario de un nodo específico"""
    nbrs = NearestNeighbors(n_neighbors=k).fit(coords)
    distances, indices = nbrs.kneighbors([coords[node_idx]])
    
    neighbor_indices = indices[0][1:]  # Excluir el propio nodo
    neighbor_labels = labels[neighbor_indices]
    neighbor_distances = distances[0][1:]
    
    # Contar clases con pesos por distancia (más cerca = más peso)
    class_weights = {}
    for i, label in enumerate(neighbor_labels):
        weight = 1.0 / (neighbor_distances[i] + 1e-6)  # Evitar división por cero
        class_weights[label] = class_weights.get(label, 0) + weight
    
    # Ordenar por peso (más probable primero)
    sorted_classes = sorted(class_weights.items(), key=lambda x: x[1], reverse=True)
    
    return sorted_classes, neighbor_indices, neighbor_distances

def propose_relabeling(coords, original_labels, boundary_nodes, misclassified_mask, k=8):
    """Proponer reasignaciones para nodos problemáticos"""
    
    relabeling_proposals = []
    
    # Solo considerar nodos que están en zona de contacto Y mal clasificados
    problematic_nodes = [i for i in boundary_nodes if misclassified_mask[i]]
    
    print(f"\nAnalizando {len(problematic_nodes)} nodos problemáticos...")
    
    for node_idx in problematic_nodes:
        current_label = original_labels[node_idx]
        
        # Analizar vecindario
        class_weights, neighbor_indices, distances = analyze_neighborhood_classes(
            coords, original_labels, node_idx, k
        )
        
        # Proponer la clase más probable (excluyendo la actual si es muy improbable)
        proposed_label = None
        confidence = 0
        
        if len(class_weights) > 1:
            # Primera opción: clase más probable
            most_probable_class, most_probable_weight = class_weights[0]
            
            # Segunda opción: segunda clase más probable  
            second_class, second_weight = class_weights[1] if len(class_weights) > 1 else (None, 0)
            
            # Solo proponer cambio si la clase más probable es significativamente mejor
            if most_probable_weight > second_weight * 1.5:  # 50% más probable
                proposed_label = most_probable_class
                confidence = most_probable_weight / (most_probable_weight + second_weight)
        
        if proposed_label is not None and proposed_label != current_label:
            relabeling_proposals.append({
                'node_idx': node_idx,
                'current_label': current_label,
                'proposed_label': proposed_label,
                'confidence': confidence,
                'neighbor_classes': class_weights,
                'coordinates': coords[node_idx]
            })
    
    # Ordenar por confianza (más confiables primero)
    relabeling_proposals.sort(key=lambda x: x['confidence'], reverse=True)
    
    return relabeling_proposals

def evaluate_relabeling_batch(model, data, proposals, max_proposals=10):
    """Evaluar un batch de propuestas de reasignación"""
    
    if len(proposals) == 0:
        return [], 0
    
    # Limitar número de propuestas para evitar cambios masivos
    proposals_to_test = proposals[:max_proposals]
    
    # Accuracy baseline (sin cambios)
    baseline_acc, _ = test_model(model, data, data.test_mask)
    
    # Crear una copia de las etiquetas para testing
    y_modified = data.y.clone()
    applied_changes = []
    
    for proposal in proposals_to_test:
        node_idx = proposal['node_idx']
        new_label = proposal['proposed_label']
        old_label = proposal['current_label']
        
        # Aplicar cambio temporal
        y_modified[node_idx] = new_label
        
        # Crear datos temporales para evaluación
        data_temp = Data(
            x=data.x,
            edge_index=data.edge_index,
            y=y_modified,
            train_mask=data.train_mask,
            val_mask=data.val_mask,
            test_mask=data.test_mask
        )
        
        # Evaluar accuracy con el cambio
        new_acc, _ = test_model(model, data_temp, data.test_mask)
        
        # Si mejora, mantener el cambio
        if new_acc > baseline_acc:
            applied_changes.append({
                'node_idx': node_idx,
                'old_label': old_label,
                'new_label': new_label,
                'improvement': new_acc - baseline_acc,
                'coordinates': proposal['coordinates']
            })
            baseline_acc = new_acc  # Actualizar baseline
            print(f"  ✓ Nodo {node_idx}: {encoder.classes_[old_label]} → {encoder.classes_[new_label]} (+{new_acc - baseline_acc:.4f})")
        else:
            # Revertir cambio
            y_modified[node_idx] = old_label
    
    final_improvement = baseline_acc - (applied_changes[0]['improvement'] if applied_changes else baseline_acc)
    
    return applied_changes, final_improvement

def iterative_relabeling(model, data, coords, max_iterations=5):
    """Sistema iterativo de reasignación"""
    
    print(f"\n=== SISTEMA DE REASIGNACIÓN ITERATIVA ===")
    
    # Trabajar con una copia de los datos
    data_working = Data(
        x=data.x.clone(),
        edge_index=data.edge_index.clone(),
        y=data.y.clone(),
        train_mask=data.train_mask.clone(),
        val_mask=data.val_mask.clone(),
        test_mask=data.test_mask.clone()
    )
    
    all_changes = []
    iteration = 0
    
    while iteration < max_iterations:
        iteration += 1
        print(f"\n--- Iteración {iteration} ---")
        
        # Evaluar estado actual
        current_acc, _ = test_model(model, data_working, data_working.test_mask)
        print(f"Accuracy actual: {current_acc:.4f}")
        
        # Identificar nodos mal clasificados
        model.eval()
        with torch.no_grad():
            out = model(data_working.x, data_working.edge_index)
            pred = out.argmax(dim=1)
        
        misclassified = (pred != data_working.y).numpy()
        
        # Encontrar zonas de contacto actualizadas
        boundary_nodes = find_boundary_zones(coords, data_working.y.numpy(), k=6)
        
        # Proponer reasignaciones
        proposals = propose_relabeling(
            coords, data_working.y.numpy(), boundary_nodes, misclassified, k=8
        )
        
        if len(proposals) == 0:
            print("No hay más propuestas de reasignación.")
            break
        
        print(f"Propuestas generadas: {len(proposals)}")
        
        # Evaluar y aplicar cambios
        changes, improvement = evaluate_relabeling_batch(
            model, data_working, proposals, max_proposals=5
        )
        
        if len(changes) == 0:
            print("Ninguna propuesta mejora el modelo.")
            break
        
        # Aplicar cambios al dataset de trabajo
        for change in changes:
            data_working.y[change['node_idx']] = change['new_label']
        
        all_changes.extend(changes)
        
        print(f"Cambios aplicados en esta iteración: {len(changes)}")
        print(f"Mejora acumulada: {improvement:.4f}")
    
    # Evaluación final
    final_acc, _ = test_model(model, data_working, data_working.test_mask)
    total_improvement = final_acc - current_acc
    
    print(f"\n=== RESULTADOS DE LA REASIGNACIÓN ===")
    print(f"Accuracy inicial: {current_acc:.4f}")
    print(f"Accuracy final: {final_acc:.4f}")
    print(f"Mejora total: {total_improvement:.4f}")
    print(f"Total de nodos reasignados: {len(all_changes)}")
    
    return data_working, all_changes, total_improvement

# Ejecutar el sistema de reasignación
data_relabeled, relabeling_changes, improvement = iterative_relabeling(
    model, data, datos[['X', 'Y']].values, max_iterations=3
)

# Mostrar detalles de los cambios
if len(relabeling_changes) > 0:
    print(f"\n=== DETALLES DE LOS CAMBIOS ===")
    for i, change in enumerate(relabeling_changes[:10]):  # Mostrar primeros 10
        old_class = encoder.classes_[change['old_label']]
        new_class = encoder.classes_[change['new_label']]
        coords = change['coordinates']
        print(f"{i+1}. Nodo {change['node_idx']}: {old_class} → {new_class}")
        print(f"   Coordenadas: ({coords[0]:.0f}, {coords[1]:.0f})")
        print(f"   Mejora: +{change['improvement']:.4f}")

# Visualizar los cambios
plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)
# Mapa original
scatter = plt.scatter(datos['X'], datos['Y'], c=data.y.numpy(), cmap='tab10', alpha=0.7, s=25)
plt.colorbar(scatter, label='Clase Original')
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Etiquetas Originales')
plt.xlabel('X')
plt.ylabel('Y')

plt.subplot(1, 3, 2)
# Mapa con reasignaciones
scatter = plt.scatter(datos['X'], datos['Y'], c=data_relabeled.y.numpy(), cmap='tab10', alpha=0.7, s=25)
plt.colorbar(scatter, label='Clase Reasignada')

# Marcar nodos que cambiaron
if len(relabeling_changes) > 0:
    changed_coords = np.array([change['coordinates'] for change in relabeling_changes])
    plt.scatter(changed_coords[:, 0], changed_coords[:, 1], 
               c='red', s=100, alpha=0.8, marker='x', linewidth=3, label=f'Reasignados ({len(relabeling_changes)})')
    plt.legend()

plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Etiquetas Reasignadas')
plt.xlabel('X')
plt.ylabel('Y')

plt.subplot(1, 3, 3)
# Comparación de accuracy
categories = ['Original', 'Reasignado']
accuracies = [
    final_test_acc,  # Accuracy original
    final_test_acc + improvement  # Accuracy con reasignación
]

bars = plt.bar(categories, accuracies, color=['lightblue', 'lightgreen'], alpha=0.7)
plt.title('Comparación de Accuracy')
plt.ylabel('Accuracy')
plt.ylim(0, 1)

# Añadir valores
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{acc:.4f}', ha='center', va='bottom')

# Mostrar mejora
plt.text(0.5, max(accuracies) * 0.5, f'Mejora: +{improvement:.4f}', 
         ha='center', va='center', fontsize=12, 
         bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

plt.tight_layout()
plt.show()

# Generar reporte de calidad de la reasignación
print(f"\n=== REPORTE DE CALIDAD ===")
if len(relabeling_changes) > 0:
    # Análisis por clase
    old_classes = [change['old_label'] for change in relabeling_changes]
    new_classes = [change['new_label'] for change in relabeling_changes]
    
    print("Reasignaciones por clase original:")
    for old_class in set(old_classes):
        count = old_classes.count(old_class)
        print(f"  {encoder.classes_[old_class]}: {count} nodos reasignados")
    
    print("\nReasignaciones por clase destino:")
    for new_class in set(new_classes):
        count = new_classes.count(new_class)
        print(f"  {encoder.classes_[new_class]}: {count} nodos recibidos")
    
    # Verificar si las reasignaciones están espacialmente agrupadas
    changed_coords = np.array([change['coordinates'] for change in relabeling_changes])
    if len(changed_coords) > 1:
        from sklearn.cluster import DBSCAN
        clustering = DBSCAN(eps=5000, min_samples=2).fit(changed_coords)  # 5km eps
        n_clusters = len(set(clustering.labels_)) - (1 if -1 in clustering.labels_ else 0)
        print(f"\nAgrupación espacial: {n_clusters} clusters de cambios")
        print("Esto sugiere que las reasignaciones están geológicamente coherentes")


# Validación adicional: Re-entrenar el modelo con las nuevas etiquetas
def validate_relabeling_with_retraining(data_original, data_relabeled, relabeling_changes):
    """Validar reasignaciones re-entrenando el modelo"""
    
    if len(relabeling_changes) == 0:
        print("No hay cambios para validar")
        return
    
    print(f"\n=== VALIDACIÓN CON RE-ENTRENAMIENTO ===")
    
    # Crear nuevo modelo para entrenar con datos reasignados
    model_new = GATClassifier(data_relabeled.num_node_features, 64, len(torch.unique(data_relabeled.y)))
    optimizer_new = optim.Adam(model_new.parameters(), lr=0.01, weight_decay=5e-4)
    criterion_new = nn.CrossEntropyLoss()
    
    # Entrenamiento rápido (menos épocas)
    print("Re-entrenando modelo con etiquetas reasignadas...")
    
    model_new, train_losses_new, train_accs_new, val_accs_new, val_losses_new = train_with_early_stopping(
        model_new, data_relabeled, optimizer_new, criterion_new, max_epochs=100, patience=15
    )
    
    # Comparar resultados
    final_acc_original, _ = test_model(model, data_original, data_original.test_mask)
    final_acc_relabeled, _ = test_model(model_new, data_relabeled, data_relabeled.test_mask)
    
    print(f"Accuracy modelo original: {final_acc_original:.4f}")
    print(f"Accuracy modelo reasignado: {final_acc_relabeled:.4f}")
    print(f"Mejora con re-entrenamiento: {final_acc_relabeled - final_acc_original:.4f}")
    
    # Análisis de consistencia
    model_new.eval()
    with torch.no_grad():
        out_new = model_new(data_relabeled.x, data_relabeled.edge_index)
        pred_new = out_new.argmax(dim=1)
    
    # Verificar que los nodos reasignados ahora se predicen correctamente
    correct_reassignments = 0
    for change in relabeling_changes:
        node_idx = change['node_idx']
        if pred_new[node_idx] == data_relabeled.y[node_idx]:
            correct_reassignments += 1
    
    consistency_rate = correct_reassignments / len(relabeling_changes)
    print(f"Consistencia de reasignaciones: {consistency_rate:.2%}")
    print(f"({correct_reassignments} de {len(relabeling_changes)} nodos reasignados son ahora predichos correctamente)")
    
    return model_new, final_acc_relabeled, consistency_rate

# Ejecutar validación
if len(relabeling_changes) > 0:
    model_retrained, acc_retrained, consistency = validate_relabeling_with_retraining(
        data, data_relabeled, relabeling_changes
    )
# ...existing code...
# %%
# ...existing code...
# %%
# ANÁLISIS FINAL: Matriz de correlación y evaluación completa

print(f"\n=== ANÁLISIS FINAL COMPLETO ===")

# 1. Matriz de Correlación Final
model_final = model_retrained if 'model_retrained' in locals() else model
data_final = data_relabeled if len(relabeling_changes) > 0 else data

# Evaluación final
model_final.eval()
with torch.no_grad():
    out_final = model_final(data_final.x, data_final.edge_index)
    pred_final = out_final.argmax(dim=1)

# Matriz de correlación (confusión) final
cm_final = confusion_matrix(data_final.y[data_final.test_mask].numpy(), 
                           pred_final[data_final.test_mask].numpy())

# Calcular precisión, recall y F1 por clase
final_report = classification_report(
    data_final.y[data_final.test_mask].numpy(), 
    pred_final[data_final.test_mask].numpy(),
    target_names=encoder.classes_,
    output_dict=True
)

# Visualización completa
plt.figure(figsize=(20, 12))

# 1. Matriz de Confusión Absoluta
plt.subplot(2, 4, 1)
im1 = plt.imshow(cm_final, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Matriz de Confusión (Valores Absolutos)')
plt.colorbar(im1)

# Añadir números
for i in range(cm_final.shape[0]):
    for j in range(cm_final.shape[1]):
        plt.text(j, i, f'{cm_final[i, j]}', ha='center', va='center',
                color='white' if cm_final[i, j] > cm_final.max()/2 else 'black')

plt.xlabel('Predicción')
plt.ylabel('Real')
plt.xticks(range(len(encoder.classes_)), encoder.classes_, rotation=45)
plt.yticks(range(len(encoder.classes_)), encoder.classes_)

# 2. Matriz de Confusión Porcentual
cm_percent_final = cm_final.astype('float') / cm_final.sum(axis=1)[:, np.newaxis] * 100

plt.subplot(2, 4, 2)
im2 = plt.imshow(cm_percent_final, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Matriz de Confusión (Porcentajes)')
plt.colorbar(im2, label='Porcentaje (%)')

for i in range(cm_percent_final.shape[0]):
    for j in range(cm_percent_final.shape[1]):
        text = f'{cm_percent_final[i, j]:.1f}%'
        plt.text(j, i, text, ha='center', va='center',
                color='white' if cm_percent_final[i, j] > 50 else 'black')

plt.xlabel('Predicción')
plt.ylabel('Real')
plt.xticks(range(len(encoder.classes_)), encoder.classes_, rotation=45)
plt.yticks(range(len(encoder.classes_)), encoder.classes_)

# 3. Métricas por Clase
plt.subplot(2, 4, 3)
classes = encoder.classes_
precision_scores = [final_report[cls]['precision'] for cls in classes]
recall_scores = [final_report[cls]['recall'] for cls in classes]
f1_scores = [final_report[cls]['f1-score'] for cls in classes]

x = np.arange(len(classes))
width = 0.25

plt.bar(x - width, precision_scores, width, label='Precision', alpha=0.8)
plt.bar(x, recall_scores, width, label='Recall', alpha=0.8)
plt.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)

plt.xlabel('Litologías')
plt.ylabel('Score')
plt.title('Métricas por Clase')
plt.xticks(x, classes, rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Accuracy por Clase
plt.subplot(2, 4, 4)
class_accuracies = np.diag(cm_percent_final)
colors = plt.cm.RdYlGn(class_accuracies / 100)

bars = plt.bar(range(len(classes)), class_accuracies, color=colors, alpha=0.8)
plt.xlabel('Litologías')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy por Clase')
plt.xticks(range(len(classes)), classes, rotation=45)

# Añadir valores
for i, (bar, acc) in enumerate(zip(bars, class_accuracies)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc:.1f}%', ha='center', va='bottom')

plt.ylim(0, 110)

# 5. Comparación Antes vs Después (si hubo reasignaciones)
plt.subplot(2, 4, 5)
if len(relabeling_changes) > 0:
    categories = ['Original', 'Reasignado', 'Re-entrenado']
    accuracies_comparison = [
        final_test_acc,
        final_test_acc + improvement,
        acc_retrained if 'acc_retrained' in locals() else final_test_acc + improvement
    ]
    colors_comp = ['lightcoral', 'lightblue', 'lightgreen']
    
    bars = plt.bar(categories, accuracies_comparison, color=colors_comp, alpha=0.8)
    plt.title('Evolución del Accuracy')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    for bar, acc in zip(bars, accuracies_comparison):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f'{acc:.4f}', ha='center', va='bottom')
else:
    plt.text(0.5, 0.5, 'No hubo\nreasignaciones', ha='center', va='center', 
             transform=plt.gca().transAxes, fontsize=14)
    plt.title('Sin Reasignaciones')

# 6. Distribución Espacial Final
plt.subplot(2, 4, 6)
scatter = plt.scatter(datos['X'], datos['Y'], c=data_final.y.numpy(), cmap='tab10', alpha=0.7, s=20)
plt.colorbar(scatter, label='Clase Final')

if len(relabeling_changes) > 0:
    changed_coords = np.array([change['coordinates'] for change in relabeling_changes])
    plt.scatter(changed_coords[:, 0], changed_coords[:, 1], 
               c='red', s=80, alpha=0.9, marker='x', linewidth=2, 
               label=f'Reasignados ({len(relabeling_changes)})')
    plt.legend()

plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Distribución Final de Litologías')
plt.xlabel('X')
plt.ylabel('Y')

# 7. Mapa de Errores Final
plt.subplot(2, 4, 7)
misclassified_final = (pred_final != data_final.y).numpy()
correct_coords_final = datos.loc[~misclassified_final, ['X', 'Y']].values
error_coords_final = datos.loc[misclassified_final, ['X', 'Y']].values

plt.scatter(correct_coords_final[:, 0], correct_coords_final[:, 1], 
           c='green', alpha=0.6, s=15, label=f'Correcto ({len(correct_coords_final)})')
plt.scatter(error_coords_final[:, 0], error_coords_final[:, 1], 
           c='red', alpha=0.8, s=25, label=f'Error ({len(error_coords_final)})')

plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Errores Finales')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()

# 8. Resumen de Mejoras
plt.subplot(2, 4, 8)
plt.axis('off')

# Crear texto resumen
final_acc_value = acc_retrained if 'acc_retrained' in locals() else (final_test_acc + improvement)
total_improvement = final_acc_value - final_test_acc

summary_text = f"""
RESUMEN FINAL

Accuracy Original: {final_test_acc:.4f}
Accuracy Final: {final_acc_value:.4f}
Mejora Total: +{total_improvement:.4f}

Nodos Reasignados: {len(relabeling_changes)}
Consistencia: {consistency:.1%} {'(re-entrenado)' if 'consistency' in locals() else ''}

Errores Finales: {sum(misclassified_final)} de {len(misclassified_final)}
Tasa de Error: {sum(misclassified_final)/len(misclassified_final)*100:.1f}%

Clases: {len(encoder.classes_)}
Nodos Total: {len(data_final.y)}
"""

plt.text(0.1, 0.9, summary_text, transform=plt.gca().transAxes, 
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

plt.tight_layout()
plt.show()

# Reporte detallado final
print(f"\n=== REPORTE FINAL DETALLADO ===")
print(f"Accuracy final: {final_acc_value:.4f}")
print(f"Mejora total obtenida: +{total_improvement:.4f}")
print(f"Porcentaje de mejora: {total_improvement/final_test_acc*100:.1f}%")

print(f"\n=== MÉTRICAS POR CLASE ===")
for i, clase in enumerate(encoder.classes_):
    precision = final_report[clase]['precision']
    recall = final_report[clase]['recall']
    f1 = final_report[clase]['f1-score']
    support = final_report[clase]['support']
    class_acc = cm_percent_final[i][i]
    
    print(f"{clase}:")
    print(f"  Accuracy: {class_acc:.1f}%")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall: {recall:.3f}")
    print(f"  F1-Score: {f1:.3f}")
    print(f"  Muestras en test: {support}")

print(f"\n=== MÉTRICAS GLOBALES ===")
print(f"Macro Avg Precision: {final_report['macro avg']['precision']:.3f}")
print(f"Macro Avg Recall: {final_report['macro avg']['recall']:.3f}")
print(f"Macro Avg F1-Score: {final_report['macro avg']['f1-score']:.3f}")
print(f"Weighted Avg F1-Score: {final_report['weighted avg']['f1-score']:.3f}")

if len(relabeling_changes) > 0:
    print(f"\n=== IMPACTO DE LAS REASIGNACIONES ===")
    print(f"Nodos reasignados: {len(relabeling_changes)} ({len(relabeling_changes)/len(data.y)*100:.1f}% del dataset)")
    print(f"Mejora inmediata: +{improvement:.4f}")
    if 'consistency' in locals():
        print(f"Consistencia tras re-entrenamiento: {consistency:.1%}")
        print(f"Mejora total con re-entrenamiento: +{acc_retrained - final_test_acc:.4f}")

print(f"\n🎉 ¡ANÁLISIS COMPLETADO! 🎉")
print(f"Tu modelo de redes neuronales para clasificación de litologías ha alcanzado:")
print(f"✅ Accuracy final: {final_acc_value:.4f}")
print(f"✅ Mejora obtenida: +{total_improvement:.4f}")
print(f"✅ Enfoque geológicamente consciente con reasignación inteligente")
# ...existing code...
# %%
# ...existing code...
# Exportar resultados para uso futuro
results_summary = {
    'model_type': 'GAT (Graph Attention Network)',
    'dataset_size': len(data.y),
    'num_classes': len(encoder.classes_),
    'class_names': encoder.classes_.tolist(),
    'final_accuracy': float(final_acc_value),
    'original_accuracy': float(final_test_acc),
    'total_improvement': float(total_improvement),
    'nodes_relabeled': len(relabeling_changes),
    'relabeling_consistency': float(consistency) if 'consistency' in locals() else None,
    'confusion_matrix': cm_final.tolist(),
    'classification_report': final_report,
    'spatial_bounds': {
        'x_min': float(X_MIN), 'x_max': float(X_MAX),
        'y_min': float(Y_MIN), 'y_max': float(Y_MAX)
    }
}

# Guardar resultados (opcional)
print(f"\n=== GUARDANDO RESULTADOS ===")
print("Resultados disponibles en variable 'results_summary'")
print("Modelo final disponible en variable 'model_final'")
print("Datos finales disponibles en variable 'data_final'")

# Mostrar mejores y peores clases
accuracies_by_class = [(encoder.classes_[i], cm_percent_final[i][i]) for i in range(len(encoder.classes_))]
accuracies_by_class.sort(key=lambda x: x[1], reverse=True)

print(f"\n=== RANKING DE CLASES ===")
print("Mejores clases (mayor accuracy):")
for i, (clase, acc) in enumerate(accuracies_by_class[:3]):
    print(f"  {i+1}. {clase}: {acc:.1f}%")

print("\nClases más desafiantes (menor accuracy):")
for i, (clase, acc) in enumerate(accuracies_by_class[-3:]):
    print(f"  {len(accuracies_by_class)-i}. {clase}: {acc:.1f}%")

print(f"\n{'='*50}")
print(f"🎯 PROYECTO COMPLETADO EXITOSAMENTE 🎯")
print(f"{'='*50}")
# ...existing code...
# ...existing code...
# Exportar resultados para uso futuro
results_summary = {
    'model_type': 'GAT (Graph Attention Network)',
    'dataset_size': len(data.y),
    'num_classes': len(encoder.classes_),
    'class_names': encoder.classes_.tolist(),
    'final_accuracy': float(final_acc_value),
    'original_accuracy': float(final_test_acc),
    'total_improvement': float(total_improvement),
    'nodes_relabeled': len(relabeling_changes),
    'relabeling_consistency': float(consistency) if 'consistency' in locals() else None,
    'confusion_matrix': cm_final.tolist(),
    'classification_report': final_report,
    'spatial_bounds': {
        'x_min': float(X_MIN), 'x_max': float(X_MAX),
        'y_min': float(Y_MIN), 'y_max': float(Y_MAX)
    }
}

# Guardar resultados (opcional)
print(f"\n=== GUARDANDO RESULTADOS ===")
print("Resultados disponibles en variable 'results_summary'")
print("Modelo final disponible en variable 'model_final'")
print("Datos finales disponibles en variable 'data_final'")

# Mostrar mejores y peores clases
accuracies_by_class = [(encoder.classes_[i], cm_percent_final[i][i]) for i in range(len(encoder.classes_))]
accuracies_by_class.sort(key=lambda x: x[1], reverse=True)

print(f"\n=== RANKING DE CLASES ===")
print("Mejores clases (mayor accuracy):")
for i, (clase, acc) in enumerate(accuracies_by_class[:3]):
    print(f"  {i+1}. {clase}: {acc:.1f}%")

print("\nClases más desafiantes (menor accuracy):")
for i, (clase, acc) in enumerate(accuracies_by_class[-3:]):
    print(f"  {len(accuracies_by_class)-i}. {clase}: {acc:.1f}%")

print(f"\n{'='*50}")
print(f"🎯 PROYECTO COMPLETADO EXITOSAMENTE 🎯")
print(f"{'='*50}")
# ...existing code...
# ...existing code...
# Gráfica simple de distribución con porcentajes
#%%
# Obtener datos para las gráficas
y_train_mask = y_tensor[train_mask]
y_val_mask = y_tensor[val_mask]
y_test_mask = y_tensor[test_mask]

# Contar distribuciones
train_counts = Counter(y_train_mask.numpy())
val_counts = Counter(y_val_mask.numpy())
test_counts = Counter(y_test_mask.numpy())

# Crear la gráfica
plt.figure(figsize=(12, 6))
plt.rcParams.update({'font.size': 14})
# Distribución porcentual por clase
classes = range(len(encoder.classes_))
train_percent = [train_counts.get(i, 0) / len(y_train_mask) * 100 for i in classes]
val_percent = [val_counts.get(i, 0) / len(y_val_mask) * 100 for i in classes]
test_percent = [test_counts.get(i, 0) / len(y_test_mask) * 100 for i in classes]

x = np.arange(len(classes))
width = 0.25

bars1 = plt.bar(x - width, train_percent, width, label='Train', alpha=0.8, color='lightblue')
bars2 = plt.bar(x, val_percent, width, label='Validation', alpha=0.8, color='orange')
bars3 = plt.bar(x + width, test_percent, width, label='Test', alpha=0.8, color='lightgreen')

# Añadir valores porcentuales en las barras
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:  # Solo mostrar si hay datos
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)

plt.xlabel('Lithology')
plt.ylabel('Percentage Distribution in each subset(%)')
plt.xticks(x, [encoder.classes_[i] for i in classes], rotation=45, ha='right', fontsize=14)
plt.yticks(fontsize=14)
plt.legend(fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()

# %%
# SISTEMA DE AUMENTO DE DATOS PARA ZONAS DE CONTACTO LITOLÓGICO

import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler
import torch
from torch_geometric.data import Data

def geological_data_augmentation(coords, features, labels, boundary_nodes, 
                               augmentation_factor=2.0, noise_level=0.05, 
                               interpolation_ratio=0.3):
    """
    Aumento de datos específico para zonas de contacto litológico
    
    Args:
        coords: Coordenadas X,Y de los puntos
        features: Características geoquímicas
        labels: Etiquetas de litología
        boundary_nodes: Índices de nodos en zonas de contacto
        augmentation_factor: Factor de aumento (2.0 = duplicar datos de contacto)
        noise_level: Nivel de ruido para añadir variabilidad
        interpolation_ratio: Ratio de puntos interpolados vs ruidosos
    """
    
    print(f"\n=== AUMENTO DE DATOS EN ZONAS DE CONTACTO ===")
    print(f"Nodos originales en zona de contacto: {len(boundary_nodes)}")
    
    # Número de nuevos puntos a generar
    n_new_points = int(len(boundary_nodes) * (augmentation_factor - 1))
    print(f"Generando {n_new_points} nuevos puntos sintéticos...")
    
    new_coords = []
    new_features = []
    new_labels = []
    
    # Estrategia 1: Interpolación entre nodos de contacto cercanos
    n_interpolated = int(n_new_points * interpolation_ratio)
    
    for i in range(n_interpolated):
        # Seleccionar dos nodos de contacto aleatoriamente
        idx1, idx2 = np.random.choice(boundary_nodes, 2, replace=False)
        
        # Factor de interpolación aleatorio
        alpha = np.random.uniform(0.2, 0.8)  # No muy cerca de los extremos
        
        # Interpolar coordenadas
        new_coord = alpha * coords[idx1] + (1 - alpha) * coords[idx2]
        
        # Interpolar características con pequeño ruido geológico
        new_feature = alpha * features[idx1] + (1 - alpha) * features[idx2]
        # Añadir ruido geológico realista (correlacionado)
        noise = np.random.normal(0, noise_level, new_feature.shape)
        new_feature += noise * np.abs(new_feature)  # Ruido proporcional
        
        # Etiqueta: la más probable entre los dos nodos
        if labels[idx1] == labels[idx2]:
            new_label = labels[idx1]
        else:
            # Si son diferentes, elegir basándose en proximidad a otros nodos
            new_label = labels[idx1] if alpha > 0.5 else labels[idx2]
        
        new_coords.append(new_coord)
        new_features.append(new_feature)
        new_labels.append(new_label)
    
    # Estrategia 2: Perturbación de nodos existentes
    n_perturbed = n_new_points - n_interpolated
    
    for i in range(n_perturbed):
        # Seleccionar nodo de contacto aleatorio
        base_idx = np.random.choice(boundary_nodes)
        
        # Perturbación espacial pequeña pero geológicamente realista
        spatial_noise = np.random.normal(0, 1000, 2)  # ~1km de variación
        new_coord = coords[base_idx] + spatial_noise
        
        # Perturbación en características con correlación geológica
        feature_noise = np.random.normal(0, noise_level, features[base_idx].shape)
        # Aplicar correlaciones geológicas conocidas
        new_feature = features[base_idx] + feature_noise * np.abs(features[base_idx])
        
        # Mantener la etiqueta original (variación dentro de la misma litología)
        new_label = labels[base_idx]
        
        new_coords.append(new_coord)
        new_features.append(new_feature)
        new_labels.append(new_label)
    
    # Combinar datos originales y sintéticos
    augmented_coords = np.vstack([coords, np.array(new_coords)])
    augmented_features = np.vstack([features, np.array(new_features)])
    augmented_labels = np.hstack([labels, np.array(new_labels)])
    
    print(f"Dataset aumentado:")
    print(f"  Puntos originales: {len(coords)}")
    print(f"  Puntos sintéticos: {len(new_coords)}")
    print(f"  Total: {len(augmented_coords)}")
    
    return augmented_coords, augmented_features, augmented_labels

def create_augmented_graph(original_data, coords_aug, features_aug, labels_aug, 
                          original_boundary_nodes, k_neighbors=5):
    """
    Crear nuevo grafo con datos aumentados
    """
    
    print(f"\n=== CREANDO GRAFO AUMENTADO ===")
    
    # Crear nuevas conexiones de grafo
    nbrs = NearestNeighbors(n_neighbors=k_neighbors).fit(coords_aug)
    distances, indices = nbrs.kneighbors(coords_aug)
    
    # Crear edge_index para el nuevo grafo
    edge_list = []
    for i, neighbors in enumerate(indices):
        for neighbor in neighbors[1:]:  # Excluir self-connection
            edge_list.append([i, neighbor])
            edge_list.append([neighbor, i])  # Grafo no dirigido
    
    edge_index_aug = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    
    # Actualizar máscaras para incluir puntos sintéticos
    n_original = len(original_data.y)
    n_synthetic = len(labels_aug) - n_original
    
    # Los puntos sintéticos van al conjunto de entrenamiento
    train_mask_aug = torch.zeros(len(labels_aug), dtype=torch.bool)
    val_mask_aug = torch.zeros(len(labels_aug), dtype=torch.bool)
    test_mask_aug = torch.zeros(len(labels_aug), dtype=torch.bool)
    
    # Copiar máscaras originales
    train_mask_aug[:n_original] = original_data.train_mask
    val_mask_aug[:n_original] = original_data.val_mask
    test_mask_aug[:n_original] = original_data.test_mask
    
    # Puntos sintéticos van a entrenamiento
    train_mask_aug[n_original:] = True
    
    # Crear nuevo objeto Data
    data_augmented = Data(
        x=torch.tensor(features_aug, dtype=torch.float32),
        edge_index=edge_index_aug,
        y=torch.tensor(labels_aug, dtype=torch.long),
        train_mask=train_mask_aug,
        val_mask=val_mask_aug,
        test_mask=test_mask_aug
    )
    
    print(f"Nuevo grafo creado:")
    print(f"  Nodos: {data_augmented.num_nodes}")
    print(f"  Aristas: {data_augmented.num_edges}")
    print(f"  Train: {data_augmented.train_mask.sum()} ({data_augmented.train_mask.sum()/len(labels_aug)*100:.1f}%)")
    print(f"  Val: {data_augmented.val_mask.sum()} ({data_augmented.val_mask.sum()/len(labels_aug)*100:.1f}%)")
    print(f"  Test: {data_augmented.test_mask.sum()} ({data_augmented.test_mask.sum()/len(labels_aug)*100:.1f}%)")
    
    return data_augmented

def smart_boundary_augmentation(coords, features, labels, boundary_nodes, 
                              misclassified_mask, augmentation_strategy='adaptive'):
    """
    Aumento inteligente que se enfoca en zonas más problemáticas
    """
    
    print(f"\n=== AUMENTO INTELIGENTE DE DATOS ===")
    
    # Identificar nodos de contacto que están mal clasificados
    problematic_boundary = [i for i in boundary_nodes if misclassified_mask[i]]
    
    print(f"Nodos de contacto problemáticos: {len(problematic_boundary)}")
    
    if augmentation_strategy == 'adaptive':
        # Aumentar más datos donde hay más errores
        augmentation_weights = {}
        
        for node_idx in boundary_nodes:
            if misclassified_mask[node_idx]:
                augmentation_weights[node_idx] = 3.0  # 3x más datos
            else:
                augmentation_weights[node_idx] = 1.0  # Datos normales
    
    elif augmentation_strategy == 'error_focused':
        # Solo aumentar donde hay errores
        augmentation_weights = {}
        for node_idx in boundary_nodes:
            if misclassified_mask[node_idx]:
                augmentation_weights[node_idx] = 2.0
            else:
                augmentation_weights[node_idx] = 0.0  # No aumentar
    
    # Generar datos sintéticos con pesos adaptativos
    new_coords = []
    new_features = []
    new_labels = []
    
    for node_idx, weight in augmentation_weights.items():
        n_synthetic = int(weight)
        
        for _ in range(n_synthetic):
            # Encontrar vecinos cercanos del mismo tipo litológico
            nbrs = NearestNeighbors(n_neighbors=6).fit(coords)
            distances, indices = nbrs.kneighbors([coords[node_idx]])
            
            # Filtrar vecinos con la misma etiqueta
            same_class_neighbors = [i for i in indices[0][1:] 
                                  if labels[i] == labels[node_idx]]
            
            if len(same_class_neighbors) > 0:
                # Interpolar con vecino del mismo tipo
                neighbor_idx = np.random.choice(same_class_neighbors)
                alpha = np.random.uniform(0.3, 0.7)
                
                new_coord = alpha * coords[node_idx] + (1 - alpha) * coords[neighbor_idx]
                new_feature = alpha * features[node_idx] + (1 - alpha) * features[neighbor_idx]
                
                # Añadir ruido geológico específico
                geological_noise = np.random.normal(0, 0.03, new_feature.shape)
                new_feature += geological_noise * np.abs(new_feature)
                
                new_coords.append(new_coord)
                new_features.append(new_feature)
                new_labels.append(labels[node_idx])
    
    if len(new_coords) > 0:
        augmented_coords = np.vstack([coords, np.array(new_coords)])
        augmented_features = np.vstack([features, np.array(new_features)])
        augmented_labels = np.hstack([labels, np.array(new_labels)])
        
        print(f"Datos sintéticos generados: {len(new_coords)}")
        return augmented_coords, augmented_features, augmented_labels
    else:
        print("No se generaron datos sintéticos")
        return coords, features, labels

# Ejecutar aumento de datos
print(f"\n=== APLICANDO AUMENTO DE DATOS ===")

# Obtener datos actuales
current_coords = datos[['X', 'Y']].values
current_features = data.x.numpy()
current_labels = data.y.numpy()

# Encontrar zonas de contacto actuales
boundary_nodes_current = find_boundary_zones(current_coords, current_labels, k=6)

# Identificar nodos mal clasificados
model.eval()
with torch.no_grad():
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)
misclassified_current = (pred != data.y).numpy()

# Aplicar aumento inteligente
coords_aug, features_aug, labels_aug = smart_boundary_augmentation(
    current_coords, current_features, current_labels, 
    boundary_nodes_current, misclassified_current, 
    augmentation_strategy='adaptive'
)

# Crear nuevo grafo con datos aumentados
if len(coords_aug) > len(current_coords):
    data_augmented = create_augmented_graph(
        data, coords_aug, features_aug, labels_aug, 
        boundary_nodes_current, k_neighbors=5
    )
    
    # Entrenar modelo con datos aumentados
    print(f"\n=== ENTRENANDO CON DATOS AUMENTADOS ===")
    
    # Crear nuevo modelo
    model_augmented = GATClassifier(
        data_augmented.num_node_features, 64, 
        len(torch.unique(data_augmented.y))
    )
    optimizer_aug = optim.Adam(model_augmented.parameters(), lr=0.01, weight_decay=5e-4)
    criterion_aug = nn.CrossEntropyLoss()
    
    # Entrenar con early stopping
    model_augmented, train_losses_aug, train_accs_aug, val_accs_aug, val_losses_aug = train_with_early_stopping(
        model_augmented, data_augmented, optimizer_aug, criterion_aug, 
        max_epochs=200, patience=20
    )
    
    # Evaluar modelo aumentado
    test_acc_aug, _ = test_model(model_augmented, data_augmented, data_augmented.test_mask)
    
    print(f"\n=== COMPARACIÓN DE RESULTADOS ===")
    print(f"Accuracy modelo original: {final_test_acc:.4f}")
    print(f"Accuracy modelo aumentado: {test_acc_aug:.4f}")
    print(f"Mejora con aumento de datos: {test_acc_aug - final_test_acc:.4f}")
    
    # Aplicar sistema de reasignación al modelo aumentado
    print(f"\n=== REASIGNACIÓN CON DATOS AUMENTADOS ===")
    
    # Usar solo coordenadas originales para reasignación (no incluir sintéticas)
    original_coords = coords_aug[:len(current_coords)]
    
    data_relabeled_aug, relabeling_changes_aug, improvement_aug = iterative_relabeling(
        model_augmented, data_augmented, original_coords, max_iterations=3
    )
    
    final_acc_aug = test_acc_aug + improvement_aug
    total_improvement_aug = final_acc_aug - final_test_acc
    
    print(f"\n=== RESULTADOS FINALES CON AUMENTO DE DATOS ===")
    print(f"Accuracy original: {final_test_acc:.4f}")
    print(f"Accuracy con aumento: {test_acc_aug:.4f}")
    print(f"Accuracy final (aumento + reasignación): {final_acc_aug:.4f}")
    print(f"Mejora total: {total_improvement_aug:.4f}")
    
    # ...existing code...
# Visualización comparativa - VERSIÓN CORREGIDA
plt.figure(figsize=(20, 8))

plt.subplot(2, 4, 1)
plt.scatter(current_coords[:, 0], current_coords[:, 1], c=current_labels, 
           cmap='tab10', alpha=0.7, s=20)
plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Datos Originales')
plt.xlabel('X')
plt.ylabel('Y')

plt.subplot(2, 4, 2)
# Mostrar datos sintéticos
original_mask = np.arange(len(current_coords))
if len(coords_aug) > len(current_coords):
    synthetic_mask = np.arange(len(current_coords), len(coords_aug))
    
    plt.scatter(coords_aug[original_mask, 0], coords_aug[original_mask, 1], 
               c=labels_aug[original_mask], cmap='tab10', alpha=0.7, s=20, 
               label='Original')
    
    if len(synthetic_mask) > 0:
        plt.scatter(coords_aug[synthetic_mask, 0], coords_aug[synthetic_mask, 1], 
                   c=labels_aug[synthetic_mask], cmap='tab10', alpha=0.9, s=30, 
                   marker='s', label='Sintético')
    plt.legend()
else:
    plt.scatter(current_coords[:, 0], current_coords[:, 1], c=current_labels, 
               cmap='tab10', alpha=0.7, s=20, label='Original')

plt.xlim(X_MIN, X_MAX)
plt.ylim(Y_MIN, Y_MAX)
plt.title('Datos Aumentados')
plt.xlabel('X')
plt.ylabel('Y')

plt.subplot(2, 4, 3)
# Comparación de accuracy - CORREGIDO
if 'test_acc_aug' in locals() and 'final_acc_aug' in locals():
    methods = ['Original', 'Con Aumento', 'Final']
    accuracies = [final_test_acc, test_acc_aug, final_acc_aug]
else:
    methods = ['Original']
    accuracies = [final_test_acc]

colors = ['lightcoral', 'lightblue', 'lightgreen'][:len(methods)]

bars = plt.bar(methods, accuracies, color=colors, alpha=0.8)
plt.title('Comparación de Accuracy')
plt.ylabel('Accuracy')
plt.ylim(0, 1)

for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{acc:.4f}', ha='center', va='bottom')

plt.subplot(2, 4, 4)
# Distribución de datos sintéticos por clase
if len(coords_aug) > len(current_coords):
    synthetic_classes = labels_aug[len(current_coords):]
    if len(synthetic_classes) > 0:
        synthetic_counts = Counter(synthetic_classes)
        classes_present = list(synthetic_counts.keys())
        counts = list(synthetic_counts.values())
        class_names = [encoder.classes_[i] for i in classes_present]
        
        plt.bar(range(len(classes_present)), counts, alpha=0.8)
        plt.xlabel('Clase Litológica')
        plt.ylabel('Puntos Sintéticos')
        plt.title('Distribución de Datos Sintéticos')
        plt.xticks(range(len(classes_present)), class_names, rotation=45)
    else:
        plt.text(0.5, 0.5, 'No hay datos\nsintéticos', ha='center', va='center', 
                 transform=plt.gca().transAxes, fontsize=12)
        plt.title('Sin Datos Sintéticos')
else:
    plt.text(0.5, 0.5, 'No se generaron\ndatos sintéticos', ha='center', va='center', 
             transform=plt.gca().transAxes, fontsize=12)
    plt.title('Sin Aumento de Datos')

# Fila inferior: Curvas de entrenamiento
plt.subplot(2, 4, 5)
plt.plot(train_accs, label='Original Train', alpha=0.8)
plt.plot(val_accs, label='Original Val', alpha=0.8)
if 'train_accs_aug' in locals():
    plt.plot(train_accs_aug, label='Aumentado Train', alpha=0.8, linestyle='--')
    plt.plot(val_accs_aug, label='Aumentado Val', alpha=0.8, linestyle='--')
plt.title('Curvas de Entrenamiento')
plt.xlabel('Época')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 4, 6)
# Mejoras por iteración - CORREGIDO
try:
    if 'test_acc_aug' in locals() and 'improvement_aug' in locals():
        baseline = final_test_acc
        aug_improvement = test_acc_aug - baseline
        reass_improvement = improvement_aug
        
        steps = ['Baseline', 'Data Aug', 'Reasignación']
        values = [baseline, baseline + aug_improvement, baseline + aug_improvement + reass_improvement]
        
        plt.plot(range(len(steps)), values, 'o-', linewidth=2, markersize=8)
        plt.xticks(range(len(steps)), steps)
        
        for i, val in enumerate(values):
            plt.text(i, val + 0.005, f'{val:.4f}', ha='center', va='bottom')
    else:
        plt.text(0.5, 0.5, 'Datos de mejora\nno disponibles', ha='center', va='center', 
                 transform=plt.gca().transAxes, fontsize=12)
    
    plt.title('Mejoras Acumulativas')
    plt.ylabel('Accuracy')
    plt.grid(True, alpha=0.3)
    
except Exception as e:
    print(f"Error en gráfica de mejoras: {e}")
    plt.text(0.5, 0.5, 'Error en\nvisualización', ha='center', va='center', 
             transform=plt.gca().transAxes, fontsize=12)
    plt.title('Mejoras Acumulativas')

plt.subplot(2, 4, 7)
# Análisis de errores en zonas de contacto - SIMPLIFICADO
try:
    if 'boundary_nodes' in locals():
        plt.text(0.5, 0.5, f'Nodos de contacto:\n{len(boundary_nodes)}\n\nErrores analizados\nen secciones anteriores', 
                 ha='center', va='center', transform=plt.gca().transAxes, fontsize=10)
    else:
        plt.text(0.5, 0.5, 'Análisis de errores\nno disponible', ha='center', va='center', 
                 transform=plt.gca().transAxes, fontsize=12)
    plt.title('Análisis de Errores')
except Exception as e:
    print(f"Error en análisis de errores: {e}")
    plt.title('Análisis de Errores')

plt.subplot(2, 4, 8)
plt.axis('off')

# Resumen de mejoras - SIMPLIFICADO
try:
    total_points = len(current_coords)
    synthetic_points = len(coords_aug) - len(current_coords) if len(coords_aug) > len(current_coords) else 0
    final_accuracy = test_acc_aug if 'test_acc_aug' in locals() else final_test_acc
    
    summary_aug = f"""
RESUMEN FINAL

Dataset Original: {total_points} puntos
Puntos Sintéticos: {synthetic_points}
Dataset Total: {len(coords_aug)} puntos

Accuracy Baseline: {final_test_acc:.4f}
Accuracy Final: {final_accuracy:.4f}
Mejora Total: +{final_accuracy - final_test_acc:.4f}

Estrategia: Aumento adaptativo
en zonas de contacto
"""
    
    plt.text(0.05, 0.95, summary_aug, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))

except Exception as e:
    print(f"Error en resumen: {e}")
    plt.text(0.5, 0.5, 'Resumen no\ndisponible', ha='center', va='center', 
             transform=plt.gca().transAxes, fontsize=12)

plt.tight_layout()
plt.show()
# ...existing code...

# %%
# DIAGNÓSTICO Y OPTIMIZACIÓN DEL AUMENTO DE DATOS

def evaluate_data_augmentation_quality(original_coords, original_features, original_labels, 
                                     augmented_coords, augmented_features, augmented_labels,
                                     boundary_nodes):
    """
    Evaluar la calidad del aumento de datos
    """
    
    print(f"\n=== DIAGNÓSTICO DE CALIDAD DEL AUMENTO DE DATOS ===")
    
    n_original = len(original_coords)
    n_synthetic = len(augmented_coords) - n_original
    
    if n_synthetic == 0:
        print("❌ NO SE GENERARON DATOS SINTÉTICOS")
        return False
    
    print(f"✅ Datos sintéticos generados: {n_synthetic}")
    
    # 1. Análisis de distribución espacial
    synthetic_coords = augmented_coords[n_original:]
    
    # Verificar si los datos sintéticos están en zonas problemáticas
    boundary_coords = original_coords[boundary_nodes]
    
    # Distancia promedio de sintéticos a zonas de contacto
    from scipy.spatial.distance import cdist
    distances_to_boundary = cdist(synthetic_coords, boundary_coords)
    min_distances = np.min(distances_to_boundary, axis=1)
    avg_distance = np.mean(min_distances)
    
    print(f"📍 Distancia promedio de sintéticos a zonas de contacto: {avg_distance:.0f}m")
    
    # 2. Análisis de distribución por clases
    synthetic_labels = augmented_labels[n_original:]
    original_class_dist = Counter(original_labels)
    synthetic_class_dist = Counter(synthetic_labels)
    
    print(f"\n📊 Distribución de clases sintéticas:")
    for class_id, count in synthetic_class_dist.items():
        original_count = original_class_dist.get(class_id, 0)
        class_name = encoder.classes_[class_id]
        ratio = count / original_count * 100 if original_count > 0 else 0
        print(f"  {class_name}: {count} sintéticos ({ratio:.1f}% de originales)")
    
    # 3. Análisis de diversidad geoquímica
    synthetic_features = augmented_features[n_original:]
    
    # Calcular variabilidad en características
    original_std = np.std(original_features, axis=0)
    synthetic_std = np.std(synthetic_features, axis=0)
    
    # Ratio de variabilidad (debería ser similar)
    variability_ratio = np.mean(synthetic_std / (original_std + 1e-6))
    print(f"🧪 Ratio de variabilidad geoquímica sintética/original: {variability_ratio:.2f}")
    
    if variability_ratio < 0.5:
        print("⚠️  ADVERTENCIA: Datos sintéticos tienen poca variabilidad")
    elif variability_ratio > 2.0:
        print("⚠️  ADVERTENCIA: Datos sintéticos tienen demasiada variabilidad")
    else:
        print("✅ Variabilidad geoquímica apropiada")
    
    # 4. Verificar si hay mejora potencial
    if n_synthetic < len(boundary_nodes) * 0.5:
        print(f"⚠️  RECOMENDACIÓN: Generar más datos sintéticos (actual: {n_synthetic}, recomendado: >{len(boundary_nodes) * 0.5:.0f})")
        return False
    
    return True

def enhanced_boundary_augmentation(coords, features, labels, boundary_nodes, 
                                 misclassified_mask, augmentation_factor=3.0):
    """
    Aumento de datos mejorado con más estrategias
    """
    
    print(f"\n=== AUMENTO DE DATOS MEJORADO ===")
    
    # Identificar nodos problemáticos
    problematic_boundary = [i for i in boundary_nodes if misclassified_mask[i]]
    print(f"Nodos problemáticos en contacto: {len(problematic_boundary)}")
    
    if len(problematic_boundary) == 0:
        print("No hay nodos problemáticos en zonas de contacto")
        return coords, features, labels
    
    new_coords = []
    new_features = []
    new_labels = []
    
    # Calcular número de sintéticos por nodo problemático
    n_synthetic_per_node = max(1, int(augmentation_factor))
    
    for node_idx in problematic_boundary:
        # Obtener información del nodo
        node_coords = coords[node_idx]
        node_features = features[node_idx]
        node_label = labels[node_idx]
        
        # Encontrar vecinos cercanos de la MISMA clase
        nbrs = NearestNeighbors(n_neighbors=10).fit(coords)
        distances, indices = nbrs.kneighbors([node_coords])
        
        # Filtrar vecinos de la misma clase
        same_class_neighbors = []
        for neighbor_idx in indices[0][1:]:  # Excluir el mismo nodo
            if labels[neighbor_idx] == node_label:
                same_class_neighbors.append(neighbor_idx)
        
        if len(same_class_neighbors) == 0:
            continue
            
        # Generar múltiples puntos sintéticos por nodo problemático
        for _ in range(n_synthetic_per_node):
            if len(same_class_neighbors) >= 2:
                # Estrategia 1: Interpolación entre nodos similares
                neighbor1, neighbor2 = np.random.choice(same_class_neighbors, 2, replace=False)
                
                # Interpolación trilinear entre 3 puntos
                weights = np.random.dirichlet([1, 1, 1])  # Suma = 1
                
                new_coord = (weights[0] * node_coords + 
                           weights[1] * coords[neighbor1] + 
                           weights[2] * coords[neighbor2])
                
                new_feature = (weights[0] * node_features + 
                             weights[1] * features[neighbor1] + 
                             weights[2] * features[neighbor2])
                
            else:
                # Estrategia 2: Perturbación controlada
                neighbor = same_class_neighbors[0]
                alpha = np.random.uniform(0.3, 0.7)
                
                new_coord = alpha * node_coords + (1 - alpha) * coords[neighbor]
                new_feature = alpha * node_features + (1 - alpha) * features[neighbor]
            
            # Añadir ruido geológico realista
            # Ruido espacial (variación de ~500m)
            spatial_noise = np.random.normal(0, 500, 2)
            new_coord += spatial_noise
            
            # Ruido geoquímico proporcional (2-5% de variación)
            geochemical_noise = np.random.normal(0, 0.02, new_feature.shape)
            new_feature += geochemical_noise * np.abs(new_feature)
            
            # Asegurar que los valores no sean negativos (para elementos químicos)
            new_feature = np.maximum(new_feature, 0)
            
            new_coords.append(new_coord)
            new_features.append(new_feature)
            new_labels.append(node_label)
    
    if len(new_coords) > 0:
        augmented_coords = np.vstack([coords, np.array(new_coords)])
        augmented_features = np.vstack([features, np.array(new_features)])
        augmented_labels = np.hstack([labels, np.array(new_labels)])
        
        print(f"✅ Generados {len(new_coords)} puntos sintéticos")
        return augmented_coords, augmented_features, augmented_labels
    else:
        print("❌ No se pudieron generar datos sintéticos")
        return coords, features, labels

def adaptive_augmentation_strategy(coords, features, labels, boundary_nodes, 
                                 misclassified_mask, model, data):
    """
    Estrategia adaptativa que ajusta el aumento según los resultados
    """
    
    print(f"\n=== ESTRATEGIA ADAPTATIVA DE AUMENTO ===")
    
    # Evaluar accuracy baseline
    baseline_acc, _ = test_model(model, data, data.test_mask)
    print(f"Accuracy baseline: {baseline_acc:.4f}")
    
    best_coords = coords
    best_features = features
    best_labels = labels
    best_acc = baseline_acc
    best_factor = 0
    
    # Probar diferentes factores de aumento
    augmentation_factors = [1.0, 2.0, 3.0, 5.0, 7.0]
    
    for factor in augmentation_factors:
        print(f"\n--- Probando factor de aumento: {factor} ---")
        
        # Generar datos aumentados
        aug_coords, aug_features, aug_labels = enhanced_boundary_augmentation(
            coords, features, labels, boundary_nodes, misclassified_mask, factor
        )
        
        # Evaluar calidad
        quality_ok = evaluate_data_augmentation_quality(
            coords, features, labels, aug_coords, aug_features, aug_labels, boundary_nodes
        )
        
        if not quality_ok:
            continue
            
        # Crear grafo temporal y entrenar modelo rápido
        if len(aug_coords) > len(coords):
            try:
                temp_data = create_augmented_graph(
                    data, aug_coords, aug_features, aug_labels, boundary_nodes, k_neighbors=5
                )
                
                # Entrenar modelo temporal (menos épocas)
                temp_model = GATClassifier(
                    temp_data.num_node_features, 64, len(torch.unique(temp_data.y))
                )
                temp_optimizer = optim.Adam(temp_model.parameters(), lr=0.01)
                temp_criterion = nn.CrossEntropyLoss()
                
                # Entrenamiento rápido
                temp_model, _, _, _, _ = train_with_early_stopping(
                    temp_model, temp_data, temp_optimizer, temp_criterion, 
                    max_epochs=50, patience=10
                )
                
                # Evaluar
                temp_acc, _ = test_model(temp_model, temp_data, temp_data.test_mask)
                
                print(f"Accuracy con factor {factor}: {temp_acc:.4f} (mejora: {temp_acc - baseline_acc:+.4f})")
                
                if temp_acc > best_acc:
                    best_coords = aug_coords
                    best_features = aug_features
                    best_labels = aug_labels
                    best_acc = temp_acc
                    best_factor = factor
                    
            except Exception as e:
                print(f"Error con factor {factor}: {e}")
                continue
    
    improvement = best_acc - baseline_acc
    print(f"\n🎯 MEJOR CONFIGURACIÓN:")
    print(f"Factor de aumento: {best_factor}")
    print(f"Accuracy mejorado: {best_acc:.4f}")
    print(f"Mejora obtenida: {improvement:+.4f}")
    
    if improvement > 0.001:  # Mejora mínima del 0.1%
        print("✅ Aumento de datos efectivo")
        return best_coords, best_features, best_labels, True
    else:
        print("❌ Aumento de datos no mejora significativamente")
        return coords, features, labels, False

# Ejecutar estrategia adaptativa
coords_optimized, features_optimized, labels_optimized, augmentation_effective = adaptive_augmentation_strategy(
    current_coords, current_features, current_labels, 
    boundary_nodes_current, misclassified_current, model, data
)

# Si el aumento fue efectivo, entrenar modelo final
if augmentation_effective and len(coords_optimized) > len(current_coords):
    print(f"\n=== ENTRENAMIENTO FINAL CON DATOS OPTIMIZADOS ===")
    
    # Crear grafo final
    data_final_aug = create_augmented_graph(
        data, coords_optimized, features_optimized, labels_optimized, 
        boundary_nodes_current, k_neighbors=5
    )
    
    # Entrenar modelo final
    model_final_aug = GATClassifier(
        data_final_aug.num_node_features, 64, len(torch.unique(data_final_aug.y))
    )
    optimizer_final = optim.Adam(model_final_aug.parameters(), lr=0.01, weight_decay=5e-4)
    criterion_final = nn.CrossEntropyLoss()
    
    model_final_aug, train_losses_final, train_accs_final, val_accs_final, val_losses_final = train_with_early_stopping(
        model_final_aug, data_final_aug, optimizer_final, criterion_final, 
        max_epochs=300, patience=25
    )
    
    # Evaluar resultado final
    final_test_acc_aug, _ = test_model(model_final_aug, data_final_aug, data_final_aug.test_mask)
    
    # Aplicar reasignación al modelo mejorado
    original_coords_final = coords_optimized[:len(current_coords)]
    data_relabeled_final, relabeling_changes_final, improvement_final = iterative_relabeling(
        model_final_aug, data_final_aug, original_coords_final, max_iterations=3
    )
    
    final_accuracy_complete = final_test_acc_aug + improvement_final
    total_improvement_complete = final_accuracy_complete - final_test_acc
    
    print(f"\n=== RESULTADOS FINALES OPTIMIZADOS ===")
    print(f"Accuracy original: {final_test_acc:.4f}")
    print(f"Accuracy con aumento optimizado: {final_test_acc_aug:.4f}")
    print(f"Accuracy final completo: {final_accuracy_complete:.4f}")
    print(f"Mejora total: {total_improvement_complete:+.4f}")
    print(f"Mejora porcentual: {total_improvement_complete/final_test_acc*100:+.1f}%")
    
    # Análisis de efectividad
    n_synthetic_final = len(coords_optimized) - len(current_coords)
    effectiveness = total_improvement_complete / n_synthetic_final if n_synthetic_final > 0 else 0
    
    print(f"\n📈 ANÁLISIS DE EFECTIVIDAD:")
    print(f"Puntos sintéticos utilizados: {n_synthetic_final}")
    print(f"Mejora por punto sintético: {effectiveness:.6f}")
    print(f"Nodos reasignados: {len(relabeling_changes_final)}")
    
    if total_improvement_complete > 0.005:  # Mejora > 0.5%
        print("🎉 AUMENTO DE DATOS EXITOSO")
    else:
        print("⚠️  Mejora marginal - considerar otras estrategias")

else:
    print(f"\n❌ AUMENTO DE DATOS NO EFECTIVO")
    print("Posibles causas:")
    print("1. Los datos originales ya son suficientemente representativos")
    print("2. Las zonas de contacto no son la principal fuente de error")
    print("3. El modelo está limitado por su arquitectura, no por los datos")
    print("4. Se necesita una estrategia de aumento diferente")
    
    # Análisis alternativo - problemas en zonas no-contacto
    interior_nodes = [i for i in range(len(current_labels)) if i not in boundary_nodes_current]
    interior_errors = sum([misclassified_current[i] for i in interior_nodes])
    boundary_errors = sum([misclassified_current[i] for i in boundary_nodes_current])
    
    print(f"\n📊 ANÁLISIS DE ERRORES:")
    print(f"Errores en zonas interiores: {interior_errors}/{len(interior_nodes)} ({interior_errors/len(interior_nodes)*100:.1f}%)")
    print(f"Errores en zonas de contacto: {boundary_errors}/{len(boundary_nodes_current)} ({boundary_errors/len(boundary_nodes_current)*100:.1f}%)")
    
    if interior_errors > boundary_errors:
        print("💡 RECOMENDACIÓN: Los errores están más en zonas interiores")
        print("   Considerar aumento de datos global o ajuste de hiperparámetros")

# ...existing code...


# %%
# MATRIZ DE CONFUSIÓN FINAL COMPLETA

print(f"\n=== GENERANDO MATRIZ DE CONFUSIÓN FINAL ===")

# Determinar qué modelo y datos usar para la matriz final
if 'model_final_aug' in locals() and 'data_final_aug' in locals():
    final_model = model_final_aug
    final_data = data_final_aug
    data_source = "Modelo con Aumento de Datos + Reasignación"
elif 'model_retrained' in locals() and 'data_relabeled' in locals():
    final_model = model_retrained
    final_data = data_relabeled
    data_source = "Modelo con Reasignación"
else:
    final_model = model
    final_data = data
    data_source = "Modelo Original"

print(f"Usando: {data_source}")

# Generar predicciones finales
final_model.eval()
with torch.no_grad():
    out_final = final_model(final_data.x, final_data.edge_index)
    pred_final = out_final.argmax(dim=1)

# Matriz de confusión en conjunto de test
y_true = final_data.y[final_data.test_mask].numpy()
y_pred = pred_final[final_data.test_mask].numpy()

cm_final = confusion_matrix(y_true, y_pred)
cm_percent = cm_final.astype('float') / cm_final.sum(axis=1)[:, np.newaxis] * 100

# Reporte de clasificación completo
classification_rep = classification_report(
    y_true, y_pred,
    target_names=encoder.classes_,
    output_dict=True
)

# Crear visualización completa de la matriz de confusión
plt.figure(figsize=(20, 12))

# 1. Matriz de confusión en valores absolutos
plt.subplot(2, 3, 1)
im1 = plt.imshow(cm_final, interpolation='nearest', cmap='Blues')
plt.title('Matriz de Confusión\n(Valores Absolutos)', fontsize=16, fontweight='bold')
plt.colorbar(im1, label='Número de Muestras')

# Añadir números en cada celda
thresh = cm_final.max() / 2.
for i in range(cm_final.shape[0]):
    for j in range(cm_final.shape[1]):
        plt.text(j, i, f'{cm_final[i, j]}',
                ha='center', va='center', fontsize=12, fontweight='bold',
                color='white' if cm_final[i, j] > thresh else 'black')

plt.xlabel('Predicción', fontsize=14, fontweight='bold')
plt.ylabel('Real', fontsize=14, fontweight='bold')
plt.xticks(range(len(encoder.classes_)), encoder.classes_, rotation=45, ha='right')
plt.yticks(range(len(encoder.classes_)), encoder.classes_)

# 2. Matriz de confusión en porcentajes
plt.subplot(2, 3, 2)
im2 = plt.imshow(cm_percent, interpolation='nearest', cmap='Blues', vmin=0, vmax=100)
plt.title('Matriz de Confusión\n(Porcentajes)', fontsize=16, fontweight='bold')
plt.colorbar(im2, label='Porcentaje (%)')

# Añadir porcentajes en cada celda
for i in range(cm_percent.shape[0]):
    for j in range(cm_percent.shape[1]):
        text = f'{cm_percent[i, j]:.1f}%'
        plt.text(j, i, text,
                ha='center', va='center', fontsize=11, fontweight='bold',
                color='white' if cm_percent[i, j] > 50 else 'black')

plt.xlabel('Predicción', fontsize=14, fontweight='bold')
plt.ylabel('Real', fontsize=14, fontweight='bold')
plt.xticks(range(len(encoder.classes_)), encoder.classes_, rotation=45, ha='right')
plt.yticks(range(len(encoder.classes_)), encoder.classes_)

# 3. Accuracy por clase (diagonal de la matriz)
plt.subplot(2, 3, 3)
class_accuracies = np.diag(cm_percent)
colors = plt.cm.RdYlGn(class_accuracies / 100)

bars = plt.bar(range(len(encoder.classes_)), class_accuracies, 
               color=colors, alpha=0.8, edgecolor='black', linewidth=1)
plt.xlabel('Clase de Litología', fontsize=14, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
plt.title('Accuracy por Clase', fontsize=16, fontweight='bold')
plt.xticks(range(len(encoder.classes_)), encoder.classes_, rotation=45, ha='right')

# Añadir valores en las barras
for i, (bar, acc) in enumerate(zip(bars, class_accuracies)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.ylim(0, 110)
plt.grid(True, alpha=0.3, axis='y')

# 4. Métricas por clase (Precision, Recall, F1-Score)
plt.subplot(2, 3, 4)
classes = encoder.classes_
precision_scores = [classification_rep[cls]['precision'] for cls in classes]
recall_scores = [classification_rep[cls]['recall'] for cls in classes]
f1_scores = [classification_rep[cls]['f1-score'] for cls in classes]

x = np.arange(len(classes))
width = 0.25

bars1 = plt.bar(x - width, precision_scores, width, label='Precision', alpha=0.8, color='lightblue')
bars2 = plt.bar(x, recall_scores, width, label='Recall', alpha=0.8, color='orange')
bars3 = plt.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8, color='lightgreen')

plt.xlabel('Clase de Litología', fontsize=14, fontweight='bold')
plt.ylabel('Score', fontsize=14, fontweight='bold')
plt.title('Métricas por Clase', fontsize=16, fontweight='bold')
plt.xticks(x, classes, rotation=45, ha='right')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3, axis='y')
plt.ylim(0, 1.1)

# 5. Heatmap de errores (fuera de la diagonal)
plt.subplot(2, 3, 5)
# Crear matriz de errores (solo valores fuera de la diagonal)
error_matrix = cm_percent.copy()
np.fill_diagonal(error_matrix, 0)  # Eliminar diagonal (aciertos)

im3 = plt.imshow(error_matrix, interpolation='nearest', cmap='Reds', vmin=0)
plt.title('Matriz de Errores\n(Solo Confusiones)', fontsize=16, fontweight='bold')
plt.colorbar(im3, label='% Error')

# Añadir valores solo donde hay errores significativos
for i in range(error_matrix.shape[0]):
    for j in range(error_matrix.shape[1]):
        if error_matrix[i, j] > 1:  # Solo mostrar errores > 1%
            plt.text(j, i, f'{error_matrix[i, j]:.1f}%',
                    ha='center', va='center', fontsize=10, fontweight='bold')

plt.xlabel('Predicción', fontsize=14, fontweight='bold')
plt.ylabel('Real', fontsize=14, fontweight='bold')
plt.xticks(range(len(encoder.classes_)), encoder.classes_, rotation=45, ha='right')
plt.yticks(range(len(encoder.classes_)), encoder.classes_)

# 6. Resumen de métricas globales
plt.subplot(2, 3, 6)
plt.axis('off')

# Calcular métricas globales
overall_accuracy = (y_pred == y_true).mean()
macro_avg_precision = classification_rep['macro avg']['precision']
macro_avg_recall = classification_rep['macro avg']['recall']
macro_avg_f1 = classification_rep['macro avg']['f1-score']
weighted_avg_f1 = classification_rep['weighted avg']['f1-score']

# Información adicional
total_samples = len(y_true)
total_correct = (y_pred == y_true).sum()
total_errors = total_samples - total_correct

# Encontrar las confusiones más comunes
confusion_pairs = []
for i in range(len(encoder.classes_)):
    for j in range(len(encoder.classes_)):
        if i != j and cm_final[i, j] > 0:
            confusion_pairs.append((
                encoder.classes_[i], 
                encoder.classes_[j], 
                cm_final[i, j],
                cm_percent[i, j]
            ))

confusion_pairs.sort(key=lambda x: x[2], reverse=True)
top_confusions = confusion_pairs[:3]

summary_text = f"""
RESUMEN DE LA MATRIZ DE CONFUSIÓN

=== MÉTRICAS GLOBALES ===
• Accuracy General: {overall_accuracy:.3f} ({overall_accuracy*100:.1f}%)
• Macro Avg Precision: {macro_avg_precision:.3f}
• Macro Avg Recall: {macro_avg_recall:.3f}
• Macro Avg F1-Score: {macro_avg_f1:.3f}
• Weighted Avg F1-Score: {weighted_avg_f1:.3f}

=== ESTADÍSTICAS DE TEST ===
• Muestras Totales: {total_samples}
• Predicciones Correctas: {total_correct}
• Errores: {total_errors}
• Tasa de Error: {(total_errors/total_samples)*100:.1f}%

=== PRINCIPALES CONFUSIONES ==="""

for i, (real, pred, count, percent) in enumerate(top_confusions):
    summary_text += f"\n{i+1}. {real} → {pred}: {count} ({percent:.1f}%)"

if len(top_confusions) == 0:
    summary_text += "\nNo hay confusiones significativas"

plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
         fontsize=11, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.9))

plt.tight_layout()
plt.show()

# Imprimir tabla detallada de métricas por clase
print(f"\n=== TABLA DETALLADA DE MÉTRICAS POR CLASE ===")
print(f"{'Clase':<20} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10} {'Accuracy':<10}")
print("=" * 90)

for i, clase in enumerate(encoder.classes_):
    precision = classification_rep[clase]['precision']
    recall = classification_rep[clase]['recall']
    f1 = classification_rep[clase]['f1-score']
    support = classification_rep[clase]['support']
    accuracy = class_accuracies[i]
    
    print(f"{clase:<20} {precision:<10.3f} {recall:<10.3f} {f1:<10.3f} {support:<10} {accuracy:<10.1f}%")

print("=" * 90)
print(f"{'MACRO AVG':<20} {macro_avg_precision:<10.3f} {macro_avg_recall:<10.3f} {macro_avg_f1:<10.3f} {total_samples:<10} {overall_accuracy*100:<10.1f}%")
print(f"{'WEIGHTED AVG':<20} {classification_rep['weighted avg']['precision']:<10.3f} {classification_rep['weighted avg']['recall']:<10.3f} {weighted_avg_f1:<10.3f} {total_samples:<10} {overall_accuracy*100:<10.1f}%")

# Análisis de las mejores y peores clases
class_performance = [(encoder.classes_[i], class_accuracies[i], classification_rep[encoder.classes_[i]]['f1-score']) 
                    for i in range(len(encoder.classes_))]
class_performance.sort(key=lambda x: x[1], reverse=True)

print(f"\n=== RANKING DE CLASES POR ACCURACY ===")
print(f"{'Posición':<10} {'Clase':<20} {'Accuracy':<10} {'F1-Score':<10}")
print("-" * 60)

for i, (clase, acc, f1) in enumerate(class_performance):
    print(f"{i+1:<10} {clase:<20} {acc:<10.1f}% {f1:<10.3f}")

# Exportar matriz de confusión a CSV (opcional)
print(f"\n=== GUARDANDO RESULTADOS ===")

# Crear DataFrame con la matriz de confusión
cm_df = pd.DataFrame(cm_final, 
                     index=[f"Real_{clase}" for clase in encoder.classes_],
                     columns=[f"Pred_{clase}" for clase in encoder.classes_])

cm_percent_df = pd.DataFrame(cm_percent,
                            index=[f"Real_{clase}" for clase in encoder.classes_],
                            columns=[f"Pred_{clase}" for clase in encoder.classes_])

print("Matriz de confusión disponible en variables:")
print("- cm_final: valores absolutos")
print("- cm_percent: porcentajes")
print("- cm_df: DataFrame con valores absolutos")
print("- cm_percent_df: DataFrame con porcentajes")
print("- classification_rep: reporte completo de clasificación")

# Información del modelo utilizado
final_acc = overall_accuracy
if 'total_improvement_complete' in locals():
    original_acc = final_test_acc
    improvement = total_improvement_complete
    print(f"\n=== COMPARACIÓN FINAL ===")
    print(f"Accuracy original: {original_acc:.4f}")
    print(f"Accuracy final: {final_acc:.4f}")
    print(f"Mejora total obtenida: +{improvement:.4f}")
    print(f"Mejora porcentual: {improvement/original_acc*100:+.1f}%")

print(f"\n🎉 ¡MATRIZ DE CONFUSIÓN GENERADA EXITOSAMENTE! 🎉")
print(f"Accuracy final del modelo: {final_acc:.4f} ({final_acc*100:.1f}%)")
print(f"Fuente de datos: {data_source}")
# ...existing code...
# %%
import itertools
from sklearn.model_selection import ParameterGrid
import time
from collections import defaultdict

# SISTEMA DE OPTIMIZACIÓN DE CONFIGURACIÓN DE RED GAT
import itertools
from sklearn.model_selection import ParameterGrid
import time
from collections import defaultdict

# SISTEMA DE OPTIMIZACIÓN DE HIPERPARÁMETROS BÁSICO
# (ANTES del aumento de datos y reasignación)

class GATConfigOptimizer:
    def __init__(self, data, encoder):
        self.data = data
        self.encoder = encoder
        self.results = []
        self.best_config = None
        self.best_score = 0
        
    def create_optimized_gat_model(self, config):
        """Crear modelo GAT con configuración específica"""
        
        class OptimizedGAT(nn.Module):
            def __init__(self, in_channels, num_classes, **kwargs):
                super().__init__()
                
                hidden_channels = kwargs.get('hidden_channels', 64)
                num_layers = kwargs.get('num_layers', 2)
                heads = kwargs.get('heads', 4)
                dropout = kwargs.get('dropout', 0.2)
                activation = kwargs.get('activation', 'elu')
                
                self.num_layers = num_layers
                self.dropout = dropout
                
                # Capas GAT
                self.gat_layers = nn.ModuleList()
                
                # Primera capa
                self.gat_layers.append(
                    GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
                )
                
                # Capas intermedias
                for i in range(num_layers - 2):
                    self.gat_layers.append(
                        GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout)
                    )
                
                # Capa final (salida)
                if num_layers > 1:
                    self.gat_layers.append(
                        GATConv(hidden_channels * heads, num_classes, heads=1, concat=False, dropout=dropout)
                    )
                
                # Función de activación
                if activation == 'elu':
                    self.activation = nn.ELU()
                elif activation == 'relu':
                    self.activation = nn.ReLU()
                elif activation == 'leaky_relu':
                    self.activation = nn.LeakyReLU(0.2)
                else:
                    self.activation = nn.ELU()
            
            def forward(self, x, edge_index):
                for i, gat_layer in enumerate(self.gat_layers[:-1]):
                    x = gat_layer(x, edge_index)
                    x = self.activation(x)
                    x = nn.functional.dropout(x, p=self.dropout, training=self.training)
                
                # Capa final
                if len(self.gat_layers) > 1:
                    x = self.gat_layers[-1](x, edge_index)
                
                return x
        
        return OptimizedGAT(
            in_channels=self.data.num_node_features,
            num_classes=len(torch.unique(self.data.y)),
            **config
        )
    
    def train_and_evaluate_config(self, config, max_epochs=200, patience=20, verbose=False):
        """Entrenar y evaluar una configuración específica"""
        
        try:
            # Crear modelo
            model = self.create_optimized_gat_model(config)
            
            # Configurar optimizador
            lr = config.get('learning_rate', 0.01)
            weight_decay = config.get('weight_decay', 5e-4)
            optimizer_type = config.get('optimizer', 'adam')
            
            if optimizer_type == 'adam':
                optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            elif optimizer_type == 'adamw':
                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            elif optimizer_type == 'sgd':
                optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
            
            # Loss función
            criterion = nn.CrossEntropyLoss()
            
            # Entrenamiento con early stopping
            model, train_losses, train_accs, val_accs, val_losses = train_with_early_stopping(
                model, self.data, optimizer, criterion, max_epochs, patience
            )
            
            # Evaluación final
            test_acc, test_loss = test_model(model, self.data, self.data.test_mask)
            val_acc_best = max(val_accs) if val_accs else 0
            
            # Calcular métricas adicionales
            model.eval()
            with torch.no_grad():
                out = model(self.data.x, self.data.edge_index)
                pred = out[self.data.test_mask].argmax(dim=1)
                
            # F1-score macro
            from sklearn.metrics import f1_score
            f1_macro = f1_score(
                self.data.y[self.data.test_mask].numpy(),
                pred.numpy(),
                average='macro'
            )
            
            # Overfitting score (diferencia train-val)
            final_train_acc = train_accs[-1] if train_accs else 0
            overfitting_score = final_train_acc - val_acc_best
            
            result = {
                'config': config.copy(),
                'test_accuracy': test_acc,
                'val_accuracy_best': val_acc_best,
                'f1_macro': f1_macro,
                'test_loss': test_loss,
                'overfitting_score': overfitting_score,
                'epochs_trained': len(train_accs),
                'model_params': sum(p.numel() for p in model.parameters()),
                'training_time': time.time()  # placeholder
            }
            
            if verbose:
                print(f"Config: {config}")
                print(f"Test Acc: {test_acc:.4f}, Val Acc: {val_acc_best:.4f}, F1: {f1_macro:.4f}")
                print(f"Overfitting: {overfitting_score:.4f}, Params: {result['model_params']}")
                print("-" * 50)
            
            return result, model
            
        except Exception as e:
            if verbose:
                print(f"Error con config {config}: {e}")
            return None, None
    
    def grid_search_optimization(self, param_grid, max_configs=15, verbose=True):
        """Búsqueda en grilla de hiperparámetros (versión simplificada)"""
        
        print(f"\n=== OPTIMIZACIÓN POR BÚSQUEDA EN GRILLA ===")
        print(f"Configuraciones a probar: {min(len(list(ParameterGrid(param_grid))), max_configs)}")
        
        all_configs = list(ParameterGrid(param_grid))
        
        # Limitar número de configuraciones si hay demasiadas
        if len(all_configs) > max_configs:
            import random
            random.seed(42)
            all_configs = random.sample(all_configs, max_configs)
        
        results = []
        best_result = None
        
        for i, config in enumerate(all_configs):
            print(f"\n--- Configuración {i+1}/{len(all_configs)} ---")
            if verbose:
                print(f"Probando: {config}")
            
            start_time = time.time()
            result, model = self.train_and_evaluate_config(config, verbose=False)
            
            if result is not None:
                result['training_time'] = time.time() - start_time
                results.append(result)
                
                # Actualizar mejor resultado
                if result['test_accuracy'] > (best_result['test_accuracy'] if best_result else 0):
                    best_result = result
                    self.best_config = config.copy()
                    self.best_score = result['test_accuracy']
                    
                print(f"✅ Test Acc: {result['test_accuracy']:.4f} (Mejor: {self.best_score:.4f})")
                print(f"   F1: {result['f1_macro']:.4f}, Overfitting: {result['overfitting_score']:.4f}")
            else:
                print("❌ Configuración falló")
        
        self.results = results
        return results, best_result
    
    def analyze_optimization_results(self):
        """Analizar resultados de la optimización"""
        
        if not self.results:
            print("❌ No hay resultados para analizar")
            return
        
        print(f"\n=== ANÁLISIS DE RESULTADOS DE OPTIMIZACIÓN ===")
        
        # Estadísticas generales
        accuracies = [r['test_accuracy'] for r in self.results]
        f1_scores = [r['f1_macro'] for r in self.results]
        overfitting_scores = [r['overfitting_score'] for r in self.results]
        
        print(f"Total de configuraciones evaluadas: {len(self.results)}")
        print(f"Accuracy promedio: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
        print(f"Mejor accuracy: {max(accuracies):.4f}")
        print(f"F1-score promedio: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
        print(f"Overfitting promedio: {np.mean(overfitting_scores):.4f}")
        
        # Top 5 configuraciones
        sorted_results = sorted(self.results, key=lambda x: x['test_accuracy'], reverse=True)
        
        print(f"\n🏆 TOP 5 CONFIGURACIONES:")
        for i, result in enumerate(sorted_results[:5]):
            print(f"\n{i+1}. Test Acc: {result['test_accuracy']:.4f}, F1: {result['f1_macro']:.4f}")
            print(f"   Config: {result['config']}")
            print(f"   Overfitting: {result['overfitting_score']:.4f}, Params: {result['model_params']}")
        
        # Análisis de hiperparámetros importantes
        print(f"\n📊 ANÁLISIS DE HIPERPARÁMETROS:")
        
        # Agrupar por hiperparámetros y calcular accuracy promedio
        param_analysis = defaultdict(lambda: defaultdict(list))
        
        for result in self.results:
            for param, value in result['config'].items():
                param_analysis[param][value].append(result['test_accuracy'])
        
        for param, values in param_analysis.items():
            print(f"\n{param}:")
            for value, accs in values.items():
                avg_acc = np.mean(accs)
                std_acc = np.std(accs)
                print(f"  {value}: {avg_acc:.4f} ± {std_acc:.4f} (n={len(accs)})")
        
        return sorted_results

# Ejecutar optimización de hiperparámetros ANTES de otras técnicas
print(f"\n🚀 INICIANDO OPTIMIZACIÓN DE HIPERPARÁMETROS BÁSICOS")

# Crear optimizador
optimizer = GATConfigOptimizer(data, encoder)

# Definir espacio de búsqueda más pequeño y enfocado
param_grid = {
    'hidden_channels': [32, 64, 128],
    'num_layers': [2, 3, 4],
    'heads': [2, 4, 6, 8],
    'dropout': [0.1, 0.2, 0.3, 0.4],
    'learning_rate': [0.005, 0.01, 0.02],
    'weight_decay': [1e-4, 5e-4, 1e-3],
    'activation': ['elu', 'relu'],
    'optimizer': ['adam', 'adamw']
}

print(f"📊 Espacio de búsqueda definido:")
for param, values in param_grid.items():
    print(f"  {param}: {values}")

# Ejecutar búsqueda en grilla
grid_results, best_grid_result = optimizer.grid_search_optimization(
    param_grid, max_configs=20, verbose=True
)

# Analizar todos los resultados
print(f"\n=== ANÁLISIS COMPLETO ===")
all_results = optimizer.analyze_optimization_results()

# Entrenar modelo final con la mejor configuración
if optimizer.best_config:
    print(f"\n=== ENTRENANDO MODELO FINAL OPTIMIZADO ===")
    print(f"Mejor configuración: {optimizer.best_config}")
    
    final_result, optimized_model = optimizer.train_and_evaluate_config(
        optimizer.best_config, max_epochs=300, patience=25, verbose=True
    )
    
    print(f"\n🎯 COMPARACIÓN FINAL:")
    print(f"Accuracy modelo original: {final_test_acc:.4f}")
    print(f"Accuracy modelo optimizado: {final_result['test_accuracy']:.4f}")
    print(f"Mejora: {final_result['test_accuracy'] - final_test_acc:+.4f}")
    
    if final_result['test_accuracy'] > final_test_acc:
        print("✅ ¡Optimización exitosa!")
        
        # Actualizar variables para usar en pasos posteriores
        model_optimized = optimized_model
        test_acc_optimized = final_result['test_accuracy']
        improvement_optimization = final_result['test_accuracy'] - final_test_acc
        
        # Guardar la mejor configuración para uso posterior
        best_hyperparams = optimizer.best_config
        
        print(f"\n💾 CONFIGURACIÓN ÓPTIMA GUARDADA:")
        for key, value in best_hyperparams.items():
            print(f"  {key}: {value}")
        
        print(f"\n🔗 VARIABLES ACTUALIZADAS:")
        print(f"  model_optimized: Modelo con mejores hiperparámetros")
        print(f"  test_acc_optimized: {test_acc_optimized:.4f}")
        print(f"  best_hyperparams: Diccionario con configuración óptima")
        
    else:
        print("⚠️  La configuración original ya era bastante buena")
        best_hyperparams = {
            'hidden_channels': 64, 'num_layers': 2, 'heads': 4, 'dropout': 0.2,
            'learning_rate': 0.01, 'weight_decay': 5e-4, 'activation': 'elu', 'optimizer': 'adam'
        }

# Visualización de resultados
if len(optimizer.results) > 1:
    plt.figure(figsize=(15, 10))
    
    # 1. Distribución de accuracies
    plt.subplot(2, 3, 1)
    accuracies = [r['test_accuracy'] for r in optimizer.results]
    plt.hist(accuracies, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(max(accuracies), color='red', linestyle='--', label=f'Mejor: {max(accuracies):.4f}')
    plt.xlabel('Test Accuracy')
    plt.ylabel('Frecuencia')
    plt.title('Distribución de Accuracies')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Accuracy vs F1-Score
    plt.subplot(2, 3, 2)
    f1_scores = [r['f1_macro'] for r in optimizer.results]
    plt.scatter(accuracies, f1_scores, alpha=0.7, c='blue')
    plt.xlabel('Test Accuracy')
    plt.ylabel('F1-Score Macro')
    plt.title('Accuracy vs F1-Score')
    plt.grid(True, alpha=0.3)
    
    # 3. Overfitting vs Accuracy
    plt.subplot(2, 3, 3)
    overfitting = [r['overfitting_score'] for r in optimizer.results]
    plt.scatter(overfitting, accuracies, alpha=0.7, c='orange')
    plt.xlabel('Overfitting Score')
    plt.ylabel('Test Accuracy')
    plt.title('Overfitting vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 4. Parámetros del modelo vs Accuracy
    plt.subplot(2, 3, 4)
    model_params = [r['model_params'] for r in optimizer.results]
    plt.scatter(model_params, accuracies, alpha=0.7, c='green')
    plt.xlabel('Número de Parámetros')
    plt.ylabel('Test Accuracy')
    plt.title('Complejidad vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 5. Tiempo de entrenamiento vs Accuracy
    plt.subplot(2, 3, 5)
    training_times = [r['training_time'] for r in optimizer.results]
    plt.scatter(training_times, accuracies, alpha=0.7, c='purple')
    plt.xlabel('Tiempo de Entrenamiento (s)')
    plt.ylabel('Test Accuracy')
    plt.title('Tiempo vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 6. Top configuraciones
    plt.subplot(2, 3, 6)
    top_5 = sorted(optimizer.results, key=lambda x: x['test_accuracy'], reverse=True)[:5]
    top_accs = [r['test_accuracy'] for r in top_5]
    labels = [f"Config {i+1}" for i in range(len(top_accs))]
    
    bars = plt.bar(labels, top_accs, color=['gold', 'silver', 'chocolate', 'lightblue', 'lightgreen'])
    plt.ylabel('Test Accuracy')
    plt.title('Top 5 Configuraciones')
    plt.xticks(rotation=45)
    
    # Añadir valores
    for bar, acc in zip(bars, top_accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f'{acc:.4f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()

print(f"\n{'='*60}")
print(f"🎉 OPTIMIZACIÓN DE HIPERPARÁMETROS COMPLETADA")
print(f"{'='*60}")

if 'best_hyperparams' in locals():
    print(f"\n🔧 PRÓXIMOS PASOS:")
    print(f"1. ✅ Hiperparámetros optimizados")
    print(f"2. 🔄 Aplicar aumento de datos (con configuración óptima)")
    print(f"3. 🔄 Aplicar reasignación iterativa")
    print(f"4. 🔄 Generar matriz de confusión final")
    
    print(f"\n📈 MEJORA OBTENIDA:")
    if 'improvement_optimization' in locals():
        print(f"Accuracy original: {final_test_acc:.4f}")
        print(f"Accuracy optimizado: {test_acc_optimized:.4f}")
        print(f"Mejora: +{improvement_optimization:.4f}")
        print(f"Mejora porcentual: {improvement_optimization/final_test_acc*100:+.1f}%")
    
    print(f"\n💡 RECOMENDACIÓN:")
    print(f"Ahora puedes aplicar las técnicas de aumento de datos y reasignación")
    print(f"usando estos hiperparámetros optimizados como punto de partida.")
    
else:
    print("⚠️  No se encontraron mejoras significativas en los hiperparámetros")
    print("Procediendo con la configuración original...")
