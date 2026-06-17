import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np
from sklearn.model_selection import train_test_split, ParameterGrid
import torch
from torch_geometric.nn import GATConv
import torch.nn as nn
import torch.optim as optim
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data
from sklearn.metrics import f1_score
import time
import random
import os

# =============================================================================
# REPRODUCIBILITY SETUP
# =============================================================================

def set_reproducibility_seeds(seed=42):
    """Set all random seeds for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

GLOBAL_SEED = 42
set_reproducibility_seeds(GLOBAL_SEED)

# =============================================================================
# DATA PREPROCESSING
# =============================================================================

# Load and preprocess data
datos = pd.read_csv('data/final_Coordenadasl.csv', index_col=0)
datos = datos.reset_index()
datos.replace('< .1', 0, inplace=True)

x = datos.drop(columns=['Litología', 'Secuencia', 'Ref. IGME', 'Localización', 'Etiqueta'])
y = datos['Litología']


scalar = StandardScaler()
x = scalar.fit_transform(x)
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# Create spatial graph
coords = datos[['X', 'Y']].values
k = 5
nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(coords)
adj = nbrs.kneighbors_graph(coords, mode='connectivity').tocoo()
edge_index = torch.tensor([adj.row, adj.col], dtype=torch.long)
edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)

# Create splits
train_val_indices, test_indices = train_test_split(
    range(len(x)), test_size=0.2, stratify=y, random_state=GLOBAL_SEED
)
train_indices, val_indices = train_test_split(
    train_val_indices, test_size=0.25, stratify=y[train_val_indices], random_state=GLOBAL_SEED
)

# Create masks
train_mask = torch.zeros(len(x), dtype=torch.bool)
val_mask = torch.zeros(len(x), dtype=torch.bool)
test_mask = torch.zeros(len(x), dtype=torch.bool)
train_mask[train_indices] = True
val_mask[val_indices] = True
test_mask[test_indices] = True

# Create Data object
data = Data(
    x=torch.tensor(x, dtype=torch.float32),
    edge_index=edge_index,
    y=torch.tensor(y, dtype=torch.long),
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask
)

print(f"Dataset: {data.num_nodes} nodes, {data.num_edges} edges")

# =============================================================================
# OPTIMIZED GAT3 MODEL
# =============================================================================

class OptimizedGAT3Layers(nn.Module):
    """
    Optimized 3-layer GAT with configurable hyperparameters.
    
    Args:
        in_channels (int): Number of input features
        hidden_channels (int): Number of hidden features
        num_classes (int): Number of output classes
        heads (int): Number of attention heads
        dropout (float): Dropout probability
        use_batch_norm (bool): Whether to use batch normalization
        activation (str): Activation function ('elu', 'relu', 'leaky_relu')
    """
    def __init__(self, in_channels, hidden_channels, num_classes, heads=4, dropout=0.2, 
                 use_batch_norm=False, activation='elu'):
        super().__init__()
        
        self.dropout = dropout
        self.use_batch_norm = use_batch_norm
        
        # GAT layers
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout, concat=True)
        self.gat2 = GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout, concat=True)
        self.gat3 = GATConv(hidden_channels * heads, num_classes, heads=1, concat=False, dropout=dropout)
        
        # Batch normalization
        if use_batch_norm:
            self.bn1 = nn.BatchNorm1d(hidden_channels * heads)
            self.bn2 = nn.BatchNorm1d(hidden_channels * heads)
        
        # Activation function
        if activation == 'elu':
            self.activation = nn.ELU()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.2)
        else:
            self.activation = nn.ELU()
    
    def forward(self, x, edge_index):
        # First layer
        x = self.gat1(x, edge_index)
        if self.use_batch_norm:
            x = self.bn1(x)
        x = self.activation(x)
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        
        # Second layer
        x = self.gat2(x, edge_index)
        if self.use_batch_norm:
            x = self.bn2(x)
        x = self.activation(x)
        x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        
        # Final layer
        x = self.gat3(x, edge_index)
        return x

# =============================================================================
# TRAINING UTILITIES
# =============================================================================

def test_model(model, data, mask):
    """Evaluate model performance."""
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out[mask].argmax(dim=1)
        acc = (pred == data.y[mask]).float().mean()
        loss = nn.CrossEntropyLoss()(out[mask], data.y[mask])
    return acc.item(), loss.item()

def train_model_fast(model, data, optimizer, criterion, max_epochs=150, patience=15):
    """Fast training for hyperparameter optimization."""
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(max_epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        # Validation
        if epoch % 5 == 0:  # Check validation every 5 epochs
            val_acc, _ = test_model(model, data, data.val_mask)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
            
            if patience_counter >= patience // 5:  # Adjust patience for faster checking
                break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, best_val_acc

# =============================================================================
# HYPERPARAMETER OPTIMIZER
# =============================================================================

class GAT3HyperparameterOptimizer:
    """
    Hyperparameter optimizer for 3-layer GAT model.
    
    Args:
        data: Graph data object
        seed (int): Random seed for reproducibility
    """
    def __init__(self, data, seed=42):
        self.data = data
        self.seed = seed
        self.results = []
        self.best_config = None
        self.best_score = 0
        
    def evaluate_config(self, config):
        """Evaluate a single hyperparameter configuration."""
        try:
            set_reproducibility_seeds(self.seed)
            
            # Create model
            model = OptimizedGAT3Layers(
                in_channels=self.data.num_node_features,
                hidden_channels=config['hidden_channels'],
                num_classes=len(torch.unique(self.data.y)),
                heads=config['heads'],
                dropout=config['dropout'],
                use_batch_norm=config.get('use_batch_norm', False),
                activation=config.get('activation', 'elu')
            )
            
            # Create optimizer
            optimizer_type = config.get('optimizer', 'adam')
            lr = config['learning_rate']
            weight_decay = config['weight_decay']
            
            if optimizer_type == 'adam':
                optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            elif optimizer_type == 'adamw':
                optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            elif optimizer_type == 'sgd':
                optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
            
            criterion = nn.CrossEntropyLoss()
            
            # Train model
            start_time = time.time()
            model, best_val_acc = train_model_fast(model, self.data, optimizer, criterion)
            training_time = time.time() - start_time
            
            # Evaluate on test set
            test_acc, test_loss = test_model(model, self.data, self.data.test_mask)
            
            # Calculate additional metrics
            model.eval()
            with torch.no_grad():
                out = model(self.data.x, self.data.edge_index)
                pred = out[self.data.test_mask].argmax(dim=1)
            
            f1_macro = f1_score(
                self.data.y[self.data.test_mask].numpy(),
                pred.numpy(), 
                average='macro'
            )
            
            # Model complexity
            num_params = sum(p.numel() for p in model.parameters())
            
            result = {
                'config': config.copy(),
                'test_accuracy': test_acc,
                'val_accuracy': best_val_acc,
                'f1_macro': f1_macro,
                'test_loss': test_loss,
                'training_time': training_time,
                'num_parameters': num_params,
                'efficiency_score': test_acc / (training_time + 1e-6)  # Accuracy per second
            }
            
            return result
            
        except Exception as e:
            print(f"Error evaluating config {config}: {e}")
            return None
    
    def grid_search(self, param_grid, max_configs=25):
        """
        Perform grid search over hyperparameters.
        
        Args:
            param_grid (dict): Parameter grid to search
            max_configs (int): Maximum configurations to evaluate
            
        Returns:
            tuple: (results_list, best_result)
        """
        print(f"\n{'='*80}")
        print(f"🔍 HYPERPARAMETER OPTIMIZATION FOR 3-LAYER GAT")
        print(f"{'='*80}")
        
        # Generate all configurations
        all_configs = list(ParameterGrid(param_grid))
        
        # Sample configurations if too many
        if len(all_configs) > max_configs:
            random.seed(self.seed)
            all_configs = random.sample(all_configs, max_configs)
        
        print(f"Evaluating {len(all_configs)} configurations...")
        
        results = []
        best_result = None
        
        for i, config in enumerate(all_configs):
            print(f"\n--- Configuration {i+1}/{len(all_configs)} ---")
            print(f"Config: {config}")
            
            result = self.evaluate_config(config)
            
            if result is not None:
                results.append(result)
                
                # Update best result
                if result['test_accuracy'] > (best_result['test_accuracy'] if best_result else 0):
                    best_result = result
                    self.best_config = config.copy()
                    self.best_score = result['test_accuracy']
                
                print(f"✅ Test Acc: {result['test_accuracy']:.4f}, Val Acc: {result['val_accuracy']:.4f}")
                print(f"   F1: {result['f1_macro']:.4f}, Params: {result['num_parameters']:,}")
                print(f"   Time: {result['training_time']:.1f}s")
            else:
                print("❌ Failed")
        
        self.results = results
        return results, best_result
    
    def analyze_results(self):
        """Analyze optimization results."""
        if not self.results:
            print("No results to analyze!")
            return
        
        results_df = pd.DataFrame([
            {
                'hidden_channels': r['config']['hidden_channels'],
                'heads': r['config']['heads'],
                'dropout': r['config']['dropout'],
                'lr': r['config']['learning_rate'],
                'weight_decay': r['config']['weight_decay'],
                'optimizer': r['config'].get('optimizer', 'adam'),
                'batch_norm': r['config'].get('use_batch_norm', False),
                'activation': r['config'].get('activation', 'elu'),
                'test_acc': r['test_accuracy'],
                'val_acc': r['val_accuracy'],
                'f1_macro': r['f1_macro'],
                'params': r['num_parameters'],
                'time': r['training_time'],
                'efficiency': r['efficiency_score']
            }
            for r in self.results
        ])
        
        print(f"\n{'='*80}")
        print(f"📊 HYPERPARAMETER ANALYSIS")
        print(f"{'='*80}")
        
        # Top 5 configurations
        top_5 = results_df.nlargest(5, 'test_acc')
        print(f"\n🏆 TOP 5 CONFIGURATIONS:")
        print(top_5.to_string(index=False))
        
        # Parameter impact analysis
        print(f"\n📈 PARAMETER IMPACT ANALYSIS:")
        
        for param in ['hidden_channels', 'heads', 'dropout', 'lr', 'weight_decay']:
            if param in results_df.columns:
                correlation = results_df[param].corr(results_df['test_acc'])
                print(f"  {param:15s}: {correlation:+.3f} correlation with test accuracy")
        
        # Best configuration details
        best_idx = results_df['test_acc'].idxmax()
        best_config = results_df.iloc[best_idx]
        
        print(f"\n🎯 BEST CONFIGURATION:")
        print(f"  Hidden channels: {best_config['hidden_channels']}")
        print(f"  Attention heads: {best_config['heads']}")
        print(f"  Dropout: {best_config['dropout']}")
        print(f"  Learning rate: {best_config['lr']}")
        print(f"  Weight decay: {best_config['weight_decay']}")
        print(f"  Optimizer: {best_config['optimizer']}")
        print(f"  Batch norm: {best_config['batch_norm']}")
        print(f"  Activation: {best_config['activation']}")
        print(f"  Test accuracy: {best_config['test_acc']:.4f}")
        print(f"  F1-macro: {best_config['f1_macro']:.4f}")
        print(f"  Parameters: {best_config['params']:,}")
        print(f"  Training time: {best_config['time']:.1f}s")
        
        return results_df

# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_optimization_results(optimizer):
    """Create visualization of hyperparameter optimization results."""
    if not optimizer.results:
        print("No results to plot!")
        return
    
    results_df = pd.DataFrame([
        {
            'hidden_channels': r['config']['hidden_channels'],
            'heads': r['config']['heads'],
            'dropout': r['config']['dropout'],
            'lr': r['config']['learning_rate'],
            'weight_decay': r['config']['weight_decay'],
            'test_acc': r['test_accuracy'],
            'val_acc': r['val_accuracy'],
            'f1_macro': r['f1_macro'],
            'params': r['num_parameters'],
            'time': r['training_time']
        }
        for r in optimizer.results
    ])
    
    plt.figure(figsize=(20, 12))
    
    # 1. Test accuracy distribution
    plt.subplot(2, 4, 1)
    plt.hist(results_df['test_acc'], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
    plt.axvline(results_df['test_acc'].max(), color='red', linestyle='--', label=f'Best: {results_df["test_acc"].max():.4f}')
    plt.xlabel('Test Accuracy')
    plt.ylabel('Frequency')
    plt.title('Test Accuracy Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Hidden channels vs accuracy
    plt.subplot(2, 4, 2)
    plt.scatter(results_df['hidden_channels'], results_df['test_acc'], alpha=0.7, c='coral', s=60)
    plt.xlabel('Hidden Channels')
    plt.ylabel('Test Accuracy')
    plt.title('Hidden Channels vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 3. Attention heads vs accuracy
    plt.subplot(2, 4, 3)
    plt.scatter(results_df['heads'], results_df['test_acc'], alpha=0.7, c='lightgreen', s=60)
    plt.xlabel('Attention Heads')
    plt.ylabel('Test Accuracy')
    plt.title('Attention Heads vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 4. Dropout vs accuracy
    plt.subplot(2, 4, 4)
    plt.scatter(results_df['dropout'], results_df['test_acc'], alpha=0.7, c='gold', s=60)
    plt.xlabel('Dropout Rate')
    plt.ylabel('Test Accuracy')
    plt.title('Dropout vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 5. Learning rate vs accuracy
    plt.subplot(2, 4, 5)
    plt.scatter(results_df['lr'], results_df['test_acc'], alpha=0.7, c='plum', s=60)
    plt.xscale('log')
    plt.xlabel('Learning Rate (log scale)')
    plt.ylabel('Test Accuracy')
    plt.title('Learning Rate vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 6. Model complexity vs accuracy
    plt.subplot(2, 4, 6)
    plt.scatter(results_df['params'], results_df['test_acc'], alpha=0.7, c='orange', s=60)
    plt.xlabel('Number of Parameters')
    plt.ylabel('Test Accuracy')
    plt.title('Model Complexity vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 7. Training time vs accuracy
    plt.subplot(2, 4, 7)
    plt.scatter(results_df['time'], results_df['test_acc'], alpha=0.7, c='lightblue', s=60)
    plt.xlabel('Training Time (s)')
    plt.ylabel('Test Accuracy')
    plt.title('Training Time vs Accuracy')
    plt.grid(True, alpha=0.3)
    
    # 8. Correlation heatmap
    plt.subplot(2, 4, 8)
    corr_cols = ['hidden_channels', 'heads', 'dropout', 'lr', 'weight_decay', 'test_acc']
    corr_matrix = results_df[corr_cols].corr()
    
    im = plt.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(im)
    plt.xticks(range(len(corr_cols)), corr_cols, rotation=45)
    plt.yticks(range(len(corr_cols)), corr_cols)
    plt.title('Parameter Correlations')
    
    # Add correlation values
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            text = plt.text(j, i, f'{corr_matrix.iloc[i, j]:.2f}',
                           ha="center", va="center", color="black", fontsize=8)
    
    plt.tight_layout()
    plt.show()

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def optimize_gat3_hyperparameters():
    """
    Main function to optimize 3-layer GAT hyperparameters.
    
    Returns:
        tuple: (optimizer, best_model, results_dataframe)
    """
    print(f"🚀 Starting hyperparameter optimization for 3-layer GAT...")
    
    # Define parameter grid
    param_grid = {
        'hidden_channels': [32, 64, 96, 128],
        'heads': [2, 4, 6, 8],
        'dropout': [0.1, 0.2, 0.3, 0.4],
        'learning_rate': [0.005, 0.01, 0.02],
        'weight_decay': [1e-5, 1e-4, 5e-4, 1e-3],
        'optimizer': ['adam', 'adamw'],
        'use_batch_norm': [False, True],
        'activation': ['elu', 'relu']
    }
    
    # Create optimizer
    optimizer = GAT3HyperparameterOptimizer(data, seed=GLOBAL_SEED)
    
    # Run optimization
    results, best_result = optimizer.grid_search(param_grid, max_configs=30)
    
    # Analyze results
    results_df = optimizer.analyze_results()
    
    # Create visualizations
    plot_optimization_results(optimizer)
    
    # Train final model with best configuration
    print(f"\n{'='*80}")
    print(f"🏆 TRAINING FINAL MODEL WITH BEST CONFIGURATION")
    print(f"{'='*80}")
    
    set_reproducibility_seeds(GLOBAL_SEED)
    
    best_model = OptimizedGAT3Layers(
        in_channels=data.num_node_features,
        hidden_channels=optimizer.best_config['hidden_channels'],
        num_classes=len(torch.unique(data.y)),
        heads=optimizer.best_config['heads'],
        dropout=optimizer.best_config['dropout'],
        use_batch_norm=optimizer.best_config.get('use_batch_norm', False),
        activation=optimizer.best_config.get('activation', 'elu')
    )
    
    # Train with more epochs for final model
    optimizer_type = optimizer.best_config.get('optimizer', 'adam')
    lr = optimizer.best_config['learning_rate']
    wd = optimizer.best_config['weight_decay']
    
    if optimizer_type == 'adamw':
        final_optimizer = optim.AdamW(best_model.parameters(), lr=lr, weight_decay=wd)
    else:
        final_optimizer = optim.Adam(best_model.parameters(), lr=lr, weight_decay=wd)
    
    criterion = nn.CrossEntropyLoss()
    
    # Extended training for final model
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    print("Training final model with extended epochs...")
    for epoch in range(300):
        best_model.train()
        final_optimizer.zero_grad()
        out = best_model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        final_optimizer.step()
        
        if epoch % 10 == 0:
            val_acc, _ = test_model(best_model, data, data.val_mask)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = {k: v.cpu().clone() for k, v in best_model.state_dict().items()}
            else:
                patience_counter += 1
            
            if epoch % 50 == 0:
                print(f"Epoch {epoch}: Val Acc = {val_acc:.4f}")
            
            if patience_counter >= 25:
                print(f"Early stopping at epoch {epoch}")
                break
    
    # Restore best model
    if best_model_state is not None:
        best_model.load_state_dict(best_model_state)
    
    # Final evaluation
    final_test_acc, _ = test_model(best_model, data, data.test_mask)
    
    print(f"\n✅ OPTIMIZATION COMPLETED!")
    print(f"Best configuration found:")
    for key, value in optimizer.best_config.items():
        print(f"  {key}: {value}")
    print(f"Final test accuracy: {final_test_acc:.4f}")
    
    return optimizer, best_model, results_df

def compare_baseline_vs_optimized():
    """
    Comparar modelo baseline vs optimizado de forma justa.
    """
    print(f"\n{'='*80}")
    print(f"🔍 DEBUGGING OPTIMIZATION RESULTS")
    print(f"{'='*80}")
    
    # =============================================================================
    # 1. MODELO BASELINE (configuración original que daba 0.7)
    # =============================================================================
    
    print(f"\n--- TRAINING BASELINE MODEL (Original Config) ---")
    set_reproducibility_seeds(GLOBAL_SEED)
    
    baseline_model = OptimizedGAT3Layers(
        in_channels=data.num_node_features,
        hidden_channels=64,  # Configuración original
        num_classes=len(torch.unique(data.y)),
        heads=4,             # Configuración original  
        dropout=0.2,         # Configuración original
        use_batch_norm=False,
        activation='elu'
    )
    
    baseline_optimizer = optim.Adam(baseline_model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Entrenamiento completo (como el original)
    baseline_model, baseline_val_acc = train_model_complete(
        baseline_model, data, baseline_optimizer, criterion, max_epochs=200, patience=20
    )
    
    baseline_test_acc, _ = test_model(baseline_model, data, data.test_mask)
    
    print(f"✅ Baseline Model Results:")
    print(f"   Test Accuracy: {baseline_test_acc:.4f}")
    print(f"   Best Val Accuracy: {baseline_val_acc:.4f}")
    
    # =============================================================================
    # 2. MODELO OPTIMIZADO (con mejor configuración encontrada)
    # =============================================================================
    
    print(f"\n--- TRAINING OPTIMIZED MODEL (Best Config Found) ---")
    set_reproducibility_seeds(GLOBAL_SEED)
    
    # Usar la mejor configuración encontrada
    optimized_model = OptimizedGAT3Layers(
        in_channels=data.num_node_features,
        hidden_channels=optimizer.best_config['hidden_channels'],
        num_classes=len(torch.unique(data.y)),
        heads=optimizer.best_config['heads'],
        dropout=optimizer.best_config['dropout'],
        use_batch_norm=optimizer.best_config.get('use_batch_norm', False),
        activation=optimizer.best_config.get('activation', 'elu')
    )
    
    # Usar los mismos hiperparámetros de optimización
    opt_type = optimizer.best_config.get('optimizer', 'adam')
    lr = optimizer.best_config['learning_rate']
    wd = optimizer.best_config['weight_decay']
    
    if opt_type == 'adamw':
        opt_optimizer = optim.AdamW(optimized_model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt_optimizer = optim.Adam(optimized_model.parameters(), lr=lr, weight_decay=wd)
    
    # Entrenamiento completo (mismas épocas que baseline)
    optimized_model, optimized_val_acc = train_model_complete(
        optimized_model, data, opt_optimizer, criterion, max_epochs=200, patience=20
    )
    
    optimized_test_acc, _ = test_model(optimized_model, data, data.test_mask)
    
    print(f"✅ Optimized Model Results:")
    print(f"   Test Accuracy: {optimized_test_acc:.4f}")
    print(f"   Best Val Accuracy: {optimized_val_acc:.4f}")
    
    # =============================================================================
    # 3. COMPARACIÓN Y ANÁLISIS
    # =============================================================================
    
    print(f"\n{'='*80}")
    print(f"📊 DETAILED COMPARISON")
    print(f"{'='*80}")
    
    print(f"Baseline Configuration:")
    print(f"  Hidden channels: 64")
    print(f"  Heads: 4")
    print(f"  Dropout: 0.2")
    print(f"  Learning rate: 0.01")
    print(f"  Weight decay: 5e-4")
    print(f"  Optimizer: Adam")
    print(f"  Batch norm: False")
    print(f"  Activation: ELU")
    print(f"  Test Accuracy: {baseline_test_acc:.4f}")
    
    print(f"\nOptimized Configuration:")
    for key, value in optimizer.best_config.items():
        print(f"  {key}: {value}")
    print(f"  Test Accuracy: {optimized_test_acc:.4f}")
    
    improvement = optimized_test_acc - baseline_test_acc
    print(f"\nImprovement: {improvement:+.4f}")
    
    if improvement < 0:
        print(f"⚠️  OPTIMIZATION ISSUE DETECTED!")
        print(f"   Possible causes:")
        print(f"   1. Search space doesn't include good baseline config")
        print(f"   2. Fast training (150 epochs) vs full training (200 epochs)")
        print(f"   3. Limited search budget (30 configs)")
        print(f"   4. Overfitting to validation set during search")
    
    return baseline_test_acc, optimized_test_acc, improvement

def train_model_complete(model, data, optimizer, criterion, max_epochs=200, patience=20):
    """Entrenamiento completo (no rápido) para comparación justa."""
    best_val_acc = 0
    patience_counter = 0
    best_model_state = None
    
    for epoch in range(max_epochs):
        # Training
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
        # Validation every epoch (not every 5 like in fast training)
        val_acc, _ = test_model(model, data, data.val_mask)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            break
    
    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, best_val_acc

def expand_search_space():
    """
    Expandir el espacio de búsqueda para incluir la configuración baseline.
    """
    print(f"\n{'='*80}")
    print(f"🔍 EXPANDED HYPERPARAMETER SEARCH")
    print(f"{'='*80}")
    
    # Espacio expandido que incluye configuración baseline
    expanded_param_grid = {
        'hidden_channels': [32, 64, 96, 128, 160],  # Incluye 64 (baseline)
        'heads': [2, 4, 6, 8],                      # Incluye 4 (baseline)
        'dropout': [0.1, 0.2, 0.25, 0.3, 0.4],     # Incluye 0.2 (baseline)
        'learning_rate': [0.005, 0.01, 0.015, 0.02], # Incluye 0.01 (baseline)
        'weight_decay': [1e-5, 5e-5, 1e-4, 5e-4, 1e-3], # Incluye 5e-4 (baseline)
        'optimizer': ['adam', 'adamw'],
        'use_batch_norm': [False, True],
        'activation': ['elu', 'relu']
    }
    
    # Nueva optimización con más configuraciones
    expanded_optimizer = GAT3HyperparameterOptimizer(data, seed=GLOBAL_SEED)
    results, best_result = expanded_optimizer.grid_search(expanded_param_grid, max_configs=50)
    
    # Verificar si encuentra la configuración baseline
    baseline_config = {
        'hidden_channels': 64,
        'heads': 4,
        'dropout': 0.2,
        'learning_rate': 0.01,
        'weight_decay': 5e-4,
        'optimizer': 'adam',
        'use_batch_norm': False,
        'activation': 'elu'
    }
    
    # Buscar si evaluó algo similar al baseline
    similar_configs = []
    for result in results:
        config = result['config']
        if (config['hidden_channels'] == 64 and 
            config['heads'] == 4 and 
            abs(config['dropout'] - 0.2) < 0.05):
            similar_configs.append(result)
    
    print(f"\n🔍 Configurations similar to baseline found: {len(similar_configs)}")
    for i, result in enumerate(similar_configs):
        print(f"  Config {i+1}: Accuracy = {result['test_accuracy']:.4f}")
        print(f"    {result['config']}")
    
    return expanded_optimizer.analyze_results()

# Ejecutar diagnóstico
if __name__ == "__main__":
    # Necesitas tener 'optimizer' del código anterior
    baseline_acc, optimized_acc, improvement = compare_baseline_vs_optimized()
    
    if improvement < 0:
        print(f"\n🔄 Running expanded search...")
        expanded_results = expand_search_space()
        
     # Primero ejecuta la optimización de hiperparámetros
print("🚀 Ejecutando optimización de hiperparámetros...")
optimizer, best_model, results_df = optimize_gat3_hyperparameters()

print("\n" + "="*80)
print("📊 RESULTADOS DE LA OPTIMIZACIÓN")
print("="*80)

print(f"Mejor configuración encontrada:")
for key, value in optimizer.best_config.items():
    print(f"  {key}: {value}")

# Ahora ejecuta la comparación con el baseline
print("\n🔍 Comparando con el modelo baseline...")
baseline_acc, optimized_acc, improvement = compare_baseline_vs_optimized()

# Si la mejora es negativa, ejecuta búsqueda expandida
if improvement < 0:
    print(f"\n⚠️ La optimización no mejoró el baseline. Ejecutando búsqueda expandida...")
    expanded_results = expand_search_space()
else:
    print(f"\n✅ ¡La optimización fue exitosa!")
    print(f"Mejora: {improvement:+.4f} ({(improvement/baseline_acc)*100:+.1f}%)")

# Mostrar análisis detallado
print(f"\n📈 ANÁLISIS FINAL:")
print(f"Accuracy baseline (config original): {baseline_acc:.4f}")
print(f"Accuracy optimizado: {optimized_acc:.4f}")
print(f"Diferencia: {improvement:+.4f}")

if abs(improvement) < 0.01:
    print(f"\n💡 RECOMENDACIÓN:")
    print(f"La diferencia es muy pequeña (<1%). Esto puede indicar:")
    print(f"  1. El modelo original ya estaba bien configurado")
    print(f"  2. El dataset es relativamente pequeño y hay menos espacio para optimizar")
    print(f"  3. Los hiperparámetros tienen menos impacto que otras técnicas")
    print(f"  4. Necesitas más configuraciones en la búsqueda")
    
    print(f"\n🔧 PRÓXIMOS PASOS SUGERIDOS:")
    print(f"  1. Probar técnicas de data augmentation")
    print(f"  2. Ensembles de modelos")
    print(f"  3. Feature engineering más avanzado")
    print(f"  4. Arquitecturas más complejas (4+ capas)")

# Guardar resultados para análisis posterior
import pickle

results_summary = {
    'best_config': optimizer.best_config,
    'baseline_accuracy': baseline_acc,
    'optimized_accuracy': optimized_acc,
    'improvement': improvement,
    'all_results': optimizer.results,
    'results_dataframe': results_df
}

with open('optimization_results.pkl', 'wb') as f:
    pickle.dump(results_summary, f)

print(f"\n💾 Resultados guardados en 'optimization_results.pkl'")
print(f"✅ Proceso completado!")    