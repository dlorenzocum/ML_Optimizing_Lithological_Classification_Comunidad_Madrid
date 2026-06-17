import pandas as pd
import matplotlib.pyplot as plt
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, LabelBinarizer, LabelEncoder
import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedShuffleSplit, train_test_split
import seaborn as sns
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression 
from sklearn.svm import LinearSVC, SVC
from matplotlib.cm import get_cmap

from helpers import  DataFrameSelector, calculate_roc_auc, evaluacion_logistica, guardar_grafica, matriz_confusion, optimizar_grid, optimizar_rand, plot_roc_auc, representar_CDF, representar_martriz_correlacion, representar_matrices, representar_metales, representar_roc_auc
import scienceplots
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier

from scipy.stats import uniform, randint
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif, RFE, RFECV
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
plt.style.use(['science','ieee', 'grid'])
pd.set_option('future.no_silent_downcasting', True)

#%%
exec(open('helpers.py').read())

#%%
#Importación de datos
datos = pd.read_csv('data/final_Coordenadasl.csv', index_col=0)

datos = datos.reset_index() # creo índices únicos para cada dato:

datos.replace('< .1', 0, inplace=True) # Reemplazo los valores '< .1' por 0
print(datos.dtypes)

# %%

# %%
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42) 
for train_index, test_index in split.split(datos, datos["Litología"]): 
    strat_train_set = datos.loc[train_index] 
    strat_test_set = datos.loc[test_index]

train_set_no_stra, test_set_no_strat  = train_test_split(datos, test_size=0.2, random_state=42)

# A partir de aquí uso como datos una copia del strat_train_set para evitar lios:

#%% 
# CDF representación para ver si el split es representativo.
representar_CDF(strat_train_set["Litología"], strat_test_set["Litología"], '1')
representar_CDF(train_set_no_stra["Litología"], test_set_no_strat["Litología"], '2')

datos_train_labels = strat_train_set["Litología"]
datos_test_labels = strat_test_set["Litología"]

for set in (strat_train_set, strat_test_set):  # Elimino los labels que no necesito.
    set.drop([ 'X', 'Y','Secuencia', 'Ref. IGME', 'Localización', 'Etiqueta', 'Litología'], axis=1, inplace=True)


datos_train = strat_train_set
datos_test = strat_test_set

# %%
# Matriz de correlaciónç
# Correlación entre los datos

corr_matrix = datos_train.corr()
representar_martriz_correlacion(corr_matrix)

# %% 
# Label encoder
encoder = LabelEncoder()
datos_train_labels_encoder = encoder.fit_transform(datos_train_labels)
datos_test_labels_encoder = encoder.fit_transform(datos_test_labels)

#%%
# Pasar el DATAFRAME a numpy

num_attribs = ['Ag', 'Al', 'As', 'Au', 'Ba', 'Bi', 'Ca', 'Cd', 'Co', 
               'Cr', 'Cu', 'Fe', 'Ga', 'Hg', 'K', 'La', 'Mg', 'Mn', 'Mo', 
               'Na', 'Ni', 'P', 'Pb', 'Sb', 'Sc', 'Se', 'Sr', 'Th', 
               'Ti', 'Tl', 'U', 'V', 'Zn']

num_pipeline = Pipeline([ ('selector', DataFrameSelector(num_attribs)),
                           ('std_scaler', StandardScaler(with_mean=False)) ]) 

num_pipeline_2 = Pipeline([('selector', DataFrameSelector(num_attribs))]) 

datos_train_prepared = num_pipeline.fit_transform(datos_train)
datos_train_prepared_ns = num_pipeline_2.fit_transform(datos_train)
datos_test_prepared = num_pipeline.fit_transform(datos_test)
datos_test_prepared_ns = num_pipeline_2.fit_transform(datos_test)


#%% 
# Datos para el ajuste:

x = datos_train_prepared
y = datos_train_labels_encoder
x_test = datos_test_prepared
y_test = datos_test_labels_encoder

binarizer = LabelBinarizer()
y_train_binarized = binarizer.fit_transform(y)
y_test_binarized = binarizer.transform(y_test)


#%%
# Logistic Regression

modelos_probados = {
    'softmax_reg' : LogisticRegression(multi_class="multinomial",solver="lbfgs",  max_iter=15000),
    'svm_clf': SVC(kernel='linear', random_state=42, probability=True),
    'rnd_clf': RandomForestClassifier(n_estimators=500, random_state=42),
}

dict_resultados = {}
matrices_confusion = {}
fpr= {}
tpr = {}
roc_auc = {}

for name, model in modelos_probados.items():
    print(f"Training {name}...")
    model.fit(x, y)
    dict_resultados[name] = evaluacion_logistica(model, x_test, y_test)
    matrices_confusion[name] = matriz_confusion(model, x_test, y_test, encoder)
    fpr[name], tpr[name], roc_auc[name] = calculate_roc_auc(model, x, y_train_binarized, x_test, y_test_binarized)
#%%
#%%
voting_clf = VotingClassifier(
    estimators=[(name, model) for name, model in modelos_probados.items()],
    voting='soft'
)

voting_clf.fit(x, y)
dict_resultados['voting_clf'] = evaluacion_logistica(voting_clf, x_test, y_test)
matrices_confusion['voting_clf'] = matriz_confusion(voting_clf, x_test, y_test, encoder)
representar_matrices(3, 2, matrices_confusion, cmap='Blues', vmin=0, vmax=1, label_encoder=encoder, filename='matirx')
# Resúmenes

# %%
# optimizacion

param_grid = {
    'svm_clf': {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto'],
        'probability': [True]
    },
    'softmax_reg': {
        'C': [0.01, 0.1, 1, 10, 100],
        'solver': ['lbfgs', 'newton-cg', 'sag', 'saga'],
        'max_iter': [100, 500, 1000, 15000],
        'penalty': ['l2', 'none'],
        'tol': [1e-4, 1e-3, 1e-2]
    },
    'rnd_clf': {
        'n_estimators': [100, 500, 1000],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10]
    },
 
}

optimizacion = { i: optimizar_grid(modelos_probados[i], x, y, param_grid[i]) for i in modelos_probados.keys()}
#%%
# Evaluar los mejores modelos
matriz_confusion_optimizada = dict()
dict_resultados_optimizados = dict()

best_params = {name: best_params for name, best_params in optimizacion.items()}
print("Best parameters found:")
for name, params in best_params.items():
    print(f"{name}: {params}")
    
for name, best_params in optimizacion.items():
    print(f"Training {name} with best parameters...")
    model = modelos_probados[name]
    model.set_params(**best_params)
    model.fit(x, y)
    dict_resultados_optimizados[name] = evaluacion_logistica(model, x_test, y_test)
    matriz_confusion_optimizada[name] = matriz_confusion(model, x_test, y_test, encoder)
    fpr, tpr, roc_auc = calculate_roc_auc(model, x, y_train_binarized, x_test, y_test_binarized)
#%%
# Representar las matrices de confusión optimizadas
representar_matrices(3, 1, matriz_confusion_optimizada, cmap='Blues', vmin=0, vmax=1, label_encoder=encoder, 
                     filename='matrices_optimizadas')

# Imprimir los resultados optimizados
print(dict_resultados_optimizados)

# %%
resultados_final= pd.DataFrame(dict_resultados_optimizados)
resultados_final.to_csv('resultados_metales.csv')


# ANÁLISIS DE IMPORTANCIA DE CARACTERÍSTICAS - REDUCCIÓN DE METALES


print(f"\n=== ANÁLISIS DE IMPORTANCIA DE CARACTERÍSTICAS ===")
print(f"Características originales: {len(num_attribs)} metales")

# 1. IMPORTANCIA BASADA EN RANDOM FOREST
print(f"\n1. ANÁLISIS CON RANDOM FOREST...")

# Entrenar Random Forest para obtener importancias
rf_importance = RandomForestClassifier(n_estimators=500, random_state=42)
rf_importance.fit(x, y)

# Obtener importancias
feature_importances_rf = rf_importance.feature_importances_
importance_rf_df = pd.DataFrame({
    'Metal': num_attribs,
    'Importance': feature_importances_rf,
    'Method': 'Random Forest'
}).sort_values('Importance', ascending=False)

print("Top 10 metales más importantes (Random Forest):")
for i, row in importance_rf_df.head(10).iterrows():
    print(f"  {row['Metal']}: {row['Importance']:.4f}")

# 2. IMPORTANCIA POR PERMUTACIÓN (más robusta)
print(f"\n2. ANÁLISIS POR PERMUTACIÓN...")

perm_importance = permutation_importance(
    rf_importance, x, y, 
    n_repeats=10, 
    random_state=42, 
    scoring='accuracy'
)

importance_perm_df = pd.DataFrame({
    'Metal': num_attribs,
    'Importance_Mean': perm_importance.importances_mean,
    'Importance_Std': perm_importance.importances_std,
    'Method': 'Permutation'
}).sort_values('Importance_Mean', ascending=False)

print("Top 10 metales más importantes (Permutación):")
for i, row in importance_perm_df.head(10).iterrows():
    print(f"  {row['Metal']}: {row['Importance_Mean']:.4f} ± {row['Importance_Std']:.4f}")

# 3. ANÁLISIS UNIVARIADO (F-score)
print(f"\n3. ANÁLISIS UNIVARIADO (F-SCORE)...")

selector_f = SelectKBest(score_func=f_classif, k='all')
selector_f.fit(x, y)

importance_f_df = pd.DataFrame({
    'Metal': num_attribs,
    'F_Score': selector_f.scores_,
    'Method': 'F-Score'
}).sort_values('F_Score', ascending=False)

print("Top 10 metales más importantes (F-Score):")
for i, row in importance_f_df.head(10).iterrows():
    print(f"  {row['Metal']}: {row['F_Score']:.2f}")

# 4. RECURSIVE FEATURE ELIMINATION (RFE)
print(f"\n4. ELIMINACIÓN RECURSIVA DE CARACTERÍSTICAS...")

# RFE con validación cruzada para encontrar número óptimo
rfe_cv = RFECV(
    estimator=LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=1000),
    step=1,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)
rfe_cv.fit(x, y)

optimal_features = rfe_cv.n_features_
print(f"Número óptimo de características: {optimal_features}")

# Ranking de características por RFE
rfe_ranking_df = pd.DataFrame({
    'Metal': num_attribs,
    'RFE_Ranking': rfe_cv.ranking_,
    'Selected': rfe_cv.support_,
    'Method': 'RFE'
}).sort_values('RFE_Ranking')

print(f"Características seleccionadas por RFE ({optimal_features}):")
selected_metals_rfe = rfe_ranking_df[rfe_ranking_df['Selected']]['Metal'].tolist()
for metal in selected_metals_rfe:
    print(f"  {metal}")

# 5. EVALUACIÓN DE DIFERENTES NÚMEROS DE CARACTERÍSTICAS
print(f"\n5. EVALUACIÓN DE RENDIMIENTO CON DIFERENTES NÚMEROS DE METALES...")

def evaluate_performance_with_k_features(k_values, importance_method='rf'):
    """Evaluar rendimiento con diferentes números de características"""
    
    if importance_method == 'rf':
        sorted_features = importance_rf_df['Metal'].tolist()
    elif importance_method == 'perm':
        sorted_features = importance_perm_df['Metal'].tolist()
    elif importance_method == 'f_score':
        sorted_features = importance_f_df['Metal'].tolist()
    else:
        sorted_features = num_attribs
    
    results = []
    
    for k in k_values:
        if k > len(sorted_features):
            continue
            
        # Seleccionar top k características
        selected_features = sorted_features[:k]
        
        # Crear pipeline con características seleccionadas
        pipeline_k = Pipeline([
            ('selector', DataFrameSelector(selected_features)),
            ('scaler', StandardScaler(with_mean=False))
        ])
        
        # Transformar datos
        x_k = pipeline_k.fit_transform(datos_train)
        x_test_k = pipeline_k.transform(datos_test)
        
        # Entrenar modelo
        model_k = LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=1000)
        model_k.fit(x_k, y)
        
        # Evaluar
        train_score = model_k.score(x_k, y)
        test_score = model_k.score(x_test_k, y_test)
        
        results.append({
            'k_features': k,
            'selected_features': selected_features.copy(),
            'train_accuracy': train_score,
            'test_accuracy': test_score,
            'overfitting': train_score - test_score
        })
        
        print(f"  {k} metales - Train: {train_score:.4f}, Test: {test_score:.4f}, Diff: {train_score-test_score:.4f}")
    
    return results

# Evaluar con diferentes números de características
k_values = [5, 8, 10, 12, 15, 18, 20, 25, 30, len(num_attribs)]

print("\nEvaluando con importancias de Random Forest:")
results_rf = evaluate_performance_with_k_features(k_values, 'rf')

print("\nEvaluando con importancias de Permutación:")
results_perm = evaluate_performance_with_k_features(k_values, 'perm')

print("\nEvaluando con F-Score:")
results_f = evaluate_performance_with_k_features(k_values, 'f_score')

# ...existing code...
# 6. VISUALIZACIÓN COMPLETA
plt.figure(figsize=(20, 15))

# Función auxiliar para obtener top N metales de forma segura
def get_top_metals(df, score_col, n=10):
    """Función auxiliar para obtener top N metales de forma segura"""
    df_sorted = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    return list(df_sorted['Metal'].head(n))

# 6.1 Importancias por método - CORREGIDO
plt.subplot(3, 4, 1)
# Normalizar importancias para comparación
rf_norm = importance_rf_df['Importance'] / importance_rf_df['Importance'].max()
top_15_metals = get_top_metals(importance_rf_df, 'Importance', 15)

bars = plt.barh(range(len(top_15_metals)), 
                [rf_norm[importance_rf_df['Metal'] == metal].iloc[0] for metal in top_15_metals])
plt.yticks(range(len(top_15_metals)), top_15_metals)
plt.xlabel('Importancia Normalizada')
plt.title('Top 15 Metales\n(Random Forest)')
plt.gca().invert_yaxis()

# Colorear barras por importancia
colors = plt.cm.RdYlGn([rf_norm[importance_rf_df['Metal'] == metal].iloc[0] for metal in top_15_metals])
for bar, color in zip(bars, colors):
    bar.set_color(color)

plt.subplot(3, 4, 2)
# Importancias por permutación - CORREGIDO
perm_norm = importance_perm_df['Importance_Mean'] / importance_perm_df['Importance_Mean'].max()
top_15_metals_perm = get_top_metals(importance_perm_df, 'Importance_Mean', 15)

bars2 = plt.barh(range(len(top_15_metals_perm)), 
                 [perm_norm[importance_perm_df['Metal'] == metal].iloc[0] for metal in top_15_metals_perm])
plt.yticks(range(len(top_15_metals_perm)), top_15_metals_perm)
plt.xlabel('Importancia Normalizada')
plt.title('Top 15 Metales\n(Permutación)')
plt.gca().invert_yaxis()

colors2 = plt.cm.RdYlGn([perm_norm[importance_perm_df['Metal'] == metal].iloc[0] for metal in top_15_metals_perm])
for bar, color in zip(bars2, colors2):
    bar.set_color(color)

plt.subplot(3, 4, 3)
# F-Score - CORREGIDO
f_norm = importance_f_df['F_Score'] / importance_f_df['F_Score'].max()
top_15_metals_f = get_top_metals(importance_f_df, 'F_Score', 15)

bars3 = plt.barh(range(len(top_15_metals_f)), 
                 [f_norm[importance_f_df['Metal'] == metal].iloc[0] for metal in top_15_metals_f])
plt.yticks(range(len(top_15_metals_f)), top_15_metals_f)
plt.xlabel('Score Normalizado')
plt.title('Top 15 Metales\n(F-Score)')
plt.gca().invert_yaxis()

colors3 = plt.cm.RdYlGn([f_norm[importance_f_df['Metal'] == metal].iloc[0] for metal in top_15_metals_f])
for bar, color in zip(bars3, colors3):
    bar.set_color(color)
# ...existing code...

# 6.2 Curvas de rendimiento vs número de características
plt.subplot(3, 4, 4)
k_vals_rf = [r['k_features'] for r in results_rf]
test_accs_rf = [r['test_accuracy'] for r in results_rf]
train_accs_rf = [r['train_accuracy'] for r in results_rf]

plt.plot(k_vals_rf, test_accs_rf, 'o-', label='Test Accuracy', linewidth=2, markersize=8)
plt.plot(k_vals_rf, train_accs_rf, 's--', label='Train Accuracy', alpha=0.7)
plt.xlabel('Número de Metales')
plt.ylabel('Accuracy')
plt.title('Rendimiento vs Número de Metales\n(Random Forest Ranking)')
plt.legend()
plt.grid(True, alpha=0.3)

# Marcar el punto óptimo
best_idx = np.argmax(test_accs_rf)
best_k = k_vals_rf[best_idx]
best_acc = test_accs_rf[best_idx]
plt.axvline(x=best_k, color='red', linestyle=':', alpha=0.7)
plt.text(best_k, best_acc + 0.01, f'Óptimo: {best_k}', ha='center', fontweight='bold')

# 6.3 Comparación de métodos
plt.subplot(3, 4, 5)
methods = ['RF', 'Permutation', 'F-Score']
best_accs = [
    max([r['test_accuracy'] for r in results_rf]),
    max([r['test_accuracy'] for r in results_perm]),
    max([r['test_accuracy'] for r in results_f])
]
best_ks = [
    [r['k_features'] for r in results_rf][np.argmax([r['test_accuracy'] for r in results_rf])],
    [r['k_features'] for r in results_perm][np.argmax([r['test_accuracy'] for r in results_perm])],
    [r['k_features'] for r in results_f][np.argmax([r['test_accuracy'] for r in results_f])]
]

bars4 = plt.bar(methods, best_accs, alpha=0.8, color=['lightblue', 'orange', 'lightgreen'])
plt.ylabel('Mejor Test Accuracy')
plt.title('Comparación de Métodos\nde Selección')

for i, (bar, acc, k) in enumerate(zip(bars4, best_accs, best_ks)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
             f'{acc:.3f}\n({k} metales)', ha='center', va='bottom', fontweight='bold')

plt.ylim(min(best_accs) - 0.02, max(best_accs) + 0.03)

# 6.4 Análisis de overfitting
plt.subplot(3, 4, 6)
overfitting_rf = [r['overfitting'] for r in results_rf]
plt.plot(k_vals_rf, overfitting_rf, 'ro-', linewidth=2, markersize=8)
plt.xlabel('Número de Metales')
plt.ylabel('Overfitting (Train - Test)')
plt.title('Análisis de Overfitting')
plt.grid(True, alpha=0.3)
plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)

# 6.5 Heatmap de correlación entre métodos de ranking
plt.subplot(3, 4, 7)
# Crear matriz de rankings
ranking_matrix = np.zeros((len(num_attribs), 3))
for i, metal in enumerate(num_attribs):
    # RF ranking (invertir para que 1 sea el mejor)
    rf_rank = importance_rf_df[importance_rf_df['Metal'] == metal].index[0] + 1
    perm_rank = importance_perm_df[importance_perm_df['Metal'] == metal].index[0] + 1
    f_rank = importance_f_df[importance_f_df['Metal'] == metal].index[0] + 1
    
    ranking_matrix[i] = [rf_rank, perm_rank, f_rank]

# Calcular correlación entre rankings
ranking_df = pd.DataFrame(ranking_matrix, columns=['RF_Rank', 'Perm_Rank', 'F_Rank'])
correlation_matrix = ranking_df.corr()

im = plt.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(im)
plt.xticks(range(3), ['RF', 'Perm', 'F-Score'])
plt.yticks(range(3), ['RF', 'Perm', 'F-Score'])
plt.title('Correlación entre\nMétodos de Ranking')

# Añadir valores de correlación
for i in range(3):
    for j in range(3):
        plt.text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                ha='center', va='center', fontweight='bold')

# ...existing code...
# ...existing code...
# ...existing code...
# 6.6 Consenso entre métodos (metales que aparecen en top 10 de todos) - CORREGIDO
plt.subplot(3, 4, 8)

# Obtener top 10 de cada método usando la función auxiliar
top_10_rf = set(get_top_metals(importance_rf_df, 'Importance', 10))
top_10_perm = set(get_top_metals(importance_perm_df, 'Importance_Mean', 10))
top_10_f = set(get_top_metals(importance_f_df, 'F_Score', 10))

consensus_metals = top_10_rf.intersection(top_10_perm).intersection(top_10_f)
print(f"\nMetales en consenso (top 10 en todos los métodos): {len(consensus_metals)}")
for metal in consensus_metals:
    print(f"  {metal}")

# Crear diagrama de barras para consenso
all_top_metals = top_10_rf.union(top_10_perm).union(top_10_f)
consensus_counts = []
metal_names = []

for metal in all_top_metals:
    count = 0
    if metal in top_10_rf: count += 1
    if metal in top_10_perm: count += 1
    if metal in top_10_f: count += 1
    consensus_counts.append(count)
    metal_names.append(metal)

# Ordenar por consenso
consensus_data = list(zip(metal_names, consensus_counts))
consensus_data.sort(key=lambda x: x[1], reverse=True)
metal_names_sorted = [x[0] for x in consensus_data]
consensus_counts_sorted = [x[1] for x in consensus_data]

colors_consensus = ['red' if c == 3 else 'orange' if c == 2 else 'lightblue' for c in consensus_counts_sorted]
bars5 = plt.barh(range(len(metal_names_sorted)), consensus_counts_sorted, color=colors_consensus, alpha=0.8)
plt.yticks(range(len(metal_names_sorted)), metal_names_sorted)
plt.xlabel('Consenso (Métodos que lo incluyen)')
plt.title('Consenso entre Métodos\n(Top 10)')
plt.gca().invert_yaxis()
# ...existing code...

# 6.7 Tabla de resumen
plt.subplot(3, 4, 9)
plt.axis('off')

# Encontrar la mejor configuración general
best_overall_idx = np.argmax([r['test_accuracy'] for r in results_rf])
best_config = results_rf[best_overall_idx]

summary_text = f"""
RESUMEN DE ANÁLISIS DE CARACTERÍSTICAS

=== CONFIGURACIÓN ÓPTIMA ===
Método: Random Forest Importance
Número de metales: {best_config['k_features']}
Test Accuracy: {best_config['test_accuracy']:.4f}
Reducción: {len(num_attribs) - best_config['k_features']} metales eliminados
Porcentaje reducido: {(len(num_attribs) - best_config['k_features'])/len(num_attribs)*100:.1f}%

=== METALES CONSENSO (3/3) ===
{', '.join(sorted(consensus_metals))}

=== RFE ÓPTIMO ===
Características: {optimal_features}
Método: Validación cruzada

=== CORRELACIONES ===
RF vs Perm: {correlation_matrix.iloc[0,1]:.3f}
RF vs F-Score: {correlation_matrix.iloc[0,2]:.3f}
Perm vs F-Score: {correlation_matrix.iloc[1,2]:.3f}
"""

plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.9))

# Curvas para otros métodos
plt.subplot(3, 4, 10)
k_vals_perm = [r['k_features'] for r in results_perm]
test_accs_perm = [r['test_accuracy'] for r in results_perm]
k_vals_f = [r['k_features'] for r in results_f]
test_accs_f = [r['test_accuracy'] for r in results_f]

plt.plot(k_vals_rf, test_accs_rf, 'o-', label='Random Forest', linewidth=2)
plt.plot(k_vals_perm, test_accs_perm, 's-', label='Permutation', linewidth=2)
plt.plot(k_vals_f, test_accs_f, '^-', label='F-Score', linewidth=2)
plt.xlabel('Número de Metales')
plt.ylabel('Test Accuracy')
plt.title('Comparación de Curvas\nde Rendimiento')
plt.legend()
plt.grid(True, alpha=0.3)

# 6.8 Distribución de importancias
plt.subplot(3, 4, 11)
plt.hist(importance_rf_df['Importance'], bins=15, alpha=0.7, label='RF', color='lightblue')
plt.hist(importance_perm_df['Importance_Mean'], bins=15, alpha=0.7, label='Perm', color='orange')
plt.xlabel('Importancia')
plt.ylabel('Frecuencia')
plt.title('Distribución de\nImportancias')
plt.legend()

# 6.9 Reduction efficiency
plt.subplot(3, 4, 12)
reduction_ratios = [(len(num_attribs) - r['k_features'])/len(num_attribs)*100 for r in results_rf]
efficiency = [r['test_accuracy']/r['k_features'] for r in results_rf]

plt.scatter(reduction_ratios, test_accs_rf, c=k_vals_rf, cmap='viridis', s=100, alpha=0.7)
plt.xlabel('Porcentaje de Reducción (%)')
plt.ylabel('Test Accuracy')
plt.title('Eficiencia de Reducción')
plt.colorbar(label='Número de Metales')

# Marcar punto óptimo
best_reduction = reduction_ratios[best_overall_idx]
plt.scatter([best_reduction], [best_config['test_accuracy']], 
           color='red', s=200, marker='*', label='Óptimo')
plt.legend()

plt.tight_layout()
plt.show()

# 7. CREAR MODELO FINAL CON CARACTERÍSTICAS OPTIMIZADAS
print(f"\n=== MODELO FINAL CON CARACTERÍSTICAS OPTIMIZADAS ===")

# Usar la mejor configuración encontrada
optimal_metals = best_config['selected_features']
print(f"Metales seleccionados ({len(optimal_metals)}):")
for i, metal in enumerate(optimal_metals):
    print(f"  {i+1:2d}. {metal}")

# Pipeline optimizado
optimal_pipeline = Pipeline([
    ('selector', DataFrameSelector(optimal_metals)),
    ('scaler', StandardScaler(with_mean=False))
])

# Datos optimizados
x_optimal = optimal_pipeline.fit_transform(datos_train)
x_test_optimal = optimal_pipeline.transform(datos_test)

print(f"\nDimensiones reducidas:")
print(f"  Original: {x.shape}")
print(f"  Optimizado: {x_optimal.shape}")
print(f"  Reducción: {x.shape[1] - x_optimal.shape[1]} características ({(x.shape[1] - x_optimal.shape[1])/x.shape[1]*100:.1f}%)")

# Entrenar modelos optimizados
print(f"\n=== ENTRENANDO MODELOS CON CARACTERÍSTICAS OPTIMIZADAS ===")

modelos_optimizados = {
    'softmax_reg_opt' : LogisticRegression(multi_class="multinomial", solver="lbfgs", max_iter=15000),
    'svm_clf_opt': SVC(kernel='linear', random_state=42, probability=True),
    'rnd_clf_opt': RandomForestClassifier(n_estimators=500, random_state=42),
}

dict_resultados_opt = {}
matrices_confusion_opt = {}

for name, model in modelos_optimizados.items():
    print(f"Training {name}...")
    model.fit(x_optimal, y)
    dict_resultados_opt[name] = evaluacion_logistica(model, x_test_optimal, y_test)
    matrices_confusion_opt[name] = matriz_confusion(model, x_test_optimal, y_test, encoder)

# Comparar resultados
print(f"\n=== COMPARACIÓN: ORIGINAL vs OPTIMIZADO ===")
print(f"{'Modelo':<20} {'Original':<12} {'Optimizado':<12} {'Diferencia':<12}")
print("-" * 60)

for model_name in ['softmax_reg', 'svm_clf', 'rnd_clf']:
    original_acc = dict_resultados[model_name]['accuracy']
    optimized_acc = dict_resultados_opt[f"{model_name}_opt"]['accuracy']
    diff = optimized_acc - original_acc
    
    print(f"{model_name:<20} {original_acc:<12.4f} {optimized_acc:<12.4f} {diff:<12.4f}")

print(f"\n✅ ANÁLISIS DE IMPORTANCIA DE CARACTERÍSTICAS COMPLETADO")
print(f"Recomendación: Usar {len(optimal_metals)} metales en lugar de {len(num_attribs)}")
print(f"Metales recomendados: {', '.join(optimal_metals[:10])}{'...' if len(optimal_metals) > 10 else ''}")

# Exportar resultados
feature_analysis_results = {
    'optimal_metals': optimal_metals,
    'optimal_k': best_config['k_features'],
    'optimal_accuracy': best_config['test_accuracy'],
    'reduction_percentage': (len(num_attribs) - best_config['k_features'])/len(num_attribs)*100,
    'consensus_metals': list(consensus_metals),
    'rf_importance': importance_rf_df,
    'perm_importance': importance_perm_df,
    'f_score_importance': importance_f_df,
    'performance_curves': results_rf
}

print(f"\nResultados guardados en 'feature_analysis_results' para uso posterior")
#%%
# ANÁLISIS DE COSTO-BENEFICIO DE LA REDUCCIÓN DE CARACTERÍSTICAS

print(f"\n=== ANÁLISIS DE COSTO-BENEFICIO ===")

# Calcular métricas de costo-beneficio
original_features = len(num_attribs)
optimal_features = best_config['k_features']
reduction_count = original_features - optimal_features
reduction_percentage = (reduction_count / original_features) * 100

# Comparar accuracy
baseline_accuracy = max([dict_resultados[model]['accuracy'] for model in dict_resultados.keys()])
optimal_accuracy = best_config['test_accuracy']
accuracy_improvement = optimal_accuracy - baseline_accuracy

print(f"Características originales: {original_features}")
print(f"Características optimizadas: {optimal_features}")
print(f"Reducción absoluta: {reduction_count} metales")
print(f"Reducción relativa: {reduction_percentage:.1f}%")
print(f"Mejora en accuracy: {accuracy_improvement:.4f}")

# Evaluación de si vale la pena
cost_benefit_threshold = 20  # 20% de reducción mínima para considerar beneficioso
accuracy_threshold = 0.005   # 0.5% de mejora mínima

print(f"\n=== EVALUACIÓN ===")
if reduction_percentage < cost_benefit_threshold:
    print(f"❌ REDUCCIÓN NO RECOMENDADA")
    print(f"   Razón: Reducción insuficiente ({reduction_percentage:.1f}% < {cost_benefit_threshold}%)")
    
    if abs(accuracy_improvement) < accuracy_threshold:
        print(f"   Accuracy prácticamente igual ({accuracy_improvement:+.4f})")
    elif accuracy_improvement > 0:
        print(f"   Ligera mejora en accuracy ({accuracy_improvement:+.4f}), pero no justifica la complejidad")
    else:
        print(f"   Ligera pérdida en accuracy ({accuracy_improvement:+.4f})")
        
    print(f"\n💡 RECOMENDACIÓN: Mantener todos los {original_features} metales")
    print(f"   Beneficios:")
    print(f"   - Interpretabilidad: Todos los metales disponibles para análisis")
    print(f"   - Simplicidad: Sin complejidad de selección de características")
    print(f"   - Robustez: Menos riesgo de overfitting al proceso de selección")
    print(f"   - Información completa: No se pierde información potencialmente valiosa")
    
else:
    print(f"✅ REDUCCIÓN RECOMENDADA")
    print(f"   Reducción significativa: {reduction_percentage:.1f}%")
    print(f"   Mejora en accuracy: {accuracy_improvement:+.4f}")

# Análisis adicional: ¿Qué pasaría con reducciones más agresivas?
print(f"\n=== ANÁLISIS DE REDUCCIONES MÁS AGRESIVAS ===")

aggressive_reductions = [5, 8, 10, 15]
print(f"Evaluando rendimiento con menos metales:")

for k in aggressive_reductions:
    if k < len(results_rf):
        result = next((r for r in results_rf if r['k_features'] == k), None)
        if result:
            reduction_pct = (original_features - k) / original_features * 100
            accuracy_change = result['test_accuracy'] - baseline_accuracy
            print(f"  {k:2d} metales ({reduction_pct:4.1f}% reducción): "
                  f"Accuracy = {result['test_accuracy']:.4f} "
                  f"(cambio: {accuracy_change:+.4f})")

# Identificar metales menos importantes que podrían eliminarse
print(f"\n=== METALES MENOS IMPORTANTES ===")
print("Si se decidiera reducir, estos serían los candidatos a eliminar:")

# Obtener ranking promedio de todos los métodos
metal_rankings = {}
for metal in num_attribs:
    rf_rank = importance_rf_df[importance_rf_df['Metal'] == metal].index[0] + 1
    perm_rank = importance_perm_df[importance_perm_df['Metal'] == metal].index[0] + 1
    f_rank = importance_f_df[importance_f_df['Metal'] == metal].index[0] + 1
    avg_rank = (rf_rank + perm_rank + f_rank) / 3
    metal_rankings[metal] = avg_rank

# Ordenar por ranking promedio (peor a mejor)
worst_metals = sorted(metal_rankings.items(), key=lambda x: x[1], reverse=True)

print("Top 10 metales menos importantes (ranking promedio):")
for i, (metal, avg_rank) in enumerate(worst_metals[:10]):
    print(f"  {i+1:2d}. {metal:<3s} (ranking promedio: {avg_rank:.1f})")

# Conclusión final
print(f"\n=== CONCLUSIÓN FINAL ===")
if reduction_percentage < cost_benefit_threshold:
    print(f"🎯 MANTENER TODOS LOS {original_features} METALES")
    print(f"   El análisis muestra que la reducción de características")
    print(f"   no aporta beneficios significativos en este caso.")
    print(f"   Es mejor mantener la información completa.")
    
    recommendation = "keep_all"
else:
    print(f"🎯 PROCEDER CON REDUCCIÓN A {optimal_features} METALES")
    recommendation = "reduce"

# Guardar recomendación en los resultados
feature_analysis_results['recommendation'] = recommendation
feature_analysis_results['cost_benefit_analysis'] = {
    'reduction_percentage': reduction_percentage,
    'accuracy_improvement': accuracy_improvement,
    'threshold_met': reduction_percentage >= cost_benefit_threshold,
    'worst_metals': [metal for metal, rank in worst_metals[:10]]
}

print(f"\n📊 Recomendación guardada en feature_analysis_results['recommendation']")
# ...existing code...
# %%
# ...existing code...
# ANÁLISIS DE COSTO-BENEFICIO DE LA REDUCCIÓN DE CARACTERÍSTICAS

print(f"\n=== ANÁLISIS DE COSTO-BENEFICIO ===")

# Primero definir best_config si no existe
if 'best_config' not in locals():
    # Encontrar la mejor configuración general
    best_overall_idx = np.argmax([r['test_accuracy'] for r in results_rf])
    best_config = results_rf[best_overall_idx]

# Calcular métricas de costo-beneficio
original_features = len(num_attribs)
optimal_features = best_config['k_features']
reduction_count = original_features - optimal_features
reduction_percentage = (reduction_count / original_features) * 100

# Comparar accuracy
baseline_accuracy = max([dict_resultados[model]['accuracy'] for model in dict_resultados.keys()])
optimal_accuracy = best_config['test_accuracy']
accuracy_improvement = optimal_accuracy - baseline_accuracy

print(f"Características originales: {original_features}")
print(f"Características optimizadas: {optimal_features}")
print(f"Reducción absoluta: {reduction_count} metales")
print(f"Reducción relativa: {reduction_percentage:.1f}%")
print(f"Mejora en accuracy: {accuracy_improvement:.4f}")

# Evaluación de si vale la pena
cost_benefit_threshold = 20  # 20% de reducción mínima para considerar beneficioso
accuracy_threshold = 0.005   # 0.5% de mejora mínima

print(f"\n=== EVALUACIÓN ===")
if reduction_percentage < cost_benefit_threshold:
    print(f"❌ REDUCCIÓN NO RECOMENDADA")
    print(f"   Razón: Reducción insuficiente ({reduction_percentage:.1f}% < {cost_benefit_threshold}%)")
    
    if abs(accuracy_improvement) < accuracy_threshold:
        print(f"   Accuracy prácticamente igual ({accuracy_improvement:+.4f})")
    elif accuracy_improvement > 0:
        print(f"   Ligera mejora en accuracy ({accuracy_improvement:+.4f}), pero no justifica la complejidad")
    else:
        print(f"   Ligera pérdida en accuracy ({accuracy_improvement:+.4f})")
        
    print(f"\n💡 RECOMENDACIÓN: Mantener todos los {original_features} metales")
    print(f"   Beneficios:")
    print(f"   - Interpretabilidad: Todos los metales disponibles para análisis")
    print(f"   - Simplicidad: Sin complejidad de selección de características")
    print(f"   - Robustez: Menos riesgo de overfitting al proceso de selección")
    print(f"   - Información completa: No se pierde información potencialmente valiosa")
    
else:
    print(f"✅ REDUCCIÓN RECOMENDADA")
    print(f"   Reducción significativa: {reduction_percentage:.1f}%")
    print(f"   Mejora en accuracy: {accuracy_improvement:+.4f}")

# Análisis adicional: ¿Qué pasaría con reducciones más agresivas?
print(f"\n=== ANÁLISIS DE REDUCCIONES MÁS AGRESIVAS ===")

aggressive_reductions = [5, 8, 10, 15]
print(f"Evaluando rendimiento con menos metales:")

for k in aggressive_reductions:
    if k < len(results_rf):
        result = next((r for r in results_rf if r['k_features'] == k), None)
        if result:
            reduction_pct = (original_features - k) / original_features * 100
            accuracy_change = result['test_accuracy'] - baseline_accuracy
            print(f"  {k:2d} metales ({reduction_pct:4.1f}% reducción): "
                  f"Accuracy = {result['test_accuracy']:.4f} "
                  f"(cambio: {accuracy_change:+.4f})")

# Identificar metales menos importantes que podrían eliminarse
print(f"\n=== METALES MENOS IMPORTANTES ===")
print("Si se decidiera reducir, estos serían los candidatos a eliminar:")

# Obtener ranking promedio de todos los métodos
metal_rankings = {}
for metal in num_attribs:
    rf_rank = importance_rf_df[importance_rf_df['Metal'] == metal].index[0] + 1
    perm_rank = importance_perm_df[importance_perm_df['Metal'] == metal].index[0] + 1
    f_rank = importance_f_df[importance_f_df['Metal'] == metal].index[0] + 1
    avg_rank = (rf_rank + perm_rank + f_rank) / 3
    metal_rankings[metal] = avg_rank

# Ordenar por ranking promedio (peor a mejor)
worst_metals = sorted(metal_rankings.items(), key=lambda x: x[1], reverse=True)

print("Top 10 metales menos importantes (ranking promedio):")
for i, (metal, avg_rank) in enumerate(worst_metals[:10]):
    print(f"  {i+1:2d}. {metal:<3s} (ranking promedio: {avg_rank:.1f})")

# Conclusión final
print(f"\n=== CONCLUSIÓN FINAL ===")
if reduction_percentage < cost_benefit_threshold:
    print(f"🎯 MANTENER TODOS LOS {original_features} METALES")
    print(f"   El análisis muestra que la reducción de características")
    print(f"   no aporta beneficios significativos en este caso.")
    print(f"   Es mejor mantener la información completa.")
    
    recommendation = "keep_all"
else:
    print(f"🎯 PROCEDER CON REDUCCIÓN A {optimal_features} METALES")
    recommendation = "reduce"

# Definir optimal_metals si no existe
if 'optimal_metals' not in locals():
    optimal_metals = best_config['selected_features']

# Verificar que consensus_metals existe
if 'consensus_metals' not in locals():
    # Recalcular consensus_metals si no existe
    top_10_rf = set(get_top_metals(importance_rf_df, 'Importance', 10))
    top_10_perm = set(get_top_metals(importance_perm_df, 'Importance_Mean', 10))
    top_10_f = set(get_top_metals(importance_f_df, 'F_Score', 10))
    consensus_metals = top_10_rf.intersection(top_10_perm).intersection(top_10_f)

# Guardar recomendación en los resultados
feature_analysis_results['recommendation'] = recommendation
feature_analysis_results['cost_benefit_analysis'] = {
    'reduction_percentage': reduction_percentage,
    'accuracy_improvement': accuracy_improvement,
    'threshold_met': reduction_percentage >= cost_benefit_threshold,
    'worst_metals': [metal for metal, rank in worst_metals[:10]]
}

print(f"\n📊 Recomendación guardada en feature_analysis_results['recommendation']")

# %%
# VISUALIZACIÓN DE RESULTADOS EN GRÁFICAS SCATTER

# Datos de los resultados
rf_data = {
    'metales': [5, 8, 10, 12, 15, 18, 20, 25, 30, 33],
    'train': [0.6268, 0.7464, 0.7355, 0.8007, 0.8043, 0.8406, 0.8514, 0.8696, 0.8696, 0.8877],
    'test': [0.5857, 0.6429, 0.6286, 0.6571, 0.6571, 0.6571, 0.6429, 0.6714, 0.7000, 0.7000],
    'diff': [0.0411, 0.1035, 0.1069, 0.1436, 0.1472, 0.1834, 0.2086, 0.1981, 0.1696, 0.1877]
}

perm_data = {
    'metales': [5, 8, 10, 12, 15, 18, 20, 25, 30, 33],
    'train': [0.6014, 0.6594, 0.7246, 0.7862, 0.8152, 0.8225, 0.8333, 0.8659, 0.8841, 0.8877],
    'test': [0.4714, 0.5143, 0.5714, 0.6429, 0.6429, 0.6429, 0.6857, 0.7000, 0.7000, 0.7000],
    'diff': [0.1300, 0.1451, 0.1532, 0.1434, 0.1724, 0.1796, 0.1476, 0.1659, 0.1841, 0.1877]
}

f_score_data = {
    'metales': [5, 8, 10, 12, 15, 18, 20, 25, 30, 33],
    'train': [0.6920, 0.7572, 0.7826, 0.8043, 0.8043, 0.8225, 0.8478, 0.8623, 0.8804, 0.8877],
    'test': [0.5857, 0.6286, 0.6143, 0.6143, 0.6571, 0.6714, 0.6429, 0.6857, 0.7000, 0.7000],
    'diff': [0.1063, 0.1287, 0.1683, 0.1901, 0.1472, 0.1510, 0.2050, 0.1766, 0.1804, 0.1877]
}

# Establecer límites fijos para la escala de colores
OVERFITTING_MIN = 0.04  # Límite inferior fijo
OVERFITTING_MAX = 0.21  # Límite superior fijo

print(f"Escala de overfitting fija: {OVERFITTING_MIN:.2f} - {OVERFITTING_MAX:.2f}")

# Crear figura con 3 subplots
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# 1. Gráfica Random Forest
ax1 = axes[0]
scatter1 = ax1.scatter(rf_data['metales'], rf_data['train'], 
                      c=rf_data['diff'], s=100, alpha=0.7, cmap='Reds', 
                      edgecolors='black', linewidth=1, label='Train Accuracy',
                      vmin=OVERFITTING_MIN, vmax=OVERFITTING_MAX)
ax1.scatter(rf_data['metales'], rf_data['test'], 
           c=rf_data['diff'], s=100, alpha=0.7, cmap='Blues', 
           edgecolors='black', linewidth=1, marker='s', label='Test Accuracy',
           vmin=OVERFITTING_MIN, vmax=OVERFITTING_MAX)

# Conectar puntos train y test
for i, n_metales in enumerate(rf_data['metales']):
    ax1.plot([n_metales, n_metales], [rf_data['train'][i], rf_data['test'][i]], 
             'k--', alpha=0.3, linewidth=1)

ax1.set_xlabel('Number of Metals')
ax1.set_ylabel('Accuracy')
ax1.set_title('Random Forest Importance\n(Color = Overfitting)', fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Añadir colorbar con límites fijos
cbar1 = plt.colorbar(scatter1, ax=ax1)
cbar1.set_label('Overfitting (Train - Test)')
cbar1.set_ticks([0.04, 0.08, 0.12, 0.16, 0.20])

# Anotar algunos puntos importantes
max_test_idx = rf_data['test'].index(max(rf_data['test']))
ax1.annotate(f'Best Test\n({rf_data["metales"][max_test_idx]} metals)', 
            xy=(rf_data['metales'][max_test_idx], rf_data['test'][max_test_idx]),
            xytext=(rf_data['metales'][max_test_idx] + 3, rf_data['test'][max_test_idx] + 0.05),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontweight='bold', ha='center')

# 2. Gráfica Permutación
ax2 = axes[1]
scatter2 = ax2.scatter(perm_data['metales'], perm_data['train'], 
                      c=perm_data['diff'], s=100, alpha=0.7, cmap='Reds', 
                      edgecolors='black', linewidth=1, label='Train Accuracy',
                      vmin=OVERFITTING_MIN, vmax=OVERFITTING_MAX)
ax2.scatter(perm_data['metales'], perm_data['test'], 
           c=perm_data['diff'], s=100, alpha=0.7, cmap='Blues', 
           edgecolors='black', linewidth=1, marker='s', label='Test Accuracy',
           vmin=OVERFITTING_MIN, vmax=OVERFITTING_MAX)

# Conectar puntos train y test
for i, n_metales in enumerate(perm_data['metales']):
    ax2.plot([n_metales, n_metales], [perm_data['train'][i], perm_data['test'][i]], 
             'k--', alpha=0.3, linewidth=1)

ax2.set_xlabel('Number of Metals')
ax2.set_ylabel('Accuracy')
ax2.set_title('Permutation Importance\n(Color = Overfitting)', fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

# Añadir colorbar con límites fijos
cbar2 = plt.colorbar(scatter2, ax=ax2)
cbar2.set_label('Overfitting (Train - Test)')
cbar2.set_ticks([0.04, 0.08, 0.12, 0.16, 0.20])

# Anotar punto óptimo
max_test_idx = perm_data['test'].index(max(perm_data['test']))
ax2.annotate(f'Best Test\n({perm_data["metales"][max_test_idx]} metals)', 
            xy=(perm_data['metales'][max_test_idx], perm_data['test'][max_test_idx]),
            xytext=(perm_data['metales'][max_test_idx] + 3, perm_data['test'][max_test_idx] + 0.05),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontweight='bold', ha='center')

# 3. Gráfica F-Score
ax3 = axes[2]
scatter3 = ax3.scatter(f_score_data['metales'], f_score_data['train'], 
                      c=f_score_data['diff'], s=100, alpha=0.7, cmap='Reds', 
                      edgecolors='black', linewidth=1, label='Train Accuracy',
                      vmin=OVERFITTING_MIN, vmax=OVERFITTING_MAX)
ax3.scatter(f_score_data['metales'], f_score_data['test'], 
           c=f_score_data['diff'], s=100, alpha=0.7, cmap='Blues', 
           edgecolors='black', linewidth=1, marker='s', label='Test Accuracy',
           vmin=OVERFITTING_MIN, vmax=OVERFITTING_MAX)

# Conectar puntos train y test
for i, n_metales in enumerate(f_score_data['metales']):
    ax3.plot([n_metales, n_metales], [f_score_data['train'][i], f_score_data['test'][i]], 
             'k--', alpha=0.3, linewidth=1)

ax3.set_xlabel('Number of Metals')
ax3.set_ylabel('Accuracy')
ax3.set_title('F-Score Selection\n(Color = Overfitting)', fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend()

# Añadir colorbar con límites fijos
cbar3 = plt.colorbar(scatter3, ax=ax3)
cbar3.set_label('Overfitting (Train - Test)')
cbar3.set_ticks([0.04, 0.08, 0.12, 0.16, 0.20])

# Anotar punto óptimo
max_test_idx = f_score_data['test'].index(max(f_score_data['test']))
ax3.annotate(f'Best Test\n({f_score_data["metales"][max_test_idx]} metals)', 
            xy=(f_score_data['metales'][max_test_idx], f_score_data['test'][max_test_idx]),
            xytext=(f_score_data['metales'][max_test_idx] + 3, f_score_data['test'][max_test_idx] + 0.05),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontweight='bold', ha='center')

# Ajustar límites Y para mejor visualización
for ax in axes:
    ax.set_ylim(0.45, 0.9)
    ax.set_xlim(3, 35)

plt.tight_layout()
plt.show()

# Análisis de las gráficas con escala fija
print(f"\n=== ANÁLISIS CON ESCALA FIJA DE OVERFITTING ===")

print(f"\n🎨 INTERPRETACIÓN DE COLORES:")
print(f"   • Rojo claro/Rosa:  Overfitting bajo  (0.04-0.08)")
print(f"   • Rojo medio:       Overfitting medio (0.08-0.14)")
print(f"   • Rojo intenso:     Overfitting alto  (0.14-0.21)")

print(f"\n1. RANDOM FOREST IMPORTANCE:")
print(f"   • Mejor test accuracy: {max(rf_data['test']):.4f} con {rf_data['metales'][rf_data['test'].index(max(rf_data['test']))]} metales")
print(f"   • Overfitting mínimo: {min(rf_data['diff']):.4f} (muy bajo - color claro)")
print(f"   • Overfitting máximo: {max(rf_data['diff']):.4f} (alto - color intenso)")

print(f"\n2. PERMUTATION IMPORTANCE:")
print(f"   • Mejor test accuracy: {max(perm_data['test']):.4f} con {perm_data['metales'][perm_data['test'].index(max(perm_data['test']))]} metales")
print(f"   • Overfitting mínimo: {min(perm_data['diff']):.4f} (medio - color medio)")
print(f"   • Overfitting máximo: {max(perm_data['diff']):.4f} (alto - color intenso)")

print(f"\n3. F-SCORE:")
print(f"   • Mejor test accuracy: {max(f_score_data['test']):.4f} con {f_score_data['metales'][f_score_data['test'].index(max(f_score_data['test']))]} metales")
print(f"   • Overfitting mínimo: {min(f_score_data['diff']):.4f} (medio - color medio)")
print(f"   • Overfitting máximo: {max(f_score_data['diff']):.4f} (muy alto - color más intenso)")

print(f"\n🔍 COMPARACIÓN VISUAL:")
print(f"   • Random Forest: Tiene el punto menos rojo (mejor control de overfitting)")
print(f"   • F-Score: Tiene puntos más rojos (mayor tendencia al overfitting)")
print(f"   • Permutation: Comportamiento intermedio")
print(f"   • Todos convergen a color similar con 33 metales")

# Guardar las gráficas
plt.savefig('scatter_feature_selection_fixed_scale.png', dpi=300, bbox_inches='tight')
print(f"\n📊 Gráficas con escala fija guardadas como 'scatter_feature_selection_fixed_scale.png'")

