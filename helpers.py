import os
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score, cross_val_predict
from sklearn.base import clone
from sklearn.metrics import auc, mean_squared_error, mean_absolute_error, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
from sklearn.model_selection import StratifiedKFold
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
import seaborn as sns
import pandas as pd
from sklearn.multiclass import OneVsRestClassifier


def guardar_grafica(fig, carpeta ,name):
    ruta_guardado = os.path.join(carpeta, name)
    fig.savefig(ruta_guardado, bbox_inches='tight')
    plt.close() 

class DataFrameSelector(BaseEstimator, TransformerMixin):
    """Sklearn no acepta pandas, 
     es necesario tranformar a numpy" con esta clase"""
    
    def __init__(self, atribute_names):
        self.attibute_names = atribute_names
    
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X[self.attibute_names].values
    
def evaluacion_logistica(modelo, x, y):
    val_score = cross_val_score(modelo, x, y, cv=5, scoring='accuracy')
    y_pred = modelo.predict(x)
    resultados = dict()
    skfolds = StratifiedKFold(n_splits=5, shuffle=True) # add shuffle=True if the dataset is
# not already shuffled
    for train_index, test_index in skfolds.split(x, y):
        clone_clf = clone(modelo)
        X_train_folds = x[train_index]
        y_train_folds = y[train_index]
    
        X_test_fold = x[test_index]
        y_test_fold = y[test_index]
        clone_clf.fit(X_train_folds, y_train_folds)
        y_pred2 = clone_clf.predict(X_test_fold)
        n_correct = sum(y_pred2 == y_test_fold)
        
    resultados['accuracy'] = val_score.mean()
    resultados['std'] = val_score.std()
    resultados['mse'] = mean_squared_error(y, y_pred)
    resultados['mae'] = mean_absolute_error(y, y_pred)
    resultados['precision'] = precision_score(y, y_pred, average='macro')
    resultados['recall'] = recall_score(y, y_pred, average='macro')
    resultados['f1'] = f1_score(y, y_pred, average='macro')
    resultados= pd.Series(resultados)

    return resultados

def matriz_confusion(modelo, x, y, label_encoder):
    val_predict = cross_val_predict(modelo, x, y, cv=5)
    cm = confusion_matrix(y, val_predict)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    return cm_normalized
    #disp = ConfusionMatrixDisplay.from_predictions(y, val_predict, normalize="true", values_format=".0%", display_labels=label_encoder.classes_)
    #ConfusionMatrixDisplay(confusion_matrix= cm, display_labels= modelo.classes_)
    #plt.gca().tick_params(axis='both', which='both', length=0)  # Quitar los ticks
    #plt.grid(False)
    
def representar_CDF(datos_train_labels, datos_test_labels, index):
    # Sort the data for CDF calculation
    training_data_sorted = datos_train_labels.sort_values()
    validation_data_sorted = datos_test_labels.sort_values()
    
    # Calculate the cumulative distribution
    training_cdf = np.arange(1, len(training_data_sorted) + 1) / len(training_data_sorted)
    validation_cdf = np.arange(1, len(validation_data_sorted) + 1) / len(validation_data_sorted)
    fig2, ax2 = plt.subplots(figsize=(4, 4))
    ax2.plot(training_data_sorted, training_cdf, label='Training Data', color='blue')
    ax2.plot(validation_data_sorted, validation_cdf, label='Validation Data', color='red')
    #ax2.set_title('Cumulative Distribution Analysis for Training and Validation data')
    ax2.set_xlabel('Litology')
    ax2.set_ylabel('Cumulative Probability')
    ax2.legend(loc='lower right')
    
    guardar_grafica(fig2, 'figuras_paper', 'cdf' + index)

def representar_martriz_correlacion(corr_matrix):
    sns.set_theme(style="whitegrid")
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    figure, ax1 = plt.subplots(figsize=(10, 10))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=1, center=0, vmin=-1,
                square=True, linewidths=.5, cbar_kws={"shrink": .5}, annot=False, fmt=".2f",
                xticklabels=True, yticklabels=True)
    
    ax1.tick_params(axis='both', which='major', labelsize=12)
    plt.grid(False)
    plt.xticks(rotation=90)


    guardar_grafica(figure,'figuras_paper','correration_matrix_2')


def representar_metales(df):
    df = df[(df["X"] > 3.6e5) & (df["X"] < 5.1e5) & (df["Y"] > 4.41e6) & (df["Y"] < 4.56e6)]
    # Definir los metales y asignar colores
    metals = df.columns[7:]
    cmap = plt.colormaps["tab20"]
    colors_dict = {metal: cmap(i / len(metals)) for i, metal in enumerate(metals)}

    # Identificar todos los metales que aparecen en el top 3 de algún punto
    top_metals_used = set()
    for _, row in df.iterrows():
        metal_values = row.iloc[7:].sort_values(ascending=False)
        top_metals = metal_values.iloc[:3]
        top_metals_used.update(top_metals.index.tolist())

    # Límites originales
    X_MIN, X_MAX = 3.6e5, 5.1e5
    Y_MIN, Y_MAX = 4.41e6, 4.56e6
    
    df = df[(df["X"] > 3.6e5+2000) & (df["X"] < 5.1e5) & (df["Y"] > 4.41e6) & (df["Y"] < 4.56e6+5000)]

    # Escalado y offset
    scale_factor = 1.13
    center_x = (X_MIN + X_MAX) / 2
    center_y = (Y_MIN + Y_MAX) / 2
    width = (X_MAX - X_MIN) * scale_factor
    height = (Y_MAX - Y_MIN) * scale_factor
    xoffset = 1500
    yoffset = 3000

    new_x_min = center_x - width / 2 + xoffset
    new_x_max = center_x + width / 2 + xoffset
    new_y_min = center_y - height / 2 + yoffset
    new_y_max = center_y + height / 2 + yoffset

    fig, ax = plt.subplots(figsize=(10, 10))
    bg_img = plt.imread("download.png")
    ax.imshow(bg_img, extent=[new_x_min, new_x_max, new_y_min, new_y_max], aspect='auto', alpha=0.5)

    for _, row in df.iterrows():
        x, y = row["X"], row["Y"]
        metal_values = row.iloc[7:].sort_values(ascending=False)
        top_metals = metal_values.iloc[:3]
        others = metal_values.iloc[3:].sum()
        percentages = top_metals.tolist() + [others]
        pie_colors = [colors_dict[metal] for metal in top_metals.index] + ['lightgray']

        plt.pie(
            percentages,
            labels=None,
            colors=pie_colors,
            radius=1200,
            center=(x, y),
            wedgeprops={"linewidth": 0.5, "edgecolor": "black"}
        )

    # Leyenda solo con los metales usados en el top 3 y "Otros"
    legend_patches = [
        plt.Line2D([0], [0], marker='o', color=colors_dict[metal], label=metal, linestyle='') 
        for metal in sorted(top_metals_used)
    ]
    legend_patches.append(
        plt.Line2D([0], [0], marker='o', color='lightgray', label="Others", linestyle='')
    )
    ax.legend(handles=legend_patches, loc='upper right', title="Metals (Top-3)", ncol=1)

    # Limitar ejes y mostrar ticks (con escalado y offset)
    plt.xlim(X_MIN+2000, X_MAX)
    plt.ylim(Y_MIN, Y_MAX+5000)
    plt.xlabel('X (UTM)')
    plt.ylabel('Y (UTM)')

    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.grid(True, alpha=0.3)

    plt.show()   
    
def representar_metales_datos(x, y, yy, title, encoder):
    X_MIN, X_MAX = 3.6e5, 5.1e5
    Y_MIN, Y_MAX = 4.41e6, 4.56e6

    # Factor de escala para la imagen
    scale_factor = 1.13

    # Calcular el centro
    center_x = (X_MIN + X_MAX) / 2
    center_y = (Y_MIN + Y_MAX) / 2

    # Calcular nuevos límites escalados
    width = (X_MAX - X_MIN) * scale_factor
    height = (Y_MAX - Y_MIN) * scale_factor

    xoffset = 1500
    yoffset = 3000

    new_x_min = center_x - width / 2 + xoffset
    new_x_max = center_x + width / 2 + xoffset
    new_y_min = center_y - height / 2 + yoffset
    new_y_max = center_y + height / 2 + yoffset
        
    fig, ax = plt.subplots(figsize=(10, 10))
    bg_img = plt.imread("download.png")
    ax.imshow(bg_img, extent=[new_x_min, new_x_max, new_y_min, new_y_max], aspect='auto', alpha=0.5)
    scatter = plt.scatter(x, y, c=yy, cmap='tab10', alpha=0.7, s=20)
    
    # Obtener los valores únicos de yy y crear leyenda con nombres de litologías
    unique_values = np.unique(yy)
    cmap = plt.cm.get_cmap('tab10')
    
    # Crear elementos de leyenda con nombres de litologías
    legend_elements = []
    for val in unique_values:
        # Obtener el color correspondiente
        if len(unique_values) > 1:
            color = cmap(val / (len(unique_values) - 1))
        else:
            color = cmap(0)
        
        # Obtener el nombre de la litología usando el encoder
        litologia_name = encoder.inverse_transform([int(val)])[0]
        
        # Crear elemento de leyenda como punto
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                        markerfacecolor=color, markersize=10, 
                                        label=litologia_name, alpha=0.7))
    
    # Añadir la leyenda
    ax.legend(handles=legend_elements, loc='upper right')
    
    plt.xlim(X_MIN+2000, X_MAX)
    plt.ylim(Y_MIN, Y_MAX+5000)
    ax.set_aspect('equal')
    plt.xlabel('X (UTM)', fontsize=14, fontweight='bold')
    plt.ylabel('Y (UTM)', fontsize=14, fontweight='bold')

    guardar_grafica(fig, 'figuras_paper', title)
def calculate_roc_auc(model, x_train, y_train_binarized, x_test, y_test_binarized):
    # Entrenar el modelo con OVR
    n_classes = y_train_binarized.shape[1]
    ovr_model = OneVsRestClassifier(model)
    ovr_model.fit(x_train, y_train_binarized)
    
    # Obtener las predicciones de probabilidad
    y_score = ovr_model.predict_proba(x_test)
    
    # Calcular ROC y AUC para cada clase
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_score[:, i], drop_intermediate=False)
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    return fpr, tpr, roc_auc

def plot_roc_auc(model, fpr, tpr, roc_auc, n_classes):
    # Plotear todas las curvas ROC
    ncol = len(fpr) 
    nrow = len(fpr)
    figure, ax = plt.subplots(ncol= ncol, nrow = nrow, figsize=(15, 15))
    ax.flatten()
    
    for j in range(ncol+nrow):
        for i in range(n_classes):
            ax[j].plot(fpr[i], tpr[i], label=f'{i}:(AUC = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('True Positive Rate (TPR)')
    plt.ylabel('False Positive Rate (FPR)')
    plt.title(model.__class__.__name__)
    plt.legend(loc="lower right")
    plt.show()

def optimizar_grid(model, x, y, param_grid):
   
    # Configurar GridSearchCV
    grid_search = GridSearchCV(estimator=model,  
                               param_grid=param_grid, 
                               cv=5, 
                               scoring='f1_weighted', 
                               verbose=5)

    # Ajustar GridSearchCV
    grid_search.fit(x, y)

    # Obtener los mejores hiperparámetros
    best_params = grid_search.best_params_
    print("Best hyperparameters:", grid_search.best_params_)
    print("Best score:", grid_search.best_score_)
    
    return best_params

def optimizar_rand(model, x, y, param_grid):
   
    # Configurar GridSearchCV
    grid_search = RandomizedSearchCV(estimator=model, 
                                     param_distributions=param_grid, 
                                     cv=5, 
                                     scoring='f1_weighted', 
                                     verbose=2)  


    # Ajustar GridSearchCV
    grid_search.fit(x, y)

    # Obtener los mejores hiperparámetros
    best_params = grid_search.best_params_
    print("Best hyperparameters:", grid_search.best_params_)
    print("Best score:", grid_search.best_score_)
    
    return best_params

def representar_matrices(ncol, nrow, matrices_confusion, cmap='Blues', vmin=0, vmax=1, label_encoder=None, filename=''):
    figure, ax = plt.subplots(ncol, nrow, figsize=(15, 15))
    ax = ax.flatten()

    for i, (name, cm_display) in enumerate(matrices_confusion.items()):
        if i < len(ax):
            disp = ConfusionMatrixDisplay(confusion_matrix=cm_display ,display_labels=label_encoder.classes_)
            disp.plot(ax=ax[i], cmap=cmap, values_format='.2f', colorbar=False)
            
            im = ax[i].imshow(cm_display, interpolation='nearest', cmap=cmap, vmin=vmin, vmax=vmax)
            ax[i].set_title(f'Matriz de Confusión: {name}', fontsize=14)
            ax[i].tick_params(axis='both', which='major', labelsize=12)
            plt.colorbar(im, ax=ax[i])
            
            # Ajustar el tamaño de los números
            for text in ax[i].texts:
                text.set_fontsize(14)  # Cambia el tamaño según sea necesario

            ax[i].grid(False)
    plt.tight_layout()
    guardar_grafica(figure, 'figuras_paper', filename)

def representar_roc_auc(fpr, tpr, roc_auc, modelos):
    fig, ax = plt.subplots(3, 2, figsize=(15, 10))
    fig.delaxes(ax[2, 0])
    ax = ax.flatten()
    for i, name in enumerate(modelos.keys()):
        if i < len(ax):
            for k in range(len(fpr[name])):
                ax[i].plot(fpr[name][k], tpr[name][k], label=f'ROC curve (area = {roc_auc[name][k]:.2f})')
            ax[i].set_title(f'ROC Curve for {name}')
            ax[i].legend(loc='lower right')
            ax[i].plot([0, 1], [0, 1], 'k--')
            ax[i].set_xlim([0.0, 1.0])
            ax[i].set_ylim([0.0, 1.05])
            ax[i].tick_params(axis='both', which='major', labelsize=12)
            ax[i].set_xlabel('False Positive Rate (FPR)')
            ax[i].set_ylabel('True Positive Rate (TPR)')

    plt.tight_layout()
    plt.show()