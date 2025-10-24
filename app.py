from flask import Flask, render_template, request, redirect, url_for, flash
from pycaret.classification import (
setup, compare_models, pull, predict_model, tune_model,
calibrate_model, add_metric
)
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score, brier_score_loss,
    precision_score, recall_score, f1_score
)



import pandas as pd
import os, time, logging
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime

#resampling más fuerte si está disponible
try:
    from imblearn.combine import SMOTETomek
    HAS_IMB = True
except Exception:
    HAS_IMB = False


app = Flask(__name__)
app.secret_key = 'mi_clave_secreta_segura'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)


#Logging a archivo
file_handler = logging.FileHandler('logs.log')
file_handler.setLevel(logging.INFO)
app.logger.addHandler(file_handler)
app.logger.setLevel(logging.INFO)

# Config del dataset
DT_COL = "Fecha - hora"
TARGET_NAME = "Congestion"
POS_LABEL = "Si"
TARGET_RECALL = 0.85
AUTO_THRESHOLD_MODE = "recall_then_f1"
DEFAULT_THRESHOLD = 0.50


BEST_MODEL = None
TRAIN_COLUMNS = None
LAST_DF = None
FULL_PRED = None
HOURLY_PROFILE = None
LAST_CONTEXT = {}


SELECTION_SORT_CODE = 'ap'
SELECTION_COLUMN_BY_CODE = {
'ap': 'Avg Precision (PR-AUC)',
'AUC': 'AUC',
'Recall': 'Recall',
'F1': 'F1',
'Accuracy': 'Accuracy',
}
SELECTION_COLUMN_LABEL = SELECTION_COLUMN_BY_CODE.get(SELECTION_SORT_CODE, 'Avg Precision (PR-AUC)')


#FUNCIONES OMITIDAS PARA BREVEDAD (se mantienen igual)
#Ingeniería de features temporales
def add_time_features(df: pd.DataFrame, dt_col: str, target_col: str) -> pd.DataFrame:
    """Agrega variables temporales (dow/hour/month) y lags/rolling sobre numéricas."""
    df = df.copy()
    df[dt_col] = pd.to_datetime(df[dt_col], errors='coerce')
    df = df.sort_values(dt_col)

    # calendarias
    df['dow']   = df[dt_col].dt.dayofweek
    df['hour']  = df[dt_col].dt.hour
    df['month'] = df[dt_col].dt.month

    # numéricas para lags/rolling
    num_cols = [c for c in df.columns
                if c not in [target_col, dt_col]
                and pd.api.types.is_numeric_dtype(df[c])]

    for c in num_cols:
        df[f'{c}_lag1']   = df[c].shift(1)
        df[f'{c}_lag2']   = df[c].shift(2)
        df[f'{c}_lag24']  = df[c].shift(24)
        df[f'{c}_rmean3'] = df[c].rolling(3,  min_periods=1).mean()
        df[f'{c}_rmean24']= df[c].rolling(24, min_periods=1).mean()
        df[f'{c}_rstd24'] = df[c].rolling(24, min_periods=1).std()

    return df

#Recolector robusto de y_prob
def get_y_prob_anyway(best_model, train_data, test_data, test_predictions, pos_label=POS_LABEL, logger=None):
    """
    Devuelve una serie con 'score' continuo para la clase positiva.
    Prioridad:
      1) columnas por clase en test_predictions (Score_Si, probability_1, etc.)
      2) best_model.predict_proba(X)[:, pos_idx]
      3) best_model.decision_function(X) (escalado a 0..1)
      4) 'Score'/'prediction_score' + 'prediction_label'  (reconstruir P(pos))
    Si nada sirve, devuelve None.
    """
    def log(msg):
        if logger is not None:
            logger.info(msg)

    prefixes = ('score_', 'probability_', 'classprobability_', 'prediction_score_')
    cols = [c for c in test_predictions.columns if c.lower().startswith(prefixes)]
    pos_lab_lower = str(pos_label).lower()
    if cols:
        for c in cols:
            if c.split('_')[-1].lower() == pos_lab_lower:
                log(f"y_prob: usando columna '{c}' de predict_model")
                return test_predictions[c].astype(float)
        for c in cols:
            if c.split('_')[-1].lower() in ('1','true'):
                log(f"y_prob: usando columna '{c}' de predict_model")
                return test_predictions[c].astype(float)
        score_cols = [c for c in cols if c.lower().startswith('score_')]
        if len(score_cols) == 2:
            log(f"y_prob: usando '{score_cols[1]}' (dos columnas Score_*)")
            return test_predictions[score_cols[1]].astype(float)
        log(f"y_prob: usando última columna de probas '{cols[-1]}'")
        return test_predictions[cols[-1]].astype(float)

    # predict_proba
    try:
        X_cols = [c for c in train_data.columns if c != TARGET_NAME]
        Xtest = test_data[X_cols].copy()
        classes = list(getattr(best_model, 'classes_', []))
        if pos_label in classes:
            pos_idx = classes.index(pos_label)
        elif 1 in classes:
            pos_idx = classes.index(1)
        elif '1' in classes:
            pos_idx = classes.index('1')
        elif True in classes:
            pos_idx = classes.index(True)
        else:
            pos_idx = int(np.argmax(classes)) if classes else 1
        proba = best_model.predict_proba(Xtest)[:, pos_idx]
        log("y_prob: usando predict_proba del modelo")
        return pd.Series(proba, index=test_data.index, dtype=float)
    except Exception as e:
        log(f"predict_proba no disponible: {e}")

    # decision_function
    try:
        X_cols = [c for c in train_data.columns if c != TARGET_NAME]
        Xtest = test_data[X_cols].copy()
        if hasattr(best_model, 'decision_function') and callable(best_model.decision_function):
            raw = np.ravel(best_model.decision_function(Xtest))
            rmin, rmax = np.min(raw), np.max(raw)
            if rmax > rmin:
                score01 = (raw - rmin) / (rmax - rmin)
                log("y_prob: usando decision_function escalado 0..1")
                return pd.Series(score01, index=test_data.index, dtype=float)
            else:
                log("decision_function constante; no útil para ROC/PR")
    except Exception as e:
        log(f"decision_function no disponible: {e}")

    # reconstrucción desde Score/label
    for base in ['Score', 'score', 'prediction_score']:
        if base in test_predictions.columns and 'prediction_label' in test_predictions.columns:
            sc  = test_predictions[base].astype(float).values
            lab = test_predictions['prediction_label'].astype(str).str.lower().values
            yprob = np.where(lab == pos_lab_lower, sc, 1.0 - sc)
            log(f"y_prob: reconstruido desde '{base}' + 'prediction_label'")
            return pd.Series(yprob, index=test_predictions.index, dtype=float)

    log("No se pudo obtener y_prob por ningún método")
    return None

def procesar_y_evaluar_modelo(nombre_archivo):
    global BEST_MODEL, TRAIN_COLUMNS, LAST_DF, FULL_PRED, LAST_CONTEXT

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], nombre_archivo)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"No se encontró el archivo {file_path}")

    df = pd.read_excel(file_path)
    df = df.dropna(subset=[TARGET_NAME])
    df[DT_COL] = pd.to_datetime(df[DT_COL], errors='coerce')

    # Entrenamiento
    s = setup(
        data=df,
        target=TARGET_NAME,
        session_id=123,
        verbose=False,
        html=False
    )

    # Comparar modelos
    top_model = compare_models(sort=SELECTION_SORT_CODE, n_select=1)
    BEST_MODEL = calibrate_model(top_model)
    TRAIN_COLUMNS = df.drop(columns=[TARGET_NAME]).columns.tolist()

    # Predicciones completas
    full_pred = predict_model(BEST_MODEL, data=df.copy())
    FULL_PRED = full_pred
    LAST_DF = df

    # Métricas
    y_true = df[TARGET_NAME]
    y_pred = full_pred['prediction_label']
    y_scores = full_pred.filter(like=POS_LABEL).iloc[:, 0] if POS_LABEL in full_pred.columns else None

    recall = recall_score(y_true, y_pred, pos_label=POS_LABEL)
    precision = precision_score(y_true, y_pred, pos_label=POS_LABEL)
    f1 = f1_score(y_true, y_pred, pos_label=POS_LABEL)
    auc = roc_auc_score(y_true, y_scores) if y_scores is not None else None
    pr_auc = average_precision_score(y_true, y_scores) if y_scores is not None else None

    # Tabla de comparación
    comp = pull()
    comp = comp.rename(columns={"Prec.": "Precision"})
    comp["Modelo"] = comp.index
    comp.reset_index(drop=True, inplace=True)

    # Agregar fila del modelo final
    fila_final = {
        "Modelo": "Modelo Ajustado y Calibrado",
        "Recall": recall,
        "Precision": precision,
        "F1": f1,
        "AUC": auc,
        "Avg Precision (PR-AUC)": pr_auc
    }
    for col in comp.columns:
        if col not in fila_final:
            fila_final[col] = None
    comp = pd.concat([comp, pd.DataFrame([fila_final])], ignore_index=True)

    # Reemplazar NaN por "-"
    comp = comp.fillna("-")

    # Guardar contexto
    LAST_CONTEXT = {
        "model_name": str(type(BEST_MODEL).__name__),
        "selection_metric_label": SELECTION_COLUMN_LABEL,
        "threshold": DEFAULT_THRESHOLD,
        "metrics": {
            "Recall": recall,
            "Precision": precision,
            "F1": f1,
            "AUC": auc,
            "PR-AUC": pr_auc
        },
        "comparison_table_html": comp.to_html(classes="table table-sm table-striped", index=False, justify='center', border=0)
    }
    LAST_CONTEXT["archivo_usado"] = nombre_archivo

#Rutas
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or not file.filename.endswith('.xlsx'):
            flash("Por favor, suba un archivo de Excel válido (.xlsx).", "danger")
            return redirect(url_for('index'))

        # Guarda y carga
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)
        df = pd.read_excel(file_path)

        #Pre-proceso común
        global LAST_DF
        LAST_DF = df.copy()

        if DT_COL not in df.columns:
            flash(f"No se encontró la columna de fecha-hora: {DT_COL}", "danger")
            return redirect(url_for('index'))
        df[DT_COL] = pd.to_datetime(df[DT_COL], errors='coerce')

        # Ingeniería temporal
        df = add_time_features(df, DT_COL, TARGET_NAME)

        #Split temporal: último 20% como test
        df = df.sort_values(DT_COL)
        test_size = int(len(df) * 0.20)
        if test_size < 1:
            flash("Dataset demasiado pequeño para dividir train/test.", "danger")
            return redirect(url_for('index'))

        train_data = df.iloc[:-test_size].copy()
        test_data  = df.iloc[-test_size:].copy()

        #PyCaret setup con validación temporal + balanceo fuerte
        setup_kwargs = dict(
            data=train_data,
            target=TARGET_NAME,
            session_id=42,
            fix_imbalance=True,
            fold_strategy='timeseries',
            fold=5,
            data_split_shuffle=False,
            data_split_stratify=False,
            fold_shuffle=False,
            train_size=0.999,
            verbose=False
        )
        if HAS_IMB:
            setup_kwargs["fix_imbalance_method"] = SMOTETomek(sampling_strategy='auto', random_state=42)

        setup(**setup_kwargs)

        #Métrica investigativa: AP (PR-AUC) para comparar
        try:
            add_metric('ap', 'Avg Precision (PR-AUC)', average_precision_score, greater_is_better=True)
        except Exception:
            pass

        # Comparar modelos por PR-AUC (mejor para clase rara)
        models = compare_models(n_select=14, sort=SELECTION_SORT_CODE, fold=5)
        comparison_results = pull()
        if isinstance(models, list):
            model_names = [str(m).split('(')[0] for m in models]
            best_model = models[0]
        else:
            model_names = [str(models).split('(')[0]]
            best_model = models

        comparison_results = comparison_results.iloc[:len(model_names)]
        comparison_results.index = model_names
        comparison_results.index.name = "Modelo"
        if 'Model' in comparison_results.columns:
            comparison_results.drop(columns=['Model'], inplace=True)
        comparison_results.reset_index(inplace=True)
        if isinstance(best_model, list):
            best_model = best_model[0]

        # Guardar nombre real del modelo (antes de calibración)
        if hasattr(best_model, 'base_estimator'):
            model_base_name = best_model.base_estimator.__class__.__name__
        else:
            model_base_name = best_model.__class__.__name__

        # Afinar por Recall (enfocado a detectar congestiones) y calibrar probas
        best_model = tune_model(best_model, optimize='Recall', fold=5)
        best_model = calibrate_model(best_model, method='isotonic')

        # Predicciones con raw_score para extraer probas por clase (train/test)
        train_predictions = predict_model(best_model, data=train_data.copy(), raw_score=True)
        test_predictions  = predict_model(best_model,  data=test_data.copy(),  raw_score=True)

        # Logs + CSV de depuración
        app.logger.info(f"Cols predicciones (test): {list(test_predictions.columns)}")
        try:
            test_predictions.head(5).to_csv(os.path.join('static','debug_test_predictions_head.csv'), index=False)
        except Exception as e:
            app.logger.info(f"No se pudo guardar debug csv: {e}")

        #Evaluación con UMBRAL personalizado
        plot_dir = 'static'
        os.makedirs(plot_dir, exist_ok=True)

        # y_true binario
        y_true = test_data[TARGET_NAME].map({POS_LABEL: 1, 'No': 0, '0': 0, 0: 0, 1: 1})
        if y_true.isnull().any():
            raise ValueError("Valores inesperados en la columna objetivo. Se esperaba 'Si'/'No'.")

        #Probabilidad de la clase positiva (Si)
        y_prob = get_y_prob_anyway(best_model, train_data, test_data, test_predictions, POS_LABEL, logger=app.logger)

        #Ajuste automático de umbral
        threshold_used = DEFAULT_THRESHOLD
        pr_plot_ready = None
        pr_thresh_plot_ready = None
        avg_precision = None
        brier = None
        suggested_threshold_recall = None
        suggested_threshold_f1 = None

        if y_prob is not None and y_prob.nunique() > 1:
            precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
            avg_precision = average_precision_score(y_true, y_prob)
            brier = brier_score_loss(y_true, y_prob)

            # Curva PR
            plt.figure(figsize=(6, 5))
            plt.plot(recalls, precisions, lw=2)
            plt.xlabel("Recall"); plt.ylabel("Precision")
            plt.title(f"Precision–Recall (AP = {avg_precision:.3f})")
            plt.savefig(os.path.join(plot_dir, "precision_recall_curve.png"), bbox_inches='tight'); plt.close()
            pr_plot_ready = "precision_recall_curve.png"

            # Precision y Recall vs Umbral
            thr = thresholds
            prec_thr = precisions[:-1]
            rec_thr  = recalls[:-1]
            plt.figure(figsize=(7, 5))
            plt.plot(thr, prec_thr, label="Precision", lw=2)
            plt.plot(thr, rec_thr,  label="Recall",    lw=2)
            plt.xlabel("Umbral"); plt.ylabel("Score")
            plt.title("Precision y Recall vs Umbral"); plt.legend(loc="best")
            plt.savefig(os.path.join(plot_dir, "precision_recall_vs_threshold.png"), bbox_inches='tight'); plt.close()
            pr_thresh_plot_ready = "precision_recall_vs_threshold.png"

            # Sugerencias de umbral
            idx = (rec_thr >= TARGET_RECALL).nonzero()[0]
            if len(idx) > 0:
                suggested_threshold_recall = float(thr[idx[-1]])
            with np.errstate(divide='ignore', invalid='ignore'):
                f1s = 2 * (prec_thr * rec_thr) / (prec_thr + rec_thr)
                f1s = np.nan_to_num(f1s, nan=0.0, posinf=0.0, neginf=0.0)
            if len(f1s) > 0:
                k = int(np.argmax(f1s))
                suggested_threshold_f1 = float(thr[k])

            # Aplicar automáticamente
            if AUTO_THRESHOLD_MODE == "recall_then_f1":
                if suggested_threshold_recall is not None:
                    threshold_used = suggested_threshold_recall
                elif suggested_threshold_f1 is not None:
                    threshold_used = suggested_threshold_f1
            elif AUTO_THRESHOLD_MODE == "f1_only":
                if suggested_threshold_f1 is not None:
                    threshold_used = suggested_threshold_f1

        # Etiquetas aplicando THRESHOLD elegido
        if y_prob is not None:
            y_pred = (y_prob >= threshold_used).astype(int)
        else:
            y_pred = test_predictions['prediction_label'].map({POS_LABEL: 1}).fillna(0).astype(int)

        # Curva ROC / AUC
        auc_plot_file = None
        auc = "No disponible"
        if y_prob is not None and y_prob.nunique() > 1:
            auc = roc_auc_score(y_true, y_prob)
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            plt.figure(figsize=(6, 6))
            plt.plot(fpr, tpr, lw=2, label=f'AUC = {auc:.3f}')
            plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
            plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate'); plt.title('ROC Curve')
            plt.legend(loc='lower right')
            auc_plot_file = "auc_plot.png"
            plt.savefig(os.path.join(plot_dir, auc_plot_file), bbox_inches='tight'); plt.close()

        # Matriz de confusión y métricas de punto
        conf_matrix = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(5, 5))
        sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
                    xticklabels=[0, 1], yticklabels=[0, 1])
        plt.xlabel("Predicted Label"); plt.ylabel("True Label")
        plt.title(f"Confusion Matrix (threshold={threshold_used:.2f})")
        cm_plot_file = "confusion_matrix_plot.png"
        plt.savefig(os.path.join(plot_dir, cm_plot_file), bbox_inches='tight'); plt.close()

        tn, fp, fn, tp = conf_matrix.ravel() if conf_matrix.shape == (2, 2) else (0, 0, 0, 0)
        total = tp + tn + fp + fn
        accuracy  = (tp + tn) / total if total > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1_score  = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        comparison_results.loc[len(comparison_results.index)] = [
            "Modelo Ajustado y Calibrado",
            accuracy,
            auc if isinstance(auc, float) else None,
            recall,
            precision,
            f1_score,
            avg_precision if isinstance(avg_precision, float) else None,
            None, None, None  # Relleno según columnas disponibles
        ]
        # Guardar objetos globales
        global BEST_MODEL, TRAIN_COLUMNS, FULL_PRED, HOURLY_PROFILE, LAST_CONTEXT
        BEST_MODEL = best_model
        TRAIN_COLUMNS = [c for c in train_data.columns if c != TARGET_NAME]

        # Predicciones sobre el df completo (para lookup rápido)
        FULL_PRED = predict_model(best_model, data=df.copy(), raw_score=True)
        if DT_COL in FULL_PRED.columns:
            FULL_PRED[DT_COL] = pd.to_datetime(FULL_PRED[DT_COL], errors='coerce')

        # Perfil horario (medianas)
        temp = df.copy()
        temp[DT_COL] = pd.to_datetime(temp[DT_COL], errors='coerce')
        num_feats = [
            c for c in train_data.columns
            if c not in [TARGET_NAME, DT_COL, 'dow', 'hour']
            and pd.api.types.is_numeric_dtype(train_data[c])
        ]
        if len(num_feats) == 0:
            HOURLY_PROFILE = pd.DataFrame(columns=["dow", "hour"])
        else:
            HOURLY_PROFILE = temp.groupby(["dow", "hour"], as_index=False)[num_feats].median()

        cache_buster = int(time.time())
        html_comparison = comparison_results.to_html(classes='table table-striped')
        html_comparison = html_comparison.replace('NaN', '–')

        # Contexto para re-render
        LAST_CONTEXT = {
            "tables": [html_comparison,
                       train_predictions.to_html(classes='table table-striped'),
                       test_predictions.to_html(classes='table table-striped')],
            "model_name": BEST_MODEL.__class__.__name__,
            "model_base_name": model_base_name,


            # criterio de selección
            "selection_metric_code": SELECTION_SORT_CODE,
            "selection_metric_label": SELECTION_COLUMN_LABEL,
            "selection_metric_note": (
                "El mejor modelo se eligió ordenando por la métrica "
                f"«{SELECTION_COLUMN_LABEL}». Las demás métricas se muestran como referencia; "
                "no se aplicaron ponderaciones ni sumas compuestas."
            ),

            # gráficos
            "auc_plot": auc_plot_file,
            "confusion_matrix_plot": cm_plot_file,
            "pr_plot": pr_plot_ready,
            "pr_thresh_plot": pr_thresh_plot_ready,
            "avg_precision": (avg_precision if avg_precision is not None else "No disponible"),

            # umbrales
            "suggested_threshold_recall": suggested_threshold_recall,
            "suggested_threshold_f1": suggested_threshold_f1,
            "target_recall": TARGET_RECALL,
            "threshold": threshold_used,

            # métrica punto
            "accuracy": accuracy, "recall": recall, "precision": precision, "f1_score": f1_score,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "auc": auc, "brier": (brier if brier is not None else "No disponible"),
            "cache_buster": cache_buster,
        }

        return render_template('results.html', **LAST_CONTEXT)

    # GET
    return render_template('index_completo_con_flash.html')


@app.route('/results')
def show_last_results():
    if not LAST_CONTEXT:
        return redirect(url_for('index'))
    return render_template('results.html', **LAST_CONTEXT)


#Predicción puntual: lookup y, si no existe, perfil histórico
@app.route('/predict', methods=['POST'])
def predict():
    global BEST_MODEL, TRAIN_COLUMNS, FULL_PRED, HOURLY_PROFILE

    # Validaciones iniciales
    if BEST_MODEL is None or TRAIN_COLUMNS is None:
        return "<div class='alert alert-warning'> Primero suba el Excel y entrene los modelos.</div>"

    fecha = request.form.get('fecha')
    hora = request.form.get('hora')

    if not fecha or not hora:
        return "<div class='alert alert-danger'> Ingrese fecha y hora válidas.</div>"

    # Parseo fecha/hora
    try:
        dt = datetime.strptime(f"{fecha} {hora}", "%Y-%m-%d %H:%M")
        dt_floor = dt.replace(minute=0, second=0, microsecond=0)
    except ValueError:
        return "<div class='alert alert-danger'> Formato de fecha u hora inválido.</div>"

    # Lookup directo en FULL_PRED
    if FULL_PRED is not None and not FULL_PRED.empty and DT_COL in FULL_PRED.columns:
        fp = FULL_PRED.copy()
        fp[DT_COL] = pd.to_datetime(fp[DT_COL], errors='coerce')
        hit = fp.loc[fp[DT_COL].dt.floor("H") == pd.to_datetime(dt_floor)]
        if not hit.empty:
            row = hit.sort_values(DT_COL).iloc[0]
            score = None
            prefixes = ('score_', 'probability_', 'classprobability_', 'prediction_score_')
            cols = [c for c in fp.columns if c.lower().startswith(prefixes)]
            pick = None
            for c in cols:
                if c.split('_')[-1].lower() == str(POS_LABEL).lower():
                    pick = c; break
            if pick is None:
                for c in cols:
                    if c.split('_')[-1].lower() in ('1', 'true'):
                        pick = c; break
            if pick is None and cols:
                pick = cols[-1]

            thr = LAST_CONTEXT.get("threshold", DEFAULT_THRESHOLD)
            if pick:
                score = float(row.get(pick))
                label = POS_LABEL if score >= thr else "No"
            else:
                label = row.get("prediction_label")

            msg = " Habrá congestión" if str(label) in [POS_LABEL, "1", "True"] else " No habrá congestión"
            prob_txt = f" (prob={score:.2f}, threshold={thr:.2f})" if score is not None else ""

            return f"""
            <div class='alert alert-info mt-3'>
              <h5 class='mb-1'><strong>Predicción:</strong> {msg}</h5>
              <p class='mb-0 text-muted'>
                {dt_floor:%Y-%m-%d %H:%M}{prob_txt}
              </p>
            </div>
            """

    # Si no existe esa hora: usar perfil horario
    if HOURLY_PROFILE is None or HOURLY_PROFILE.empty:
        return "<div class='alert alert-warning'> No hay perfil histórico para generar predicción.</div>"

    dow = dt_floor.weekday(); hr = dt_floor.hour
    match = HOURLY_PROFILE[(HOURLY_PROFILE["dow"] == dow) & (HOURLY_PROFILE["hour"] == hr)]
    if match.empty:
        return "<div class='alert alert-warning'> No hay datos históricos para ese día/hora.</div>"

    # Construcción de fila sintética
    vals = match.iloc[0].to_dict()
    new_vals = {}
    for c in TRAIN_COLUMNS:
        if c == DT_COL:
            new_vals[c] = dt_floor
        elif c in vals:
            new_vals[c] = vals[c]
        else:
            if LAST_DF is not None and c in LAST_DF.columns:
                if pd.api.types.is_numeric_dtype(LAST_DF[c]):
                    new_vals[c] = LAST_DF[c].median()
                else:
                    m = LAST_DF[c].mode()
                    new_vals[c] = m.iloc[0] if not m.empty else None
            else:
                new_vals[c] = None

    new_row = pd.DataFrame([new_vals], columns=TRAIN_COLUMNS)

    # Predicción
    thr = LAST_CONTEXT.get("threshold", DEFAULT_THRESHOLD)
    try:
        classes = list(BEST_MODEL.classes_)
        if POS_LABEL in classes:
            pos_idx = classes.index(POS_LABEL)
        elif 1 in classes:
            pos_idx = classes.index(1)
        elif '1' in classes:
            pos_idx = classes.index('1')
        elif True in classes:
            pos_idx = classes.index(True)
        else:
            pos_idx = int(np.argmax(classes))
        Xnew = new_row[TRAIN_COLUMNS]
        score = float(BEST_MODEL.predict_proba(Xnew)[:, pos_idx][0])
        label = POS_LABEL if score >= thr else "No"
    except Exception:
        res = predict_model(BEST_MODEL, data=new_row.copy(), raw_score=True)
        score = None
        prefixes = ('score_', 'probability_', 'classprobability_', 'prediction_score_')
        cols = [c for c in res.columns if c.lower().startswith(prefixes)]
        pick = None
        for c in cols:
            if c.split('_')[-1].lower() == str(POS_LABEL).lower():
                pick = c; break
        if pick is None:
            for c in cols:
                if c.split('_')[-1].lower() in ('1', 'true'):
                    pick = c; break
        if pick is None and cols:
            pick = cols[-1]
        if pick:
            score = float(res.loc[0, pick])
            label = POS_LABEL if score >= thr else "No"
        else:
            label = res.loc[0, 'prediction_label'] if 'prediction_label' in res.columns else None

    msg = " Habrá congestión" if str(label) in [POS_LABEL, "1", "True"] else " No habrá congestión"
    prob_txt = f" (probabilidad={score:.2f}, threshold={thr:.2f})" if score is not None else ""

    return f"""
    <div class='alert alert-success mt-3'>
      <h5 class='mb-1'><strong>Predicción:</strong> {msg}</h5>
      <p class='mb-0 text-muted'>
        {dt_floor:%Y-%m-%d %H:%M}{prob_txt}
      </p>
    </div>
    """


@app.route('/archivos_cargados')
def archivos_cargados():
    import os
    from flask import jsonify

    carpeta = app.config['UPLOAD_FOLDER']
    archivos = [f for f in os.listdir(carpeta) if f.endswith('.xlsx')]
    return jsonify(archivos)

@app.route('/evaluar_archivo/<nombre_archivo>')
def evaluar_archivo(nombre_archivo):
    try:
        procesar_y_evaluar_modelo(nombre_archivo)
        flash(f"Archivo {nombre_archivo} evaluado correctamente.", "success")
        return render_template('results.html', **LAST_CONTEXT)
    except Exception as e:
        flash(f"Error al procesar archivo: {e}", "danger")
        return redirect(url_for('show_last_results'))
    


if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, threaded=False)
