import numpy as np
import pandas as pd
import joblib
import re
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, matthews_corrcoef
from tensorflow.keras import layers, models, callbacks, regularizers
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, LearningRateScheduler
import os
from tensorflow.keras.models import save_model, load_model
from imblearn.combine import SMOTETomek
from tensorflow.keras import Input, Model
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer  # Added missing import [[10]]
from tensorflow.keras.utils import register_keras_serializable

import nltk
import logging
from sklearn.utils.class_weight import compute_class_weight
import traceback

# Download NLTK data if not already present
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')
try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# ======================
# 1. Data Loading & Setup
# ======================
# Add to top imports
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks  # Also needed for TomekLinks

# Modified resampling section
sm = SMOTETomek(
    sampling_strategy=0.3,
    smote=SMOTE(sampling_strategy=0.3, k_neighbors=3),
    tomek=TomekLinks(sampling_strategy='majority')  # Explicit strategy
)
def load_data(files):
    """Load and preprocess raw log files [[3]]"""
    dfs = []
    for f in files:
        df = pd.read_csv(f, encoding='latin-1', on_bad_lines='warn')
        df=df.dropna(axis=0)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
        df = df.dropna(subset=['Timestamp'])
        dfs.append(df)
    full_df = pd.concat(dfs).sort_values('Timestamp')
    full_df['Is_Error'] = full_df['Level'].str.strip().str.lower().isin(['error', 'critical']).astype(int)
    return full_df.reset_index(drop=True)

# ======================
# 2. Enhanced Preprocessing
# ======================
import joblib

   # Modify in AdvancedTextProcessor class
# Add to top imports
from sklearn.decomposition import TruncatedSVD  # Fixes NameError

# Modified AdvancedTextProcessor class
class AdvancedTextProcessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.tfidf = TfidfVectorizer(max_features=500)
        self.svd = None  # Will be initialized during fitting
        self.error_patterns = re.compile(r'(?i)(ERR\d{4}|EXC\d{3}|CRITICAL|FAILED)')

    def preprocess_text(self, text):  # RESTORED CRUCIAL METHOD
        text = re.sub(r'[^\w\s]', '', str(text).lower())
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(w) for w in tokens if w.isalpha()]
        return ' '.join(tokens[:500])  # Limit token length for memory

    def create_text_features(self, df, training=False):
        df['Processed_Message'] = df['Message'].apply(self.preprocess_text)
        if training:
            self.tfidf.fit(df['Processed_Message'])
            tfidf_features = self.tfidf.transform(df['Processed_Message']).toarray()
            n_samples, n_features = tfidf_features.shape
            n_components = min(300, n_samples - 1, n_features - 1) if n_samples > 1 and n_features > 1 else 1
            self.svd = TruncatedSVD(n_components=n_components)
            self.svd.fit(tfidf_features)
            joblib.dump((self.tfidf, self.svd), 'text_features.pkl')
        else:
            self.tfidf, self.svd = joblib.load('text_features.pkl')
            tfidf_features = self.tfidf.transform(df['Processed_Message']).toarray()
        reduced_features = self.svd.transform(tfidf_features)
        df['error_pattern_count'] = df['Message'].apply(
            lambda x: len(self.error_patterns.findall(str(x)))
        )
        return np.hstack([reduced_features, df[['error_pattern_count']].values])
class LogPreprocessor:
    def __init__(self):
        self.artifacts = {
            'scaler': None,
            'target_encoders': {},
            'structured_columns': [],
            'window_size': None,
            'required_columns': [
                'Timestamp', 'Message', 'Level',
                'Source', 'Event ID', 'Task Category'
            ]
        }
        self.text_processor = AdvancedTextProcessor()

    def fit_transform(self, df, window_size=10):
        self._validate_input(df)
        self.artifacts['window_size'] = window_size
        processed = self._create_features(df)
        structured, text_features = self._transform_features(processed, training=True)
        combined = np.hstack([structured, text_features])
        self.artifacts['scaler'] = StandardScaler()
        return self.artifacts['scaler'].fit_transform(combined)

    def transform(self, df):
        self._validate_input(df)
        processed = self._create_features(df)
        structured, text_features = self._transform_features(processed, training=False)
        return self.artifacts['scaler'].transform(
            np.hstack([structured, text_features]))

    def _create_features(self, df):
        df = df.copy()
        dt = df['Timestamp']
        df['hour'] = dt.dt.hour.astype(float)
        df['day_of_week'] = dt.dt.dayofweek.astype(float)
        df['month'] = dt.dt.month.astype(float)

        for col, period in [('hour', 24), ('day_of_week', 7)]:
            df[f'{col}_sin'] = np.sin(2 * np.pi * df[col]/period)
            df[f'{col}_cos'] = np.cos(2 * np.pi * df[col]/period)
        return df

    def _transform_features(self, df, training=False):
        # Target encoding for categorical features [[3]]
        if training:
            for col in ['Source', 'Event ID', 'Task Category']:
                target_map = df.groupby(col)['Is_Error'].mean()
                self.artifacts['target_encoders'][col] = target_map

        for col in ['Source', 'Event ID', 'Task Category']:
            df[f'{col}_enc'] = df[col].map(
                self.artifacts['target_encoders'].get(col, {})
            ).fillna(0.5)  # Prior probability

        # Text features
        text_features = self.text_processor.create_text_features(df, training=training)

        # Structured features
        structured_cols = [
            'hour_sin', 'hour_cos', 'day_of_week_sin',
            'day_of_week_cos', 'month',
            'Source_enc', 'Event ID_enc', 'Task Category_enc'
        ]
        structured_df = df[structured_cols].fillna(0)
        structured = structured_df.values

        if training:
            self.artifacts['structured_columns'] = structured_cols

        return structured, text_features

    def _validate_input(self, df):
        missing = set(self.artifacts['required_columns']) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if df['Timestamp'].isnull().any():
            raise ValueError("NaNs in Timestamp column")

# ======================
# 3. Sequence Creation
# ======================
# Original sequence creation function (restore this)
def create_sequences(data, targets, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(targets[i+window_size])
    return np.array(X), np.array(y)

# Remove the generator version completely


# ======================
# 4. Transformer Architecture (Renamed function)
# ======================
@register_keras_serializable(package='CustomLosses')
def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.75):
    epsilon = 1e-7
    y_pred = tf.clip_by_value(y_pred, epsilon, 1 - epsilon)
    pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
    return -tf.reduce_sum(alpha * tf.pow(1.0 - pt, gamma) * tf.math.log(pt))

def build_transformer_model(input_shape):
    inputs = Input(shape=input_shape)
    lstm_out = layers.LSTM(32, return_sequences=True)(inputs)  # Reduced units
    attention = layers.MultiHeadAttention(num_heads=1, key_dim=8)(lstm_out, lstm_out)
    x = layers.GlobalAveragePooling1D()(attention)  # Less memory than MaxPooling
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                loss=focal_loss,
                metrics=['accuracy', 'AUC'])
    return model

# ======================
# 5. Training Pipeline
# ======================
def train_model():
    files = ['hc.csv', 'windows performance.csv', 'app 1c.csv', 'sys 1.csv','synthetic_logs.csv','pre.csv','sys 3.csv']
    full_data = load_data(files)
    # Split by timestamp for strict temporal order
    full_data = full_data.sort_values('Timestamp')
    split_time = full_data['Timestamp'].quantile(0.8)
    train_data = full_data[full_data['Timestamp'] <= split_time]
    test_data = full_data[full_data['Timestamp'] > split_time]

    preprocessor = LogPreprocessor()
    window_size = 10
    X_train = preprocessor.fit_transform(train_data, window_size)
    X_test = preprocessor.transform(test_data)

    # Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train, train_data['Is_Error'].values, window_size)
    X_test_seq, y_test_seq = create_sequences(X_test, test_data['Is_Error'].values, window_size)

    # Enhanced Resampling with ADASYN [[2]]
    print(f"Original class distribution: {np.bincount(y_train_seq)}")
    n_samples, timesteps, n_features = X_train_seq.shape
    X_flat = X_train_seq.reshape(n_samples, -1)
    # Modify in training pipeline
    sm = SMOTETomek(sampling_strategy=0.5,  # Reduced from 0.5
                smote=SMOTE(sampling_strategy=0.5, k_neighbors=3),  # Fewer neighbors
                tomek=TomekLinks())
    X_res_flat, y_res = sm.fit_resample(X_flat, y_train_seq)
    X_resampled = X_res_flat.reshape(-1, timesteps, n_features)
    print(f"Resampled class distribution: {np.bincount(y_res)}")

    # Compute class weights dynamically
    classes = np.unique(y_res)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_res)
    class_weight_dict = {cls: weight for cls, weight in zip(classes, class_weights)}

    # Build and train model (fixed function name)
    model = build_transformer_model((window_size, X_resampled.shape[2]))

    # Cosine annealing LR scheduler [[1]]
    lr_scheduler = callbacks.LearningRateScheduler(
        lambda epoch: 0.001 * 0.5 * (1 + np.cos(np.pi * epoch / 100))
    )
    import datetime

    log_dir = os.path.join("logs", "fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1, write_graph=True, write_images=True)

    history = model.fit(
        X_resampled, y_res,
        epochs=100,
        batch_size=128,
        validation_data=(X_test_seq, y_test_seq),
        callbacks=[
            callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            lr_scheduler,
            tensorboard_callback
        ],
        class_weight=class_weight_dict,  # Use computed class weights
        verbose=1
    )

    # Threshold optimization using F2 score [[4]]
    y_pred_proba = model.predict(X_test_seq)
    precisions, recalls, thresholds = precision_recall_curve(y_test_seq, y_pred_proba)
    f2_scores = 5 * (precisions * recalls) / (4 * precisions + recalls + 1e-7)
    optimal_idx = np.argmax(f2_scores)
    optimal_threshold = thresholds[optimal_idx]

    y_pred = (y_pred_proba > optimal_threshold).astype(int)
    logging.info("\nClassification Report:")
    logging.info(classification_report(y_test_seq, y_pred))
    logging.info(f"AUC-ROC: {roc_auc_score(y_test_seq, y_pred_proba):.2f}")
    logging.info(f"MCC: {matthews_corrcoef(y_test_seq, y_pred):.2f}")  # [[9]]

    # Save artifacts
    joblib.dump(preprocessor.text_processor.tfidf, os.path.join('tfidf_vectorizer.pkl'))  # Save TF-IDF Model
    joblib.dump(preprocessor.artifacts, os.path.join('preprocessing_artifacts.joblib'))  # Save all preprocessing artifacts
    model.save(os.path.join('error_critical_predictor.keras'))



# ======================
# 6. Inference Class
# ======================
class ErrorCriticalPredictor:
    def __init__(self, model_path, artifacts_path):
        self.model = load_model(
            model_path,
            custom_objects={'focal_loss': focal_loss, 'TransformerBlock': layers.MultiHeadAttention}
        )
        self.artifacts = joblib.load(artifacts_path)
        self.window_size = self.artifacts['window_size']
        self.text_processor = AdvancedTextProcessor()

    def predict(self, new_df):
        try:
            self._validate_input(new_df)

            # ✅ Ensure TF-IDF is loaded before preprocessing
            self.text_processor.tfidf = joblib.load(os.path.join('tfidf_vectorizer.pkl'))

            X = self._preprocess(new_df)
            if len(X) < self.window_size:
                return self._handle_short_sequence(new_df)

            X_seq, _ = create_sequences(X, np.zeros(len(X)), self.window_size)
            preds = self.model.predict(X_seq).flatten()
            return self._format_predictions(new_df, preds)
        except Exception as e:
            logging.error(f"Prediction error: {str(e)}")
            logging.error(traceback.format_exc())
            return pd.Series(np.nan, index=new_df.index)


    def _preprocess(self, df):
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
        df = df.dropna(subset=['Timestamp'])
        df = self._create_features(df)

        # Target encoding
        for col in ['Source', 'Event ID', 'Task Category']:
            df[f'{col}_enc'] = df[col].map(
                self.artifacts['target_encoders'].get(col, {})
            ).fillna(0.5)

        # Text features
        df['Processed_Message'] = df['Message'].apply(self.text_processor.preprocess_text)
        text_features = self.text_processor.create_text_features(df, training=False)


        # Structured features
        structured_cols = self.artifacts['structured_columns']
        structured = df[structured_cols].fillna(0).values

        combined = np.hstack([structured, text_features])
        return self.artifacts['scaler'].transform(combined)

    def _create_features(self, df):
        dt = df['Timestamp']
        df['hour'] = dt.dt.hour
        df['day_of_week'] = dt.dt.dayofweek
        df['month'] = dt.dt.month
        for col, period in [('hour', 24), ('day_of_week', 7)]:
            df[f'{col}_sin'] = np.sin(2 * np.pi * df[col]/period)
            df[f'{col}_cos'] = np.cos(2 * np.pi * df[col]/period)
        return df

    def _validate_input(self, df):
        missing = set(self.artifacts['required_columns']) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        if df['Timestamp'].isnull().any():
            raise ValueError("Invalid timestamps present")

    def _handle_short_sequence(self, df):
        logging.warning(f"Warning: Need {self.window_size} records, got {len(df)}")
        return pd.Series(0, index=df.index)

    def _format_predictions(self, df, preds):
        full_preds = pd.Series(0.0, index=df.index)
        full_preds.iloc[self.window_size:] = preds
        return full_preds

# ======================
# 7. Main Execution
# ======================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Ensure NLTK data is downloaded [[10]]
    import nltk
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt')

    train_model()
    # Example inference
    new_data = load_data([os.path.join('windows performance.csv')])
    predictor = ErrorCriticalPredictor(os.path.join('error_critical_predictor.keras'), os.path.join('preprocessing_artifacts.joblib'))
    predictions = predictor.predict(new_data)
    new_data['Error_Critical_Probability'] = predictions
    new_data['Predicted_Issue'] = (predictions > 0.5).astype(int)
    logging.info("\nPrediction Results:")
    logging.info(new_data[['Timestamp', 'Message', 'Level', 'Predicted_Issue', 'Error_Critical_Probability']])