"""Recurrent models: LSTM, BiLSTM, dual output BiLSTM and the ComplainSense attention model."""

from tf_keras import layers, regularizers
from tf_keras.callbacks import EarlyStopping
from tf_keras.models import Model

from . import config


def _recurrent(units: int, return_sequences: bool = False) -> layers.LSTM:
    return layers.LSTM(units, return_sequences=return_sequences, dropout=0.2,
                       kernel_regularizer=regularizers.l2(1e-4))


def _embedded_input(mask_zero: bool = True):
    inputs = layers.Input((config.MAX_LEN,))
    x = layers.Embedding(config.MAX_WORDS, config.EMBED_DIM, mask_zero=mask_zero)(inputs)
    return inputs, layers.SpatialDropout1D(0.2)(x)


def _compile_single(model: Model) -> Model:
    model.compile("adam", "categorical_crossentropy", ["accuracy"])
    return model


def _compile_dual(model: Model) -> Model:
    model.compile(
        "adam",
        {"cat": "categorical_crossentropy", "pri": "categorical_crossentropy"},
        loss_weights=config.LOSS_WEIGHTS,
        metrics={"cat": "accuracy", "pri": "accuracy"},
    )
    return model


def build_lstm(n_classes: int) -> Model:
    inputs, x = _embedded_input()
    x = _recurrent(64)(x)
    x = layers.Dropout(0.4)(x)
    return _compile_single(Model(inputs, layers.Dense(n_classes, activation="softmax")(x)))


def build_bilstm(n_classes: int) -> Model:
    inputs, x = _embedded_input()
    x = layers.Bidirectional(_recurrent(64))(x)
    x = layers.Dropout(0.4)(x)
    return _compile_single(Model(inputs, layers.Dense(n_classes, activation="softmax")(x)))


def build_dual_bilstm(n_categories: int, n_priorities: int) -> Model:
    inputs, x = _embedded_input()
    x = layers.Bidirectional(_recurrent(64))(x)
    x = layers.Dropout(0.4)(x)
    outputs = [layers.Dense(n_categories, activation="softmax", name="cat")(x),
               layers.Dense(n_priorities, activation="softmax", name="pri")(x)]
    return _compile_dual(Model(inputs, outputs))


def build_complainsense(n_categories: int, n_priorities: int) -> Model:
    """BiLSTM encoder, four head self attention with residual and norm, two softmax heads."""
    inputs, x = _embedded_input(mask_zero=False)
    x = layers.Bidirectional(_recurrent(64, return_sequences=True))(x)
    attention = layers.MultiHeadAttention(num_heads=4, key_dim=16, dropout=0.1)(x, x)
    x = layers.LayerNormalization()(layers.Add()([x, attention]))
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    outputs = [layers.Dense(n_categories, activation="softmax", name="cat")(x),
               layers.Dense(n_priorities, activation="softmax", name="pri")(x)]
    return _compile_dual(Model(inputs, outputs))


def train(model: Model, x, y, epochs: int = config.MAX_EPOCHS):
    """Fit with early stopping on validation loss and restore the best weights."""
    stop = EarlyStopping(monitor="val_loss", patience=config.PATIENCE, restore_best_weights=True)
    return model.fit(x, y, validation_split=config.VALIDATION_SPLIT, epochs=epochs,
                     batch_size=config.BATCH_SIZE, verbose=0, callbacks=[stop])
