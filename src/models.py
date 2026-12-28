"""Fase 2 — Constructores de DenseNet121 y EfficientNetB0 (Stage 1 y Stage 2)."""

from __future__ import annotations

from typing import Dict, Tuple

import tensorflow as tf
from tensorflow.keras import layers, models

from src.config import CFG


def build_cnn_model(architecture: str, seed: int = CFG.seed) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Construye una CNN preentrenada en ImageNet con cabeza de clasificación binaria común:
    GlobalAveragePooling2D -> BatchNormalization -> Dropout(0.4) -> Dense(128, relu)
    -> Dropout(0.3) -> Dense(1, sigmoid).

    Nota: la normalización específica (densenet.preprocess_input / efficientnet.preprocess_input)
    se aplica en el pipeline de datos y en la función de inferencia para garantizar paridad
    estricta entre Keras, LIME, ONNX y la API REST.
    """
    input_shape = (*CFG.image_size, CFG.channels)
    arch = architecture.lower()

    if arch == "densenet121":
        base_model = tf.keras.applications.DenseNet121(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
    elif arch == "efficientnetb0":
        base_model = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=input_shape
        )
    else:
        raise ValueError(f"Arquitectura no soportada: {architecture}")

    # Etapa 1: congelar completamente la base convolucional
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(CFG.dropout_head_1, seed=seed, name="head_dropout_1")(x)
    x = layers.Dense(CFG.dense_units, activation="relu", name="head_dense")(x)
    x = layers.Dropout(CFG.dropout_head_2, seed=seed + 1, name="head_dropout_2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="prob_pneumonia")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=f"{arch}_pneumonia_classifier")
    return model, base_model


def compile_model(model: tf.keras.Model, learning_rate: float) -> tf.keras.Model:
    """Compila con BinaryCrossentropy, Adam y métricas clínicas clave."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(curve="ROC", name="auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def unfreeze_top_layers_for_finetuning(
    base_model: tf.keras.Model,
    unfreeze_ratio: float = CFG.fine_tune_unfreeze_ratio,
) -> Dict[str, int]:
    """
    Descongela el bloque superior (`unfreeze_ratio`) de la base convolucional
    manteniendo TODAS las capas BatchNormalization congeladas por estabilidad numérica.
    """
    base_model.trainable = True
    n_layers = len(base_model.layers)
    cutoff = int(n_layers * (1.0 - unfreeze_ratio))

    frozen_layers = 0
    unfrozen_layers = 0
    bn_kept_frozen = 0

    for idx, layer in enumerate(base_model.layers):
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            frozen_layers += 1
            bn_kept_frozen += 1
        elif idx < cutoff:
            layer.trainable = False
            frozen_layers += 1
        else:
            layer.trainable = True
            unfrozen_layers += 1

    return {
        "base_layers_total": n_layers,
        "cutoff_index": cutoff,
        "base_layers_frozen": frozen_layers,
        "base_layers_unfrozen": unfrozen_layers,
        "bn_layers_kept_frozen": bn_kept_frozen,
    }


def count_parameters(model: tf.keras.Model) -> Dict[str, int]:
    """Cuenta exacta de parámetros totales, entrenables y no entrenables."""
    trainable = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
    non_trainable = int(sum(tf.size(w).numpy() for w in model.non_trainable_weights))
    return {
        "total_params": trainable + non_trainable,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }
