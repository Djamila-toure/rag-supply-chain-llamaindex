"""Fine-tuning d'un petit réseau de neurones avec TensorFlow / Keras.

1. Pré-entraînement sur une tâche générale (messages de service client).
2. Nouvelle tête pour classer des tickets supply chain, couches apprises gelées.
3. Dégel et ajustement avec un faible taux d'apprentissage.

Il ne s'agit PAS du fine-tuning d'un LLM. Les données sont générées par gabarits.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

SOURCE = {  # tâche générale
    0: ["commande", "panier", "achat", "article"],
    1: ["compte", "mot de passe", "connexion", "identifiant"],
    2: ["paiement", "facture", "remboursement", "carte"],
}
TARGET = {  # tâche supply chain
    0: ["rupture de stock", "stock épuisé", "référence manquante", "rayon vide"],
    1: ["retard de livraison", "camion en retard", "livraison non reçue", "délai dépassé"],
    2: ["palette endommagée", "produit abîmé", "défaut qualité", "colis cassé"],
    3: ["erreur de facture", "montant incorrect", "double facturation", "prix différent"],
}
TRAIN = ["{} signalé ce matin", "nous avons un problème : {}", "{} sur le site de Lyon", "urgent, {}"]
TEST = ["bonjour, je constate {}", "{} depuis hier, merci de vérifier"]


def dataset(groups, templates):
    pairs = [(t.format(w), label) for label, words in groups.items() for w in words for t in templates]
    texts, labels = zip(*pairs)
    return tf.constant(texts), np.array(labels)


def compile_model(model, rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def run(seed: int = 7) -> dict:
    tf.keras.utils.set_random_seed(seed)
    source_x, source_y = dataset(SOURCE, TRAIN)
    train_x, train_y = dataset(TARGET, TRAIN)
    test_x, test_y = dataset(TARGET, TEST)

    vectorize = layers.TextVectorization(output_sequence_length=12)
    vectorize.adapt(tf.concat([source_x, train_x], 0))
    base = tf.keras.Sequential([
        layers.Embedding(vectorize.vocabulary_size(), 32, mask_zero=True),
        layers.GlobalAveragePooling1D(),
        layers.Dense(32, activation="relu"),
    ])

    # 1. pré-entraînement
    source_model = compile_model(tf.keras.Sequential([base, layers.Dense(3, activation="softmax")]), 0.01)
    source_model.fit(vectorize(source_x), source_y, epochs=30, batch_size=8, verbose=0)

    # 2. base gelée, nouvelle tête
    base.trainable = False
    model = compile_model(tf.keras.Sequential([base, layers.Dense(4, activation="softmax")]), 0.02)
    model.fit(vectorize(train_x), train_y, epochs=30, batch_size=8, verbose=0)
    frozen = model.evaluate(vectorize(test_x), test_y, verbose=0)[1]

    # 3. fine-tuning
    base.trainable = True
    compile_model(model, 0.003)  # recompiler après le dégel
    model.fit(vectorize(train_x), train_y, epochs=40, batch_size=8, verbose=0)
    tuned = model.evaluate(vectorize(test_x), test_y, verbose=0)[1]
    return {"frozen": float(frozen), "fine_tuned": float(tuned)}


if __name__ == "__main__":
    scores = run()
    print(f"Base gelée : {scores['frozen']:.0%} | après fine-tuning : {scores['fine_tuned']:.0%}")
