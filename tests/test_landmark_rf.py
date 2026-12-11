import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from preprocessing.crop_hand import landmark_features
from training.landmark.random_forest.data import build_features, split_train_val


def fake_hands(count=260, seed=123):
    rng = np.random.default_rng(seed)
    hands = rng.normal(0.5, 0.08, size=(count, 21, 3)).astype(np.float32)
    hands[:, 0, :] = [0.5, 0.5, 0.0]
    labels = np.repeat(np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), count // 26)
    return hands, labels


def test_build_features_shape():
    hands, _ = fake_hands()
    features = build_features(hands)
    assert features.shape == (260, 63)


def test_train_save_load_and_predict(tmp_path):
    hands, labels = fake_hands()
    features = build_features(hands)
    model = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
    model.fit(features, labels)

    path = tmp_path / "landmark_rf.joblib"
    bundle = {"model": model, "classes": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), "sklearn_version": "test"}
    joblib.dump(bundle, path)
    loaded = joblib.load(path)

    probabilities = loaded["model"].predict_proba(build_features(hands[:1]))[0]
    letter = loaded["classes"][int(np.argmax(probabilities))]
    confidence = float(np.max(probabilities))

    assert letter in loaded["classes"]
    assert 0.0 <= confidence <= 1.0


def test_split_keeps_all_classes_in_both_parts():
    hands, labels = fake_hands()
    features = build_features(hands)
    train_features, val_features, train_labels, val_labels = split_train_val(
        features, labels, seed=42, val_size=0.15
    )

    assert len(train_features) > 0
    assert len(val_features) > 0
    assert set(train_labels) == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert set(val_labels) == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def test_shift_and_scale_invariance():
    hands, _ = fake_hands(count=26)
    hand = hands[0].copy()
    original = landmark_features(hand)

    shifted = hand.copy()
    shifted[:, :2] += 0.2
    shift_difference = np.max(np.abs(original - landmark_features(shifted)))

    wrist = hand[0].copy()
    scaled = wrist + 1.5 * (hand - wrist)
    scale_difference = np.max(np.abs(original - landmark_features(scaled)))

    assert shift_difference < 1e-5
    assert scale_difference < 1e-5
