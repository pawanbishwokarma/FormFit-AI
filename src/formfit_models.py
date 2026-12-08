"""Classifiers, participant-grouped validation and reporting helpers."""

import math

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from formfit_config import CLASSES, DEV_SUBJECTS, SEEDS
from formfit_features import FEATURES, RULE_FEATURES

MODEL_NAMES = ["Majority baseline", "Geometric rule tree", "Random Forest"]


def build_model(name, seed=42):
    """Return an untrained pipeline (median imputation + classifier)."""
    if name == "Majority baseline":
        clf = DummyClassifier(strategy="most_frequent")
    elif name == "Geometric rule tree":
        clf = DecisionTreeClassifier(
            max_depth=2,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
        )
    elif name == "Random Forest":
        clf = RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError(name)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    return Pipeline([("impute", imputer), ("classifier", clf)])


def predictors(name):
    """Feature list used by each model."""
    return RULE_FEATURES if name == "Geometric rule tree" else FEATURES


def metrics(actual, predicted):
    """Accuracy and three-class macro F1 (absent classes count as zero)."""
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(
            actual, predicted, labels=CLASSES, average="macro", zero_division=0
        ),
    }


def wilson_interval(correct, total, z=1.96):
    """Wilson score 95% interval for a proportion; returns (low, high)."""
    if total == 0:
        return (math.nan, math.nan)
    p = correct / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def validate(data, source, models=MODEL_NAMES, seeds=SEEDS):
    """Leave-one-participant-out validation on development repetitions.

    Returns (out-of-fold predictions, per-fold rows, pooled summary). The
    Random Forest is repeated for each seed; the other models are
    deterministic. Pooled macro F1 is computed once over all out-of-fold
    predictions because one participant contributes a single class.
    """
    d = data.reset_index(drop=True)
    assert d.video.is_unique and d.split.eq("training").all()
    assert set(d.participant) == DEV_SUBJECTS
    assert set(d.label) == set(CLASSES)
    preds, folds = [], []
    for name in models:
        for seed in seeds if name == "Random Forest" else [42]:
            splitter = LeaveOneGroupOut().split(d, d.label, d.participant)
            for fold, (tr, va) in enumerate(splitter, 1):
                a, b = d.iloc[tr], d.iloc[va]
                assert set(a.participant).isdisjoint(b.participant)
                assert set(a.label) == set(CLASSES), "Training fold missing class"
                model = build_model(name, seed)
                cols = predictors(name)
                model.fit(a[cols], a.label)
                y = model.predict(b[cols])
                folds.append(
                    dict(
                        source=source,
                        model=name,
                        seed=seed,
                        fold=fold,
                        participant=b.participant.iloc[0],
                        n=len(b),
                        classes_present=b.label.nunique(),
                        accuracy=accuracy_score(b.label, y),
                    )
                )
                part = b[["video", "participant", "label"]].rename(
                    columns={"label": "actual"}
                )
                preds.append(
                    part.assign(source=source, model=name, seed=seed, predicted=y)
                )
    p = pd.concat(preds, ignore_index=True)
    assert p.groupby(["model", "seed"]).video.nunique().eq(len(d)).all()
    f = pd.DataFrame(folds)
    summary = [
        dict(
            source=source,
            model=name,
            seed=seed,
            n=len(g),
            **metrics(g.actual, g.predicted),
        )
        for (name, seed), g in p.groupby(["model", "seed"])
    ]
    return p, f, pd.DataFrame(summary)


def describe_rule_tree(pipeline, feature_names):
    """Plain-language description of a fitted depth-2 tree.

    Reports the effective rule: a split whose two children predict the same
    class is collapsed, because it does not change any prediction.
    """
    tree = pipeline.named_steps["classifier"].tree_
    classes = pipeline.named_steps["classifier"].classes_

    def leaf_class(node):
        return classes[int(np.argmax(tree.value[node]))]

    def describe(node, depth=0):
        left, right = tree.children_left[node], tree.children_right[node]
        if left == -1:
            return [f"{'  ' * depth}-> {leaf_class(node)}"]
        name = feature_names[tree.feature[node]]
        threshold = tree.threshold[node]
        left_leaf = tree.children_left[left] == -1
        right_leaf = tree.children_left[right] == -1
        if left_leaf and right_leaf and leaf_class(left) == leaf_class(right):
            return [
                f"{'  ' * depth}{name} split at {threshold:.1f} does not change "
                f"the prediction -> {leaf_class(left)}"
            ]
        return (
            [f"{'  ' * depth}if {name} <= {threshold:.1f}:"]
            + describe(left, depth + 1)
            + [f"{'  ' * depth}else:"]
            + describe(right, depth + 1)
        )

    return "\n".join(describe(0))


def split_thresholds(pipeline, feature_names, effective_only=True):
    """Return {feature: [thresholds]} for the internal nodes of a tree.

    With effective_only, a split whose two children are leaves of the same
    class is left out, since it does not change any prediction.
    """
    tree = pipeline.named_steps["classifier"].tree_
    out = {}
    for node in range(tree.node_count):
        left, right = tree.children_left[node], tree.children_right[node]
        if left == -1:
            continue
        both_leaves = tree.children_left[left] == -1 and tree.children_left[right] == -1
        if effective_only and both_leaves:
            if np.argmax(tree.value[left]) == np.argmax(tree.value[right]):
                continue
        out.setdefault(feature_names[tree.feature[node]], []).append(
            float(tree.threshold[node])
        )
    return out
