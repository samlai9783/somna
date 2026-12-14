"""Train on SHHS, freeze by common-validation macro-F1, then score external sleep once."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

# SciPy reads this at import time; needed by scikit-learn's optional GPU dispatch.
os.environ.setdefault("SCIPY_ARRAY_API", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn import config_context
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils._array_api import move_estimator_to
from filelock import FileLock
from threadpoolctl import threadpool_limits

from engineer_features import DEFAULT_WINDOWS, KEYS, METADATA, feature_schema
from level1.schema import STAGES

CLASSES = list(range(len(STAGES)))
FEATURES = {
    "Majority": [],
    "LR-1": ["hr_current"],
    "LR-2": ["hr_current", "hr_mean_10", "hr_std_10", "hr_delta_1", "hr_slope_10"],
    "LR-3": [c for c in feature_schema(DEFAULT_WINDOWS).names if c not in METADATA],
}


def read_minutes(level1, level2, source):
    labels = pd.read_parquet(
        level1 / f"{source}_minutes.parquet", columns=KEYS + ["split", "sleep_stage", "stage_valid"]
    )
    features = pd.read_parquet(
        level2 / f"{source}_features.parquet", columns=KEYS + ["split"] + FEATURES["LR-3"]
    )
    # One-to-one outer join also catches extra or missing keys on either side.
    data = labels.merge(features, on=KEYS + ["split"], how="outer", validate="one_to_one", indicator=True)
    if (
        not data["_merge"].eq("both").all()
        or data.duplicated(KEYS).any()
        or data[KEYS + ["split", "stage_valid"]].isna().any().any()
        or not data.source.eq(source).all()
    ):
        raise ValueError(f"Minute keys or split assignments disagree for {source}")
    target = data.sleep_stage
    if not target.notna().eq(data.stage_valid).all() or not target.dropna().isin(CLASSES).all():
        raise ValueError("Invalid four-class target or validity flag")
    return data.drop(columns="_merge")


def load_shhs(level1, level2):
    data = read_minutes(level1, level2, "shhs")
    manifest = pd.read_csv(level1 / "split_manifest.csv").set_index("participant_id")
    if (
        not manifest.index.is_unique
        or not data.split.eq(data.participant_id.map(manifest.split)).all()
        or set(data.participant_id) != set(manifest.index)
        or manifest.split.value_counts().to_dict() != {"train": 2081, "validation": 520}
    ):
        raise ValueError("SHHS data disagree with the expected participant split")
    return data


def load_primary(level1, level2):
    data = read_minutes(level1, level2, "wearable")
    if not data.split.eq("external_test").all() or data.participant_id.nunique() != 1:
        raise ValueError("Invalid wearable partition")
    manifest = pd.read_csv(
        level1 / "wearable_session_manifest.csv",
        usecols=[
            "participant_id",
            "session_id",
            "session_type",
            "processing_status",
            "primary_overnight_eligible",
            "complete_minutes",
        ],
    )
    keep = manifest[manifest.primary_overnight_eligible.eq(True)]
    if not (keep.processing_status.eq("processed") & keep.session_type.eq("overnight")).all():
        raise ValueError("Invalid primary wearable session")
    primary = data.merge(
        keep[["participant_id", "session_id"]],
        on=["participant_id", "session_id"],
        how="inner",
        validate="many_to_one",
    )
    if primary.empty or len(primary) != keep.complete_minutes.sum():
        raise ValueError("Incomplete primary wearable population")
    return primary


def backend(device):
    if device == "cpu":
        return None, "CPU selected"
    try:
        import cupy as cp
    except ImportError:
        reason = "CuPy is unavailable"
    else:
        try:
            if cp.cuda.runtime.getDeviceCount() > 0:
                return cp, cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
            reason = "no CUDA device is exposed"
        except cp.cuda.runtime.CUDARuntimeError as error:
            reason = str(error)
    if device == "cuda":
        raise RuntimeError("CUDA training requested but unavailable: " + reason)
    return None, reason


def eligibility(data, columns):
    valid = data.stage_valid.to_numpy(dtype=bool)
    for col in columns:
        valid = valid & np.isfinite(data[col].to_numpy(dtype=float))
    return valid


def inputs(data, mask, columns):
    if not columns:
        return np.zeros((np.count_nonzero(mask), 1), dtype=np.uint8)
    return np.ascontiguousarray(data.loc[mask, columns].to_numpy(), dtype=np.float64)


def fit_model(x, y, family, weight, cp):
    started = perf_counter()
    if family == "Majority":
        model = DummyClassifier(strategy="most_frequent").fit(x, y)
        return model, dict(
            fit_seconds=perf_counter() - started, backend="cpu", iterations=0, convergence="not_applicable"
        )
    scaler = StandardScaler()
    # scikit-learn 1.9 uses l1_ratio=0 for pure L2; lbfgs fits the joint multiclass loss.
    lr = LogisticRegression(
        C=1.0, l1_ratio=0.0, max_iter=1000, random_state=42, solver="lbfgs", class_weight=weight
    )
    with warnings.catch_warnings(record=True) as caught, config_context(array_api_dispatch=cp is not None):
        warnings.simplefilter("always", ConvergenceWarning)
        if cp is not None:
            x, y = cp.asarray(x), cp.asarray(y)
        transformed = scaler.fit_transform(x)
        lr.fit(transformed, y)
        if cp is not None:
            if not isinstance(lr.coef_, cp.ndarray):
                raise RuntimeError("LogisticRegression did not produce CUDA coefficients")
            cp.cuda.get_current_stream().synchronize()
            lr = move_estimator_to(lr, np, "cpu")
            scaler = move_estimator_to(scaler, np, "cpu")
    if list(lr.classes_) != CLASSES:
        raise ValueError("Eligible training data do not contain all four stages")
    failed = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return Pipeline([("scaler", scaler), ("logistic", lr)]), dict(
        fit_seconds=perf_counter() - started,
        backend="cuda" if cp is not None else "cpu",
        iterations=int(np.max(lr.n_iter_)),
        convergence="warning" if failed else "converged",
    )


def evaluate(model, data, columns, mask, native, population, model_info):
    y = data.sleep_stage.to_numpy()[mask].astype(np.int64)
    if not len(y):
        raise ValueError(f"No eligible minutes for {population}")
    pred = model.predict(inputs(data, mask, columns))
    report = classification_report(
        y, pred, labels=CLASSES, target_names=STAGES, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y, pred, labels=CLASSES)
    labeled = int(data.stage_valid.sum())
    result = dict(
        **model_info,
        population=population,
        total_minutes=len(data),
        labeled=labeled,
        missing_target=len(data) - labeled,
        missing_features_labeled=labeled - int(native.sum()),
        additional_excluded_for_common=int(native.sum()) - len(y),
        samples=len(y),
        coverage_pct=100 * len(y) / len(data),
        accuracy=float(np.mean(y == pred)),
        macro_f1=report["macro avg"]["f1-score"],
        weighted_f1=report["weighted avg"]["f1-score"],
        balanced_accuracy=balanced_accuracy_score(y, pred),
    )
    return result, {"class_order": STAGES, "confusion_matrix": matrix.tolist(), "classification": report}


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(level1, level2, out, device):
    cp, reason = backend(device)
    print(f"LR fitting on {'CUDA' if cp is not None else 'CPU'} ({reason})", flush=True)
    data = load_shhs(level1, level2)
    training = data[data.split.eq("train")]
    validation = data[data.split.eq("validation")]
    del data
    common = eligibility(validation, FEATURES["LR-3"])
    rows, details = [], {}
    features_by_model = {}
    (out / "models").mkdir()
    for family, cols in FEATURES.items():
        fit_mask = eligibility(training, cols)
        native_val = eligibility(validation, cols)
        x = inputs(training, fit_mask, cols)
        y = training.sleep_stage.to_numpy()[fit_mask].astype(np.int64)
        for weight in [None] if family == "Majority" else [None, "balanced"]:
            name = family if family == "Majority" else family + "_" + (weight or "default")
            print(f"Fitting {name} on {len(y):,} SHHS training minutes", flush=True)
            model, timing = fit_model(x, y, family, weight, cp)
            info = dict(
                model=name, family=family, class_weight=weight or "default", n_features=len(cols), **timing
            )
            features_by_model[name] = cols
            joblib.dump({"pipeline": model, "features": cols}, out / "models" / (name + ".joblib"))
            details[name] = {}
            for pop, df, mask, native in [
                ("train", training, fit_mask, fit_mask),
                ("validation_native", validation, native_val, native_val),
                ("validation_common", validation, common, native_val),
            ]:
                row, details[name][pop] = evaluate(model, df, cols, mask, native, pop, info)
                rows.append(row)
            print(
                f"{name}: common macro-F1 {rows[-1]['macro_f1']:.4f}, fit {timing['fit_seconds']:.2f}s",
                flush=True,
            )
    results = pd.DataFrame(rows)
    candidates = results[(results.population == "validation_common") & (results.family != "Majority")]
    winner = candidates.sort_values(["macro_f1", "n_features", "model"], ascending=[False, True, True]).iloc[
        0
    ]
    model_path = Path("models") / (winner.model + ".joblib")
    selection = dict(
        model=winner.model,
        features=features_by_model[winner.model],
        model_path=str(model_path),
        sha256=digest(out / model_path),
        criterion="Highest SHHS common-validation macro-F1",
        validation_macro_f1=float(winner.macro_f1),
        class_order=STAGES,
        backend=winner.backend,
        device_requested=device,
        device_info=reason,
        sklearn_version=sklearn.__version__,
        training_participants=training.participant_id.nunique(),
        validation_participants=validation.participant_id.nunique(),
    )
    results.to_csv(out / "results.csv", index=False)
    save_json(out / "classification_reports.json", details)
    save_json(out / "selection.json", selection)


def evaluate_external(level1, level2, source, out):
    selection = json.loads((source / "selection.json").read_text())
    results = pd.read_csv(source / "results.csv")
    details = json.loads((source / "classification_reports.json").read_text())
    model_path = source / selection["model_path"]
    if digest(model_path) != selection["sha256"]:
        raise ValueError("Frozen model checksum mismatch")
    if results.population.eq("wearable_primary").any():
        raise ValueError("External evaluation already recorded for this training run")
    chosen = selection["model"]
    bundle = joblib.load(model_path)
    if bundle["features"] != selection["features"]:
        raise ValueError("Frozen feature ordering mismatch")
    primary = load_primary(level1, level2)
    mask = eligibility(primary, bundle["features"])
    fields = [
        "model",
        "family",
        "class_weight",
        "n_features",
        "backend",
        "iterations",
        "convergence",
        "fit_seconds",
    ]
    info = results.loc[results.model.eq(chosen), fields].iloc[0].to_dict()
    row, details[chosen]["wearable_primary"] = evaluate(
        bundle["pipeline"], primary, bundle["features"], mask, mask, "wearable_primary", info
    )
    pd.concat([results, pd.DataFrame([row])], ignore_index=True).to_csv(out / "results.csv", index=False)
    save_json(out / "classification_reports.json", details)
    print(
        f"Frozen {chosen}: wearable macro-F1 {row['macro_f1']:.4f} on {row['samples']:,} minutes", flush=True
    )


def comparison(results):
    train_rows = results[results.population.eq("train")].set_index("model")
    rows = results[results.population.eq("validation_common")].copy()
    rows["training_accuracy"] = rows.model.map(train_rows.accuracy)
    rows["training_samples"] = rows.model.map(train_rows.samples)
    return rows


def table(headers, records):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in records)])


def report(out, selection):
    results = pd.read_csv(out / "results.csv")
    details = json.loads((out / "classification_reports.json").read_text())
    winner = selection["model"]
    comp = comparison(results)
    vals = comp.set_index("model")
    chosen = vals.loc[winner]
    charts = out / "plots"
    charts.mkdir(exist_ok=True)
    for pop in ["train", "validation_native", "validation_common"]:
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.7), layout="constrained")
        panels = [(name, pop) for name in comp.model]
        if pop == "validation_common" and "wearable_primary" in details[winner]:
            panels.append((winner, "wearable_primary"))
        for ax, (name, cohort) in zip(axes.flat, panels):
            matrix = np.array(details[name][cohort]["confusion_matrix"])
            norm = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
            ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
            for i, j in np.ndindex(matrix.shape):
                ax.text(
                    j,
                    i,
                    f"{100 * norm[i, j]:.0f}%",
                    ha="center",
                    va="center",
                    color="white" if norm[i, j] > 0.55 else "black",
                    fontsize=8,
                )
            ax.set(
                xticks=CLASSES,
                xticklabels=STAGES,
                yticks=CLASSES,
                yticklabels=STAGES,
                title=name if cohort != "wearable_primary" else winner + " · wearable",
            )
        for ax in list(axes.flat)[len(panels) :]:
            ax.set_visible(False)
        fig.suptitle("Confusion matrices · " + pop.replace("_", " ") + " · % of true stage")
        fig.supxlabel("Predicted stage")
        fig.supylabel("True stage")
        fig.savefig(charts / f"confusion_{pop}.png", dpi=125)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    comp.set_index("model")[["accuracy", "macro_f1", "balanced_accuracy"]].plot.bar(ax=ax, rot=25)
    ax.set(
        title=f"SHHS common validation · {int(chosen.samples):,} minutes",
        ylim=(0, 1),
        ylabel="Score",
        xlabel="",
    )
    fig.savefig(charts / "model_comparison.png", dpi=140)
    plt.close(fig)
    sections = [
        "# Multinomial logistic regression baseline",
        f"Selected **{winner}** on the common SHHS validation set with macro-F1 "
        f"**{chosen.macro_f1:.4f}**. Selection preceded external evaluation. The saved model is the "
        "SHHS training fit. Its SHA-256 digest and ordered inputs are in selection.json.",
        f"SHHS contributed {selection['training_participants']:,} training participants and "
        f"{selection['validation_participants']:,} validation participants. Training used each model's "
        "labeled complete-feature rows. All eligible training labels determined the majority class. "
        "The same validation minutes with all 26 features and a target were used for selection. "
        "Ties favor fewer features, then lexicographic model name.",
        f"Fit backend: {selection['backend'].upper()}. scikit-learn {selection['sklearn_version']}. "
        "StandardScaler used only the relevant SHHS training rows. L-BFGS fit the four-class softmax "
        "loss with L2, C=1.0, max_iter=1000, tolerance 0.0001 and seed 42. Balanced class weights "
        "use the eligible training labels for each configuration. Timings include scaling and fitting.",
        "## Training and common-validation comparison",
        table(
            [
                "Model",
                "Features",
                "Train n",
                "Train accuracy",
                "Val n",
                "Val accuracy",
                "Macro-F1",
                "Weighted-F1",
                "Balanced accuracy",
                "Fit s",
                "Iterations",
                "Convergence",
            ],
            [
                (
                    r.model,
                    r.n_features,
                    f"{r.training_samples:,}",
                    f"{r.training_accuracy:.4f}",
                    f"{r.samples:,}",
                    f"{r.accuracy:.4f}",
                    f"{r.macro_f1:.4f}",
                    f"{r.weighted_f1:.4f}",
                    f"{r.balanced_accuracy:.4f}",
                    f"{r.fit_seconds:.2f}",
                    r.iterations,
                    r.convergence,
                )
                for r in comp.itertuples()
            ],
        ),
        "## Native training and validation metrics",
        table(
            ["Model", "Population", "Samples", "Accuracy", "Macro-F1", "Weighted-F1", "Balanced accuracy"],
            [
                (
                    r.model,
                    r.population,
                    f"{r.samples:,}",
                    f"{r.accuracy:.4f}",
                    f"{r.macro_f1:.4f}",
                    f"{r.weighted_f1:.4f}",
                    f"{r.balanced_accuracy:.4f}",
                )
                for r in results[results.population.isin(["train", "validation_native"])].itertuples()
            ],
        ),
        "## Complete-case coverage",
        "Missing-feature counts are among labeled minutes. Coverage uses all minutes in the indicated "
        "population. The common-validation restriction can exclude additional otherwise usable rows. "
        "All members of a feature family share the same native eligibility.",
        table(
            [
                "Family",
                "Population",
                "All minutes",
                "Missing label",
                "Labeled, missing features",
                "Extra common exclusions",
                "Evaluated",
                "Coverage",
            ],
            [
                (
                    r.family,
                    r.population,
                    f"{r.total_minutes:,}",
                    f"{r.missing_target:,}",
                    f"{r.missing_features_labeled:,}",
                    f"{r.additional_excluded_for_common:,}",
                    f"{r.samples:,}",
                    f"{r.coverage_pct:.2f}%",
                )
                for r in results.drop_duplicates(["family", "population"]).itertuples()
            ],
        ),
    ]
    for pop in ("validation_common", "wearable_primary"):
        if pop not in details[winner]:
            continue
        metrics = details[winner][pop]["classification"]
        row = results[results.model.eq(winner) & results.population.eq(pop)].iloc[0]
        hardest = min(STAGES, key=lambda stage: metrics[stage]["f1-score"])
        sections += [
            "## "
            + (
                "Selected model on common SHHS validation"
                if pop == "validation_common"
                else "Frozen model on the primary overnight wearable population"
            ),
            f"{int(row.samples):,} of {int(row.total_minutes):,} minutes qualified "
            f"({row.coverage_pct:.2f}%). Accuracy {row.accuracy:.4f}, macro-F1 {row.macro_f1:.4f}, "
            f"weighted-F1 {row.weighted_f1:.4f}, balanced accuracy {row.balanced_accuracy:.4f}. "
            f"{hardest} had the lowest class F1.",
            table(
                ["Class", "Precision", "Recall", "F1", "Support"],
                [
                    (
                        s,
                        *(f"{metrics[s][k]:.4f}" for k in ("precision", "recall", "f1-score")),
                        f"{int(metrics[s]['support']):,}",
                    )
                    for s in STAGES
                ],
            ),
        ]
    majority_class = STAGES[
        int(np.argmax(np.array(details["Majority"]["train"]["confusion_matrix"]).sum(axis=0)))
    ]
    improvement = (
        vals.loc[vals.family.eq("LR-3"), "macro_f1"].max()
        - vals.loc[vals.family.eq("LR-1"), "macro_f1"].max()
    )
    sections += [
        "## Interpretation",
        f"The most frequent SHHS training label was {majority_class}. Using the best weight setting "
        f"for each family, the 26-feature fit changed validation macro-F1 by {improvement:+.4f} "
        "relative to current BPM alone.",
        "Best common-validation macro-F1 by feature set: "
        + ", ".join(
            f"{family} {vals.loc[vals.family.eq(family), 'macro_f1'].max():.4f}"
            for family in ("LR-1", "LR-2", "LR-3")
        )
        + ". The comparison keeps validation minutes fixed. Different complete-case training "
        "populations also contribute to differences between feature sets.",
        "External scores describe agreement with device-estimated stages for one person. "
        "Sparse or missing BPM reduces coverage. Precision, recall, F1, supports and raw four-class "
        "confusion counts for every evaluated population are in classification_reports.json. "
        "Aggregate metrics and exclusions are in results.csv. Plots use row-normalized matrices.",
    ]
    (out / "baseline_report.md").write_text("\n\n".join(sections) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "evaluate"])
    parser.add_argument("--level1", type=Path, default=Path("outputs/level1"))
    parser.add_argument("--level2", type=Path, default=Path("outputs/level2"))
    parser.add_argument("--out", type=Path, default=Path("outputs/baseline"))
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Training backend; cuda requires a physical GPU and CuPy",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with (
        FileLock(args.out / ".run.lock"),
        TemporaryDirectory(dir=args.out) as tmp,
        threadpool_limits(4),
    ):
        staging = Path(tmp)
        if args.phase == "train":
            train(args.level1, args.level2, staging, args.device)
            selection = json.loads((staging / "selection.json").read_text())
        else:
            if (args.out / "results.csv").exists() and pd.read_csv(args.out / "results.csv").population.eq(
                "wearable_primary"
            ).any():
                print("External evaluation already recorded in results.csv.")
                return
            evaluate_external(args.level1, args.level2, args.out, staging)
            selection = json.loads((args.out / "selection.json").read_text())
        report(staging, selection)
        for path in sorted(
            (p for p in staging.rglob("*") if p.is_file()), key=lambda p: p.name == "results.csv"
        ):
            dest = args.out / path.relative_to(staging)
            dest.parent.mkdir(parents=True, exist_ok=True)
            path.replace(dest)
    print(f"Saved {args.phase} results in {args.out}", flush=True)


if __name__ == "__main__":
    main()
