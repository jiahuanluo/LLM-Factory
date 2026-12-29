"""Shared validation for classification entry points."""
import hashlib
import json
import math
from pathlib import Path


def ordered_labels(config):
    mapping = config.label2id or {}
    if sorted(mapping.values()) != list(range(config.num_labels)):
        raise ValueError("label2id must contain contiguous IDs matching num_labels")
    return [str(label) for label, index in sorted(mapping.items(), key=lambda item: item[1])]


def validate_float_labels(datasets):
    for name, dataset in datasets.items():
        if "label" not in dataset.column_names:
            continue
        for value in dataset["label"]:
            if not math.isfinite(value) or value != int(value):
                raise ValueError(f"{name}: fractional/nonfinite class label {value}; use do_regression for continuous targets")


def check_split_isolation(datasets, text_columns):
    """Reject exact input duplicates across train and held-out sets."""
    if "train" not in datasets:
        return
    columns = [c.strip() for c in (text_columns or "sentence").split(",")]
    def fingerprints(dataset):
        for row in dataset.select_columns(columns):
            value = json.dumps([row[c] for c in columns], ensure_ascii=False, sort_keys=True)
            yield hashlib.sha256(value.encode()).digest()
    train = set(fingerprints(datasets["train"]))
    for name, dataset in datasets.items():
        if name == "train":
            continue
        overlap = sum(key in train for key in fingerprints(dataset))
        if overlap:
            raise ValueError(f"Data overlap: train / {name}: {overlap} matching inputs. Resolve split provenance before training.")


def record_training_run(output_dir, checkpoint, datasets, model_args, data_args, training_args):
    """Check data/model identity before resuming and save provenance atomically."""
    manifest = {
        "model": model_args.model_name_or_path,
        "revision": model_args.model_revision,
        "splits": {name: {"fingerprint": ds._fingerprint, "rows": len(ds)}
                   for name, ds in datasets.items() if name == "train" or name.startswith("validation")},
        "text_columns": data_args.text_column_names,
        "max_seq_length": data_args.max_seq_length,
        "seed": training_args.seed,
    }
    path = Path(output_dir) / "run_manifest.json"
    if path.exists() and not checkpoint and not getattr(training_args, "overwrite_output_dir", False):
        raise FileExistsError("Existing run provenance found. Use a new output directory or resume its checkpoint.")
    if checkpoint:
        source = Path(checkpoint).parent / "run_manifest.json"
        if not source.exists():
            raise ValueError("Checkpoint has no run_manifest.json. Verify the legacy run provenance before resuming.")
        if json.loads(source.read_text()) != manifest:
            raise ValueError("Checkpoint data/model provenance differs from the requested run")
    if training_args.process_index == 0:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        temporary.replace(path)


def check_backbone_loading(model, loading_info):
    backbone = model.base_model
    if backbone is model:
        # Models without base_model_prefix require architecture-specific review.
        return
    parameter_ids = {id(parameter) for parameter in backbone.parameters()}
    names = {name for name, parameter in model.named_parameters() if id(parameter) in parameter_ids}
    missing = set(loading_info.get("missing_keys", []))
    mismatched = {entry[0] if isinstance(entry, (list, tuple)) else entry
                  for entry in loading_info.get("mismatched_keys", [])}
    invalid = names & (missing | mismatched)
    if invalid:
        raise ValueError(f"Pretrained backbone was not fully loaded: {sorted(invalid)}")
