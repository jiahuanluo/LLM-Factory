import ast
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy.special
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, mean_squared_error
from finetune_checks import ordered_labels, check_split_isolation, validate_float_labels, record_training_run, check_backbone_loading

ROOT = Path(__file__).resolve().parents[1]


class RegressionTests(unittest.TestCase):
    def test_checkpoint_label_order(self):
        config = SimpleNamespace(label2id={"z": 0, "a": 1}, num_labels=2)
        self.assertEqual(ordered_labels(config), ["z", "a"])
        config.label2id = {"z": 1, "a": 3}
        with self.assertRaises(ValueError):
            ordered_labels(config)

    def test_multilabel_metrics_use_scores(self):
        tree = ast.parse((ROOT / "run_classification.py").read_text())
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "compute_metrics")
        namespace = dict(np=np, scipy=scipy, f1_score=f1_score, roc_auc_score=roc_auc_score,
                         roc_curve=roc_curve, mean_squared_error=mean_squared_error,
                         EvalPrediction=object, is_regression=False, is_multi_label=True,
                         metric_name="auc", label_list=["x"])
        exec(compile(ast.Module(body=[function], type_ignores=[]), "metrics", "exec"), namespace)
        result = namespace["compute_metrics"](SimpleNamespace(
            predictions=np.array([[-2.], [-1.], [-.5], [-.1]]), label_ids=np.array([[0], [0], [1], [1]])))
        self.assertEqual(result["auc_x"], 1.)
        self.assertEqual(result["ks_x"], 1.)

    def test_single_label_f1(self):
        tree = ast.parse((ROOT / "run_classification.py").read_text())
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "compute_metrics")
        namespace = dict(np=np, scipy=scipy, f1_score=f1_score, EvalPrediction=object,
                         is_regression=False, is_multi_label=False, metric_name="f1")
        exec(compile(ast.Module(body=[function], type_ignores=[]), "metrics", "exec"), namespace)
        for count in (2, 3):
            result = namespace["compute_metrics"](SimpleNamespace(predictions=np.eye(count), label_ids=np.arange(count)))
            self.assertEqual(result["f1"], 1.)

    def test_overlap_and_fractional_targets(self):
        splits = {"train": Dataset.from_dict({"sentence": ["same"], "label": [0.2]}),
                  "validation": Dataset.from_dict({"sentence": ["same"], "label": [1.]})}
        with self.assertRaises(ValueError):
            check_split_isolation(splits, None)
        with self.assertRaises(ValueError):
            validate_float_labels(splits)

    def test_regression_predict_setup(self):
        tree = ast.parse((ROOT / "run_classification.py").read_text())
        block = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and
                     isinstance(node.test, ast.Name) and node.test.id == "predict_only" and
                     any(isinstance(child, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_config_preloaded" for t in child.targets) for child in node.body))
        config = SimpleNamespace(problem_type="regression", label2id={"LABEL_0":0}, num_labels=1)
        namespace = dict(AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: config),
                         model_args=SimpleNamespace(config_name=None, model_name_or_path="x",
                                                    cache_dir=None, model_revision="main", token=None, trust_remote_code=False),
                         ordered_labels=ordered_labels, logger=SimpleNamespace(info=lambda *a: None))
        exec(compile(ast.Module(body=block.body, type_ignores=[]), "predict", "exec"), namespace)
        self.assertTrue(namespace["is_regression"])
        self.assertEqual(namespace["num_labels"], 1)

    def test_validation_cannot_expand_labels(self):
        for script in ("run_classification.py", "run_multiclass_classification.py"):
            tree = ast.parse((ROOT / script).read_text())
            helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_label_list")
            loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For) and
                        any(isinstance(child, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "unknown" for target in child.targets) for child in ast.walk(node)))
            namespace = dict(raw_datasets={"train": Dataset.from_dict({"label":[0]}),
                                          "validation": Dataset.from_dict({"label":[1]})}, label_list=["0"])
            exec(compile(ast.Module(body=[helper], type_ignores=[]), "labels", "exec"), namespace)
            with self.assertRaises(ValueError):
                exec(compile(ast.Module(body=[loop], type_ignores=[]), "labels", "exec"), namespace)
            self.assertEqual(namespace["label_list"], ["0"])

    def test_multiclass_auc_modes(self):
        tree = ast.parse((ROOT / "run_multiclass_classification.py").read_text())
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "compute_metrics")
        namespace = dict(np=np, scipy=scipy, accuracy_score=accuracy_score,
                         roc_auc_score=roc_auc_score, EvalPrediction=object,
                         data_args=SimpleNamespace(auc_mode="ovr"))
        exec(compile(ast.Module(body=[function], type_ignores=[]), "metrics", "exec"), namespace)
        for count in (3, 4):
            for mode in ("auto", "ovr", "merged_zero"):
                namespace["data_args"].auc_mode = mode
                result = namespace["compute_metrics"](SimpleNamespace(
                    predictions=np.eye(count) * 4, label_ids=np.arange(count)))
                self.assertEqual(result["auc"], 1.)
                self.assertEqual(result["accuracy"], 1.)

    def test_backbone_loading(self):
        parameter, head = object(), object()
        backbone = SimpleNamespace(parameters=lambda: [parameter])
        model = SimpleNamespace(base_model=backbone, named_parameters=lambda: [("encoder.weight", parameter), ("classifier.weight", head)])
        check_backbone_loading(model, {"missing_keys": ["classifier.weight"]})
        with self.assertRaises(ValueError):
            check_backbone_loading(model, {"missing_keys": ["encoder.weight"]})

    def test_resume_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            model = SimpleNamespace(model_name_or_path="base", model_revision="main")
            data = SimpleNamespace(text_column_names=None, max_seq_length=32)
            args = SimpleNamespace(seed=42, process_index=0)
            split = {"train": Dataset.from_dict({"sentence":["a"],"label":[0]})}
            record_training_run(directory, None, split, model, data, args)
            checkpoint = Path(directory)/"checkpoint-1"
            checkpoint.mkdir()
            record_training_run(directory, str(checkpoint), split, model, data, args)
            args.seed = 43
            with self.assertRaises(ValueError):
                record_training_run(directory, str(checkpoint), split, model, data, args)


if __name__ == "__main__":
    unittest.main()
