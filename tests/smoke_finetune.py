"""Isolated CPU integration checks using a tiny locally generated BERT."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    base = work / "base"
    base.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "train", "valid", "sample"] + [str(i) for i in range(32)]
    (base / "vocab.txt").write_text("\n".join(words))
    BertTokenizerFast(vocab_file=str(base / "vocab.txt")).save_pretrained(base)
    BertForSequenceClassification(BertConfig(vocab_size=len(words),hidden_size=16,
        num_hidden_layers=1,num_attention_heads=2,intermediate_size=24)).save_pretrained(base)

    def run(script, config):
        path = work / "task.json"
        path.write_text(json.dumps(config))
        result = subprocess.run([sys.executable,str(root/script),str(path)],cwd=root,
                                capture_output=True,text=True,env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        if result.returncode:
            raise RuntimeError(result.stdout[-1500:] + result.stderr[-4000:])

    for task, script in [("binary","run_classification.py"),("regression","run_classification.py"),
                         ("multi","run_multiclass_classification.py"), ("multilabel","run_classification.py")]:
        for split in ("train","valid"):
            records = [{"sentence":f"{split} sample {i}", "label":float(i)/10 if task=="regression" else ([str(i % 2)] if task=="multilabel" else i % (3 if task=="multi" else 2))} for i in range(12)]
            (work/f"{split}.json").write_text(json.dumps(records))
        output = work / task
        config = dict(model_name_or_path=str(base),train_file=str(work/"train.json"),validation_files=str(work/"valid.json"),
                      text_column_names="sentence",output_dir=str(output),do_train=True,do_eval=True,do_predict=False,
                      max_steps=1,per_device_train_batch_size=4,per_device_eval_batch_size=4,max_seq_length=24,
                      eval_strategy="steps",eval_steps=1,save_strategy="steps",save_steps=1,
                      report_to="none",use_cpu=True,ignore_mismatched_sizes=True)
        if task=="regression":
            config["do_regression"]=True
        run(script,config)
        prediction=dict(model_name_or_path=str(output),test_file=str(work/"valid.json"),text_column_names="sentence",
                        output_dir=str(work/(task+"-predict")),do_predict=True,do_train=False,do_eval=False,
                        max_seq_length=24,per_device_eval_batch_size=4,report_to="none",use_cpu=True)
        run(script,prediction)
        assert (Path(prediction["output_dir"])/"predict_results.csv").exists()
        print(task,"train/save/reload/predict passed",flush=True)
