# Measuring code, version 1.0
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


class MetricCalculator:
    def __init__(self, y_true, y_pred, class_names):
        self.y_true = y_true
        self.y_pred = y_pred
        self.class_names = class_names

    def accuracy(self):
        return accuracy_score(self.y_true, self.y_pred)

    def macro_f1(self):
        return f1_score(self.y_true, self.y_pred, average="macro", labels=[0, 1, 2])

    def per_class_f1(self):
        scores = f1_score(self.y_true, self.y_pred, average=None, labels=[0, 1, 2])
        return dict(zip(self.class_names, scores))

    def confusion_matrix(self):
        return confusion_matrix(self.y_true, self.y_pred, labels=[0, 1, 2])


class ModelWrapper:
    def __init__(self, model, tokenizer, name):
        self.model = model.to("cuda")
        self.model.eval()
        self.tokenizer = tokenizer
        self.name = name

    def predict(self, texts):
        inputs = self.tokenizer(texts, truncation=True, padding="max_length",
                                max_length=128, return_tensors="pt").to("cuda")
        with torch.no_grad():
            output = self.model(**inputs)
        return output.logits.cpu()

    def predict_labels(self, texts, batch_size=64):
        preds = []
        for start in range(0, len(texts), batch_size):
            logits = self.predict(texts[start:start + batch_size])
            preds += logits.argmax(dim=1).tolist()
        return preds

    def get_size_mb(self):
        return sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1e6


def measure_latency(wrapper, texts, device="cuda", batch_size=32,
                    n_warmup=10, n_repeats=100):
    model = wrapper.model.to(device).eval()
    batch = wrapper.tokenizer(texts[:batch_size], truncation=True, padding="max_length",
                              max_length=128, return_tensors="pt").to(device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_warmup):
            model(**batch)
        for _ in range(n_repeats):
            sync()
            start = time.perf_counter()
            model(**batch)
            sync()
            times.append((time.perf_counter() - start) * 1000)
    wrapper.model.to("cuda")
    return np.median(times), np.std(times)


def run_harness(wrapper, dataset, label_names):
    preds = wrapper.predict_labels(dataset["test"]["string"])
    calc = MetricCalculator(dataset["test"]["label"], preds, label_names)
    f1 = calc.per_class_f1()
    texts = dataset["validation"]["string"]
    gpu_ms, gpu_std = measure_latency(wrapper, texts)
    cpu_ms, cpu_std = measure_latency(wrapper, texts, device="cpu", batch_size=1)
    return {
        "model": wrapper.name,
        "accuracy": float(calc.accuracy()),
        "macro_f1": float(calc.macro_f1()),
        "f1_method": float(f1["method"]),
        "f1_background": float(f1["background"]),
        "f1_result": float(f1["result"]),
        "size_mb": wrapper.get_size_mb(),
        "params": sum(p.numel() for p in wrapper.model.parameters()),
        "latency_ms": float(gpu_ms),          # per batch of 32
        "latency_std": float(gpu_std),
        "latency_cpu_ms": float(cpu_ms),      # per single sentence
        "latency_cpu_std": float(cpu_std),
        "throughput_gpu": float(32 * 1000 / gpu_ms),
        "throughput_cpu": float(1000 / cpu_ms),
    }


def save_row(wrapper, dataset, label_names, path):
    row = run_harness(wrapper, dataset, label_names)
    new = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old[old["model"] != row["model"]], new])
    new.to_csv(path, index=False)
