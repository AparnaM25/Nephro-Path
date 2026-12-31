"""Local research demo: upload a feature bag, not an original biopsy image."""
import argparse
import numpy as np
import torch
from manifest import CLASS_NAMES
from inference import load_models, predict
from mil_dataset_v6 import load_features, normalize_features


def build_demo(model_dir):
    import gradio as gr
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(model_dir, device)

    def predict_class(file):
        try:
            if file is None:
                raise ValueError("Select an NPY feature file.")
            features = normalize_features(load_features(file))
            tensor = torch.tensor(features, dtype=torch.float32, device=device)
            probs, _ = predict(models, tensor)
            return CLASS_NAMES[int(np.argmax(probs))], [[name, f"{p*100:.2f}%"] for name, p in zip(CLASS_NAMES, probs)]
        except (OSError, ValueError) as exc:
            raise gr.Error(f"Invalid feature file: {exc}")

    with gr.Blocks(title="Nephro Path") as demo:
        gr.Markdown("# Nephro Path — Kidney MIL Prediction")
        gr.Markdown("Upload a slide's extracted **N × 2048 .npy** feature bag. Research demonstration only; not a clinical diagnosis. Do not upload confidential patient data.")
        file_input = gr.File(label="Feature file", file_types=[".npy"], type="filepath")
        prediction = gr.Textbox(label="Predicted class")
        table = gr.Dataframe(headers=["Class", "Model probability"], datatype=["str", "str"], interactive=False)
        gr.Button("Predict").click(predict_class, inputs=file_input, outputs=[prediction, table])
    return demo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default="checkpoints")
    a = p.parse_args()
    build_demo(a.model_dir).launch(share=False)


if __name__ == "__main__":
    main()
