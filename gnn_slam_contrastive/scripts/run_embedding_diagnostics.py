import argparse, json, yaml, torch
from pathlib import Path
from torch.utils.data import DataLoader
from src.models.contrastive_gnn import GraphContrastiveModel
from src.data.hypothesis_dataset import discover_scenes, SceneDataset, ContrastiveHypothesisDataset
from src.evaluation.diagnostics import (collect_scene_embeddings, representation_report,
                                        within_between_report, noise_floor_report)
from src.data.augmentations import AugmentationConfig, GraphAugmenter
from src.data.contrastive_collate import collate_contrastive

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint"); ap.add_argument("--config")
ap.add_argument("--split", default="val", choices=["val", "test"]); ap.add_argument("--out")
a = ap.parse_args()

cfg = yaml.safe_load(open(a.config))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GraphContrastiveModel(cfg).to(dev)
checkpoint = torch.load(
    a.checkpoint,
    map_location=dev,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state"])

records = discover_scenes(Path(cfg["data"][f"{a.split}_dir"]))
z, p = collect_scene_embeddings(model, SceneDataset(records), dev)

report = {"n_scenes": z.size(0), **representation_report(z, p)}
report.update(within_between_report(z, metric=cfg["consensus"]["metric"]))
augmenter = GraphAugmenter(AugmentationConfig(**cfg["augmentation"]))
noise_ds = ContrastiveHypothesisDataset(records, augmenter, val_seed=cfg["experiment"]["seed"])
noise_loader = DataLoader(noise_ds, batch_size=64, shuffle=False,
                          collate_fn=collate_contrastive)

report.update(noise_floor_report(
    model, noise_loader, dev,
    metric=cfg["consensus"]["metric"],
    within_scene_dist=report["within_scene_dist"],
))

Path(a.out).mkdir(parents=True, exist_ok=True)
json.dump(report, open(f"{a.out}/embedding_report_{a.split}.json", "w"), indent=2)
print(json.dumps(report, indent=2))