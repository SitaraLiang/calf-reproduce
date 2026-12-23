from pathlib import Path

import torch
from sklearn.decomposition import PCA
from transformers.models.gpt2.modeling_gpt2 import GPT2Model

assets = Path(__file__).parent / "CALF" / "assets"
assets.mkdir(exist_ok=True)

model = GPT2Model.from_pretrained("gpt2")
wte = model.wte.weight.detach().numpy()

pca = PCA(n_components=500, random_state=0)
torch.save(pca.fit_transform(wte.T), assets / "wte_pca_500.pt")
print("explained variance", pca.explained_variance_ratio_.sum())

model.h = model.h[:6]
model.config.n_layer = 6
model.save_pretrained(assets / "gpt2_6l")
