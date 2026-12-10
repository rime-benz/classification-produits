"""Figures des rapports (valeurs relevées dans outputs/*/test_classification_report.txt et les logs)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

out = Path("reports/figures"); out.mkdir(parents=True, exist_ok=True)
CODES = [10,40,50,60,1140,1160,1180,1280,1281,1300,1301,1302,1320,1560,1920,1940,2060,2220,2280,2403,2462,2522,2582,2583,2585,2705,2905]

f1_cam = [.56,.67,.82,.88,.70,.91,.00,.72,.51,.94,.86,.75,.81,.80,.90,.93,.76,.95,.88,.80,.72,.91,.72,.97,.87,.71,.95]
f1_vit = [.51,.56,.40,.71,.67,.92,.30,.47,.32,.68,.52,.52,.53,.56,.80,.74,.56,.48,.78,.66,.51,.74,.42,.84,.47,.78,.60]
f1_cnn = [.52,.52,.38,.76,.61,.91,.31,.42,.34,.62,.51,.50,.57,.55,.78,.62,.54,.34,.74,.67,.50,.67,.40,.84,.44,.75,.70]
support = [110,89,59,29,94,140,27,172,73,178,29,88,115,179,152,28,176,29,168,169,50,176,92,361,88,98,31]

# 1. comparaison des modèles
names = ["TF-IDF\n+ LogReg", "CamemBERT", "ResNet-50", "ViT-B/16"]
wf1 = [.774, .814, .622, .643]; mf1 = [.761, .779, .574, .594]; acc = [.775, .819, .626, .647]
x = np.arange(4); w = .26
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, (v, l, c) in enumerate([(wf1, "F1 pondéré", "#2b6cb0"), (mf1, "F1 macro", "#dd6b20"), (acc, "Accuracy", "#718096")]):
    b = ax.bar(x + (i - 1) * w, v, w, label=l, color=c)
    for r in b: ax.text(r.get_x() + r.get_width() / 2, r.get_height() + .01, f"{r.get_height():.2f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(0, 1); ax.legend(fontsize=7, ncol=3, loc="upper center")
ax.set_title("Résultats sur le jeu de test (3 000 produits)", fontsize=9)
fig.tight_layout(); fig.savefig(out / "comparaison_modeles.png", dpi=170); plt.close(fig)

# 2. F1 par classe texte vs image
order = np.argsort(f1_cam)
fig, ax = plt.subplots(figsize=(6.4, 5.4)); y = np.arange(27)
ax.barh(y + .2, np.array(f1_cam)[order], .4, label="CamemBERT", color="#2b6cb0")
ax.barh(y - .2, np.array(f1_vit)[order], .4, label="ViT", color="#dd6b20")
ax.set_yticks(y); ax.set_yticklabels([f"{CODES[i]} (n={support[i]})" for i in order], fontsize=6)
ax.set_xlabel("F1 de la classe (test)", fontsize=8); ax.legend(fontsize=7); ax.set_title("F1 par classe : texte vs image", fontsize=9)
fig.tight_layout(); fig.savefig(out / "f1_par_classe.png", dpi=170); plt.close(fig)

# 3. courbes d'entraînement
res_f1 = [.5532,.5960,.6085,.6108,.6099,.6122,.6096,.6084]
res_loss = [2.493,1.827,1.528,1.296,1.143,1.041,.992,.971]
cam_ep = [1,2,3,4]; cam_f1 = [.6565,.7744,.8029,.8071]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
axs[0].plot(range(1, 9), res_loss, "o-", label="perte train", color="#718096"); ax2 = axs[0].twinx()
ax2.plot(range(1, 9), res_f1, "s-", color="#2b6cb0", label="F1 val"); axs[0].set_title("ResNet-50", fontsize=9)
axs[0].set_xlabel("époque", fontsize=8); axs[0].set_ylabel("perte", fontsize=8); ax2.set_ylabel("F1 pondéré (val)", fontsize=8)
axs[1].plot(cam_ep, cam_f1, "s-", color="#2b6cb0"); axs[1].set_title("CamemBERT : F1 val", fontsize=9); axs[1].set_xlabel("époque", fontsize=8); axs[1].set_xticks(cam_ep)
fig.tight_layout(); fig.savefig(out / "courbes.png", dpi=170); plt.close(fig)
print("ok")
