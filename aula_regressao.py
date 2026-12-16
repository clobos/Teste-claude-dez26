"""
Aula: regressão linear simples com statsmodels.

Modelo: comprimento da pétala (cm) = b0 + b1 * largura da pétala (cm) + erro,
ajustado por mínimos quadrados ordinários (MQO) aos dados iris (Fisher, 1936),
carregados via seaborn.

Referências:
- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems.
  Annals of Eugenics, 7(2), 179-188.
- Montgomery, D. C., Peck, E. A., & Vining, G. G. (2012). Introduction to Linear
  Regression Analysis (5th ed.). Wiley.
- Seabold, S., & Perktold, J. (2010). statsmodels: Econometric and statistical
  modeling with Python. Proceedings of the 9th Python in Science Conference.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # salva o gráfico sem precisar de tela
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import statsmodels.formula.api as smf

# 1. Dados -------------------------------------------------------------------
iris = sns.load_dataset("iris")
print(f"Observações: {len(iris)}\n")

# 2. Ajuste do modelo --------------------------------------------------------
modelo = smf.ols("petal_length ~ petal_width", data=iris).fit()
print(modelo.summary())

b0, b1 = modelo.params
print(f"\nReta ajustada: comprimento = {b0:.3f} + {b1:.3f} * largura")

# 3. Gráfico: pontos, reta ajustada e IC de 95% para a média ------------------
grade = np.linspace(iris["petal_width"].min(), iris["petal_width"].max(), 100)
pred = modelo.get_prediction({"petal_width": grade}).summary_frame(alpha=0.05)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(iris["petal_width"], iris["petal_length"], s=28, color="#257de0",
           alpha=0.7, edgecolor="white", linewidth=0.6, label="Observações")
ax.fill_between(grade, pred["mean_ci_lower"], pred["mean_ci_upper"],
                color="#f47230", alpha=0.2, linewidth=0, label="IC 95% da média")
ax.plot(grade, pred["mean"], color="#f47230", linewidth=2, label="Reta ajustada")

ax.text(0.03, 0.97,
        f"$\\hat{{y}} = {b0:.2f} + {b1:.2f}\\,x$\n$R^2 = {modelo.rsquared:.3f}$",
        transform=ax.transAxes, va="top", color="#191919", fontsize=11)
ax.set_xlabel("Largura da pétala (cm)", color="#191919")
ax.set_ylabel("Comprimento da pétala (cm)", color="#191919")
ax.set_title("Regressão linear: comprimento × largura da pétala (iris)",
             color="#191919")
ax.grid(color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for lado in ("top", "right"):
    ax.spines[lado].set_visible(False)
ax.tick_params(colors="#666666")
ax.legend(frameon=False, loc="lower right")

saida = Path("figuras") / "regressao.png"
saida.parent.mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig(saida, dpi=150)
print(f"\nGráfico salvo em {saida}")
