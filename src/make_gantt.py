"""Project schedule (Gantt chart) following the 16-week course plan."""
import matplotlib.pyplot as plt
from common import *

setup()
tasks = [("Brainstorm, search public datasets", 1, 1, "Understanding"),
         ("Data exploration, metadata", 2, 2, "Understanding"),
         ("Hypotheses, analysis plan, risks", 3, 3, "Planning"),
         ("Data processing, feature extraction", 4, 6, "Preparation"),
         ("Modelling and evaluation", 6, 9, "Modelling"),
         ("Visualisation, presentation material", 9, 11, "Evaluation"),
         ("Documentation, GitHub repository", 10, 12, "Deployment"),
         ("Final report (template)", 12, 14, "Deployment"),
         ("Presentation (7-10 min)", 14, 16, "Deployment")]
colors = {"Understanding": "#4f81bd", "Planning": "#9bbb59", "Preparation": "#f79646", "Modelling": "#c0504d",
          "Evaluation": "#8064a2", "Deployment": "#4bacc6"}
fig, ax = plt.subplots(figsize=(8.5, 3.6))
for i, (name, a, b, ph) in enumerate(tasks):
    ax.barh(i, b - a + 1, left=a - 0.5, color=colors[ph], edgecolor="white")
ax.set_yticks(range(len(tasks))); ax.set_yticklabels([t[0] for t in tasks]); ax.invert_yaxis()
ax.set_xticks(range(1, 17)); ax.set_xlim(0.5, 16.5); ax.set_xlabel("Week of semester")
ax.set_title("Project schedule (CRISP-DM phase by colour)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], labels=colors.keys(), fontsize=7,
          ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.45))
fig.savefig(FIG_DIR / "fig_gantt.png"); plt.close(fig)
