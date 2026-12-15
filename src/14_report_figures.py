"""All figures of the findings report, drawn in English and Turkish from saved results.

Nothing is re-estimated here: every number comes from results/*.csv or the saved
out-of-fold predictions. Each figure is written twice:
  report/figures/en/<name>.png
  report/figures/tr/<name>.png
Also writes results/14_descriptives.csv (sample size and gifted rate by group).
"""
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

import config as C
from modeling import TARGET
from report_i18n import LANGS, group, integer, num, pct, pick, STRATEGIES, VARIABLE_GROUPS, variable_label

audit = importlib.import_module("05_fairness_audit")

FIG_DIR = C.ROOT / "report" / "figures"
BLUE, GREEN, ORANGE, GREY = "#dbe8f6", "#e2f0d9", "#fde9d9", "#eeeeee"
EDGE = "#4a4a4a"
PALETTE = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def T(en, tr, lang):
    return en if lang == "en" else tr


def decimal_axes(ax, lang, axis="both", percent=False, digits=None):
    """Turkish axes use a decimal comma (and %x for percentages)."""
    def fmt(v, _):
        if percent:
            return pct(v, lang, 0)
        d = digits if digits is not None else (2 if abs(v) < 1 and v != 0 else 1)
        return num(v, lang, d)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(FuncFormatter(fmt))
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(FuncFormatter(fmt))


def save(fig, name, lang):
    path = FIG_DIR / lang / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, color, size=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                facecolor=color, edgecolor=EDGE, linewidth=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=EDGE, linewidth=1))


# ---------------------------------------------------------------------------
# Diagrams
# ---------------------------------------------------------------------------
def study_design(lang, k):
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12), ax.set_ylim(0, 6.2), ax.axis("off")
    waves = [T("Fall K\n(wave 1)", "Anaokulu güz\n(dalga 1)", lang),
             T("Spring K\n(wave 2)", "Anaokulu bahar\n(dalga 2)", lang),
             T("Spring grade 1\n(wave 4)", "1. sınıf bahar\n(dalga 4)", lang),
             T("Spring grade 2\n(wave 6)", "2. sınıf bahar\n(dalga 6)", lang)]
    for i, w in enumerate(waves):
        box(ax, 1.2 + i * 1.75, 5.5, 1.55, 0.75, w, BLUE)
        if i:
            arrow(ax, (1.98 + (i - 1) * 1.75, 5.5), (0.42 + i * 1.75, 5.5))
    box(ax, 10.3, 5.5, 2.5, 0.75, T("Spring grade 5 (wave 9)\nGifted program participation",
                                    "5. sınıf bahar (dalga 9)\nGifted programa katılım", lang), ORANGE, bold=True)
    arrow(ax, (7.27, 5.5), (9.03, 5.5))
    ax.text(8.15, 5.75, T("predict", "tahmin", lang), ha="center", style="italic")
    ax.text(3.8, 6.05, T("Predictors: 14 time-varying measures + static family and school variables",
                         "Yordayıcılar: zamanla değişen 14 ölçüm + sabit aile ve okul değişkenleri", lang),
            ha="center")
    steps = [
        (T(f"ECLS-K:2011\nK–5 public-use file\n{integer(k['n_all'], lang)} children",
           f"ECLS-K:2011\nAnaokulu–5. sınıf açık veri\n{integer(k['n_all'], lang)} çocuk", lang), GREY),
        (T(f"Analytic sample\nschools with a gifted program\n{integer(k['n'], lang)} children, "
           f"{integer(k['n_gifted'], lang)} gifted\n{integer(k['n_schools'], lang)} schools",
           f"Analiz örneklemi\ngifted programı olan okullar\n{integer(k['n'], lang)} çocuk, "
           f"{integer(k['n_gifted'], lang)} gifted\n{integer(k['n_schools'], lang)} okul", lang), GREY),
        (T("65 features\n4 waves × 14 measures\n+ demographics, SES,\nschool context",
           "65 değişken\n4 dalga × 14 ölçüm\n+ demografi, SES,\nokul bağlamı", lang), GREY),
        (T("Models\nbaseline LR, LR, RF,\ngradient boosting, MLP,\nGRU (sequence DL)",
           "Modeller\ntemel LR, LR, RF,\ngradient boosting, MLP,\nGRU (dizi tabanlı DL)", lang), GREEN),
    ]
    for i, (text, color) in enumerate(steps):
        box(ax, 1.4 + i * 3.0, 3.35, 2.55, 1.45, text, color)
        if i:
            arrow(ax, (2.68 + (i - 1) * 3.0, 3.35), (0.12 + i * 3.0, 3.35))
    ax.text(6.0, 4.4, T("Validation: 5-fold cross-validation grouped by grade-5 school "
                         "(no school in both training and test)",
                         "Doğrulama: 5. sınıf okuluna göre gruplanmış 5 katlı çapraz doğrulama "
                         "(hiçbir okul hem eğitimde hem testte değil)", lang), ha="center", style="italic")
    analyses = [T("Accuracy\nROC-AUC, PR-AUC,\nBrier, top 10%", "Doğruluk\nROC-AUC, PR-AUC,\nBrier, en üst %10", lang),
                T("Fairness audit\nTPR / FPR / selection\nby race, poverty, sex",
                  "Adillik denetimi\nırk, yoksulluk, cinsiyete\ngöre TPR / FPR / seçilme", lang),
                T("Explanation\nSHAP", "Açıklanabilirlik\nSHAP", lang),
                T("Mitigation\ngroup cut-offs,\ncontext norms", "Düzeltme\ngrup eşikleri,\nbağlam normları", lang),
                T("Robustness\nweights, seat share,\nintersections, tuning,\nalternative label",
                  "Sağlamlık\nağırlıklar, kontenjan,\nkesişimler, ayar,\nalternatif etiket", lang)]
    for i, text in enumerate(analyses):
        x = 1.2 + i * 2.4
        box(ax, x, 0.85, 2.15, 1.3, text, ORANGE, 8.2)
        arrow(ax, (10.4, 2.62), (x, 1.52))
    save(fig, "f01_study_design", lang)


def sample_flow(lang, k):
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    ax.set_xlim(0, 8.2), ax.set_ylim(0, 6.6), ax.axis("off")
    main = [
        (6.0, T(f"All children in the K–5 public-use file\nn = {integer(k['n_all'], lang)}",
                f"Anaokulu–5. sınıf açık verideki tüm çocuklar\nn = {integer(k['n_all'], lang)}", lang)),
        (4.5, T(f"Grade-5 gifted participation reported\nn = {integer(k['n_label'], lang)}",
                f"5. sınıf gifted katılımı bildirilmiş\nn = {integer(k['n_label'], lang)}", lang)),
        (2.8, T(f"Analytic sample: school offers a gifted program\nn = {integer(k['n'], lang)} "
                f"({integer(k['n_gifted'], lang)} gifted, {integer(k['n'] - k['n_gifted'], lang)} not)\n"
                f"{integer(k['n_schools'], lang)} grade-5 schools",
                f"Analiz örneklemi: okulda gifted programı var\nn = {integer(k['n'], lang)} "
                f"({integer(k['n_gifted'], lang)} gifted, {integer(k['n'] - k['n_gifted'], lang)} değil)\n"
                f"{integer(k['n_schools'], lang)} okul (5. sınıf)", lang)),
        (1.0, T(f"Survey-weighted subsample (grade-5 weight > 0)\nn = {integer(k['n_weighted'], lang)}",
                f"Anket ağırlıklı alt örneklem (5. sınıf ağırlığı > 0)\nn = {integer(k['n_weighted'], lang)}", lang)),
    ]
    for y, text in main:
        box(ax, 3.0, y, 5.0, 1.0 if y != 2.8 else 1.25, text, BLUE if y != 1.0 else GREY, 9)
    for (y1, _), (y2, _) in zip(main[:-1], main[1:]):
        arrow(ax, (3.0, y1 - 0.55), (3.0, y2 + 0.65))
    box(ax, 6.85, 3.65, 2.5, 1.15,
        T(f"Excluded: school has\nno gifted program\nn = {integer(k['n_noprog'], lang)}\n"
          f"({k['n_noprog_gifted']} reported gifted)",
          f"Çıkarıldı: okulda\ngifted programı yok\nn = {integer(k['n_noprog'], lang)}\n"
          f"({k['n_noprog_gifted']} gifted bildirilmiş)", lang), ORANGE)
    arrow(ax, (3.0, 3.65), (5.6, 3.65))
    save(fig, "f02_sample_flow", lang)


def gru_architecture(lang):
    fig, ax = plt.subplots(figsize=(11.2, 4.2))
    ax.set_xlim(0, 11.2), ax.set_ylim(0, 4.2), ax.axis("off")
    box(ax, 1.4, 3.0, 2.5, 1.3, T("Sequence input\n4 waves × 28\n(14 standardized measures\n+ 14 observed masks)",
                                   "Dizi girdisi\n4 dalga × 28\n(14 standartlaştırılmış ölçüm\n+ 14 gözlem maskesi)",
                                   lang), BLUE)
    box(ax, 4.2, 3.0, 2.0, 1.0, T("GRU\nhidden size 32", "GRU\ngizli boyut 32", lang), GREEN, 9, True)
    box(ax, 1.4, 1.0, 2.5, 1.3, T("Static input\nage, SES, school context,\nexecutive function (K–G1),\n"
                                   "8 categorical (one-hot)",
                                   "Sabit girdi\nyaş, SES, okul bağlamı,\nyürütücü işlev (anaokulu–1),\n"
                                   "8 kategorik (one-hot)", lang), BLUE)
    box(ax, 4.2, 1.0, 2.0, 1.0, T("Dense 32\nReLU + dropout 0.3", "Yoğun katman 32\nReLU + dropout 0,3", lang), GREEN)
    box(ax, 6.7, 2.0, 1.6, 1.0, T("Concatenate\n(64)", "Birleştir\n(64)", lang), GREY, 9)
    box(ax, 8.5, 2.0, 1.6, 1.0, T("Dense 32\nReLU + dropout", "Yoğun katman 32\nReLU + dropout", lang), GREEN)
    box(ax, 10.3, 2.0, 1.4, 1.0, T("Logit →\nsigmoid\nP(gifted, G5)", "Logit →\nsigmoid\nP(gifted, 5. sınıf)", lang),
        ORANGE)
    for s, e in [((2.65, 3.0), (3.2, 3.0)), ((2.65, 1.0), (3.2, 1.0)), ((5.2, 3.0), (5.9, 2.2)),
                 ((5.2, 1.0), (5.9, 1.8)), ((7.5, 2.0), (7.7, 2.0)), ((9.3, 2.0), (9.6, 2.0))]:
        arrow(ax, s, e)
    ax.text(5.5, 0.12, T("Loss: binary cross-entropy · Adam (lr 1e-3, weight decay 1e-4) · batch 256 · "
                         "early stopping on 15% held-out schools · 3 seeds averaged",
                         "Kayıp: ikili çapraz entropi · Adam (öğrenme oranı 1e-3, ağırlık azaltma 1e-4) · "
                         "parti 256 · %15 ayrılmış okulla erken durdurma · 3 tohumun ortalaması", lang),
            ha="center", style="italic")
    ax.text(4.2, 3.7, T("last hidden state", "son gizli durum", lang), ha="center", style="italic", fontsize=8)
    save(fig, "f03_gru_architecture", lang)


# ---------------------------------------------------------------------------
# Result plots
# ---------------------------------------------------------------------------
def roc_pr(lang, y, preds):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, (name, p) in enumerate(preds.items()):
        fpr, tpr, _ = roc_curve(y, p)
        a1.plot(fpr, tpr, color=PALETTE[i], label=f"{name} (AUC {num(roc_auc_score(y, p), lang)})")
        prec, rec, _ = precision_recall_curve(y, p)
        a2.plot(rec, prec, color=PALETTE[i], label=f"{name} (AP {num(average_precision_score(y, p), lang)})")
    a1.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    a2.axhline(y.mean(), color="grey", ls="--", lw=1, label=T("base rate", "taban oran", lang) + f" {num(y.mean(), lang)}")
    a1.set(xlabel=T("False positive rate", "Yanlış pozitif oranı", lang),
           ylabel=T("True positive rate", "Doğru pozitif oranı", lang), title=T("ROC (out-of-fold)", "ROC (kat dışı)", lang))
    a2.set(xlabel=T("Recall", "Duyarlılık (recall)", lang), ylabel=T("Precision", "Kesinlik (precision)", lang),
           title=T("Precision–recall (out-of-fold)", "Kesinlik–duyarlılık (kat dışı)", lang))
    a1.legend(fontsize=7.5, loc="lower right"), a2.legend(fontsize=7.5, loc="upper right")
    decimal_axes(a1, lang, digits=1), decimal_axes(a2, lang, digits=1)
    save(fig, "f04_roc_pr", lang)


def fairness_race(lang, by_group):
    race = by_group[by_group["attribute"] == "race"]
    groups = [g for g in audit.GROUP_ORDER["race"] if g in set(race["group"])]
    models = ["lr_simple", "lr_full", "gru_static", "gru_static_blind"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    width = 0.8 / (len(models) + 1)
    x = np.arange(len(groups))
    obs = race[race["model"] == models[0]].set_index("group").loc[groups, "observed_rate"]
    axes[0].bar(x - 0.4 + width / 2, obs, width, color="grey",
                label=T("observed program rate", "gözlenen program oranı", lang))
    for i, m in enumerate(models, start=1):
        sub = race[race["model"] == m].set_index("group").loc[groups]
        axes[0].bar(x - 0.4 + width * (i + 0.5), sub["selection_rate"], width, color=PALETTE[i - 1], label=m)
        axes[1].bar(x - 0.4 + width * (i + 0.5), sub["tpr"], width, color=PALETTE[i - 1], label=m)
    axes[0].set(title=T("Selection rate by race (top 14.4% flagged)", "Irka göre seçilme oranı (en üst %14,4)", lang),
                ylabel=T("share of group", "grubun payı", lang))
    axes[1].set(title=T("TPR by race (share of gifted children flagged)",
                        "Irka göre TPR (yakalanan gifted çocukların payı)", lang), ylabel="TPR")
    for ax in axes:
        ax.set_xticks(x), ax.set_xticklabels([group(g, lang, True) for g in groups], rotation=20)
        ax.legend(fontsize=7)
    decimal_axes(axes[0], lang, "y", percent=True), decimal_axes(axes[1], lang, "y", digits=1)
    save(fig, "f05_fairness_race", lang)


def shap_bars(lang, shap, dictionary):
    measure = dictionary.set_index("variable")["measure"]
    top = shap.head(20).iloc[::-1]
    labels = [variable_label(v, measure.get(v), lang) for v in top["variable"]]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(labels, top["mean_abs_shap"], color=PALETTE[0])
    ax.set(xlabel=T("mean |SHAP| (log-odds)", "ortalama |SHAP| (log-odds)", lang),
           title=T("Top 20 variables (gradient boosting, out-of-fold SHAP)",
                   "En etkili 20 değişken (gradient boosting, kat dışı SHAP)", lang))
    decimal_axes(ax, lang, "x", digits=2)
    save(fig, "f06_shap_top20", lang)

    groups = shap.groupby("group")["share"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([pick(VARIABLE_GROUPS[g], lang) for g in groups.index], groups.values, color=PALETTE[0])
    for i, v in enumerate(groups.values):
        ax.text(v + 0.005, i, pct(v, lang), va="center", fontsize=8)
    ax.set(xlabel=T("share of total mean |SHAP|", "toplam ortalama |SHAP| içindeki pay", lang),
           title=T("Importance by variable group", "Değişken grubuna göre önem", lang))
    ax.set_xlim(0, groups.max() * 1.2)
    decimal_axes(ax, lang, "x", percent=True)
    save(fig, "f07_shap_groups", lang)


def mitigation(lang, by_group):
    sub = by_group[by_group["model"] == "gru_static"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    strategies = list(STRATEGIES)
    for ax, att in zip(axes, ["poverty", "race"]):
        groups = [g for g in audit.GROUP_ORDER[att] if g in set(sub.loc[sub["attribute"] == att, "group"]) and g != "Missing"]
        x = np.arange(len(groups))
        width = 0.8 / len(strategies)
        for i, s in enumerate(strategies):
            rows = sub[(sub["attribute"] == att) & (sub["strategy"] == s)].set_index("group").loc[groups]
            ax.bar(x - 0.4 + width * (i + 0.5), rows["tpr"], width, color=PALETTE[i], label=pick(STRATEGIES[s], lang))
        ax.set_xticks(x), ax.set_xticklabels([group(g, lang, True) for g in groups], rotation=15)
        ax.set(ylim=(0, 0.85), ylabel="TPR",
               title=T(f"TPR by {'poverty' if att == 'poverty' else 'race'} (gru_static, 14.4% flagged)",
                       f"{'Yoksulluğa' if att == 'poverty' else 'Irka'} göre TPR (gru_static, %14,4 işaretli)", lang))
        ax.legend(fontsize=7)
        decimal_axes(ax, lang, "y", digits=1)
    save(fig, "f08_mitigation_tpr", lang)


def share_sensitivity(lang, table):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    cols = [("gap_below_poverty", T("Below poverty vs. ≥200%", "Yoksulluk altı – ≥%200", lang)),
            ("gap_black", T("Black vs. White", "Siyah – Beyaz", lang)),
            ("gap_hispanic", T("Hispanic vs. White", "Hispanik – Beyaz", lang))]
    for ax, (c, title) in zip(axes, cols):
        for i, rule in enumerate(["single_threshold", "equal_tpr_poverty", "equal_tpr_race"]):
            s = table[(table["model"] == "gru_static") & (table["rule"] == rule)]
            ax.plot(s["share"], s[c], marker="o", color=PALETTE[i], label=pick(STRATEGIES[rule], lang))
        ax.axhline(0, color="grey", lw=1)
        ax.set(title=T("TPR gap: ", "TPR farkı: ", lang) + title,
               xlabel=T("share of children flagged", "işaretlenen çocukların payı", lang))
        decimal_axes(ax, lang, "x", percent=True), decimal_axes(ax, lang, "y", digits=2)
    axes[0].set_ylabel(T("TPR difference (gru_static)", "TPR farkı (gru_static)", lang))
    axes[0].legend(fontsize=8)
    save(fig, "f09_share_sensitivity", lang)


def alternative_label(lang, table):
    sub = table[table["model"] == "lr_full"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    bars = [(T("program rate (observed)", "program oranı (gözlenen)", lang), "participation", "observed_participation"),
            (T("high-achiever rate (observed)", "yüksek başarılı oranı (gözlenen)", lang), "participation", "observed_high_achiever"),
            (T("flagged: participation model", "işaretlenen: katılım modeli", lang), "participation", "selection_rate"),
            (T("flagged: achievement model", "işaretlenen: başarı modeli", lang), "achievement", "selection_rate")]
    for ax, att in zip(axes, ["poverty", "race"]):
        rows = sub[sub["attribute"] == att]
        groups = [g for g in audit.GROUP_ORDER[att] if g in set(rows["group"])]
        x = np.arange(len(groups))
        width = 0.8 / len(bars)
        for i, (label, trained, col) in enumerate(bars):
            v = rows[rows["trained_on"] == trained].set_index("group").loc[groups, col]
            ax.bar(x - 0.4 + width * (i + 0.5), v, width, color=PALETTE[i], label=label)
        ax.set_xticks(x), ax.set_xticklabels([group(g, lang, True) for g in groups], rotation=15)
        ax.set(ylabel=T("share of group", "grubun payı", lang),
               title=T(f"By {'poverty' if att == 'poverty' else 'race'} (lr_full, 14.4% flagged)",
                       f"{'Yoksulluğa' if att == 'poverty' else 'Irka'} göre (lr_full, %14,4 işaretli)", lang))
        ax.legend(fontsize=7)
        decimal_axes(ax, lang, "y", percent=True)
    save(fig, "f10_alternative_label", lang)


def odds_forest(lang, ors):
    terms = ["Black (vs. White)", "Hispanic (vs. White)", "Asian (vs. White)",
             "Below poverty (vs. >=200%)", "100-199% poverty (vs. >=200%)"]
    names = {"Black (vs. White)": T("Black (vs. White)", "Siyah (Beyaza göre)", lang),
             "Hispanic (vs. White)": T("Hispanic (vs. White)", "Hispanik (Beyaza göre)", lang),
             "Asian (vs. White)": T("Asian (vs. White)", "Asyalı (Beyaza göre)", lang),
             "Below poverty (vs. >=200%)": T("Below poverty (vs. ≥200%)", "Yoksulluk altı (≥%200'e göre)", lang),
             "100-199% poverty (vs. >=200%)": T("100–199% (vs. ≥200%)", "%100–199 (≥%200'e göre)", lang)}
    models = [("M1_demographics", T("M1: demographics", "M1: demografi", lang)),
              ("M2_plus_achievement", T("M2: + grade-2 achievement", "M2: + 2. sınıf başarısı", lang)),
              ("M3_plus_ses_school", T("M3: + SES and school", "M3: + SES ve okul", lang))]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for j, (m, label) in enumerate(models):
        sub = ors[ors["model"] == m].set_index("term").loc[terms]
        ypos = np.arange(len(terms))[::-1] + (1 - j) * 0.22
        ax.errorbar(sub["odds_ratio"], ypos, xerr=[sub["odds_ratio"] - sub["ci_low"], sub["ci_high"] - sub["odds_ratio"]],
                    fmt="o", color=PALETTE[j], capsize=3, label=label)
    ax.axvline(1, color="grey", lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: num(v, lang, 2).rstrip("0").rstrip(",.")))
    ax.set_yticks(np.arange(len(terms))[::-1]), ax.set_yticklabels([names[t] for t in terms])
    ax.set(xlabel=T("odds ratio (log scale), 95% CI", "odds oranı (log ölçek), %95 GA", lang),
           title=T("Classical replication: survey-weighted logistic regression",
                   "Klasik yöntemin tekrarı: anket ağırlıklı lojistik regresyon", lang))
    ax.legend(fontsize=7.5, loc="lower right")
    save(fig, "f11_classical_odds_ratios", lang)


# Label offsets (points) so that nearby approaches do not overlap.
OFFSETS = {"classical M2 (+ achievement)": (-8, -3), "classical M3 (+ SES, school)": (-6, 6),
           "lr_full (65 features)": (6, -10), "hgb tuned": (6, 4), "gru_static": (6, -4),
           "gru_static + equal-TPR-by-poverty rule": (-10, -14)}


def accuracy_vs_gap(lang, comp):
    labels = {"classical M1 (demographics)": T("Classical M1", "Klasik M1", lang),
              "classical M2 (+ achievement)": T("Classical M2", "Klasik M2", lang),
              "classical M3 (+ SES, school)": T("Classical M3", "Klasik M3", lang),
              "lr_full (65 features)": "lr_full", "hgb tuned": T("hgb (tuned)", "hgb (ayarlı)", lang),
              "gru_static": "gru_static",
              "gru_static + equal-TPR-by-poverty rule": T("gru_static + poverty rule", "gru_static + yoksulluk kuralı", lang)}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for _, r in comp.iterrows():
        color = PALETTE[1] if r["family"] == "classical" else PALETTE[0]
        marker = "*" if "rule" in r["approach"] else "o"
        ax.scatter(r["roc_auc"], r["tpr_gap_below_poverty"], color=color, marker=marker, s=140 if marker == "*" else 50)
        ax.annotate(labels[r["approach"]], (r["roc_auc"], r["tpr_gap_below_poverty"]), fontsize=7.5,
                    xytext=OFFSETS.get(r["approach"], (5, 4)), textcoords="offset points",
                    ha="right" if OFFSETS.get(r["approach"], (5, 4))[0] < 0 else "left")
    ax.axhline(0, color="grey", lw=1)
    ax.set(xlabel=T("ROC-AUC (out-of-fold)", "ROC-AUC (kat dışı)", lang),
           ylabel=T("TPR gap: below poverty − ≥200%", "TPR farkı: yoksulluk altı − ≥%200", lang),
           xlim=(0.59, 0.90),
           title=T("Accuracy and fairness: classical vs. our approach",
                   "Doğruluk ve adillik: klasik yaklaşım ve bizim yaklaşımımız", lang))
    ax.scatter([], [], color=PALETTE[1], label=T("classical specification", "klasik model", lang))
    ax.scatter([], [], color=PALETTE[0], label=T("our models", "bizim modellerimiz", lang))
    ax.legend(fontsize=8, loc="center left")
    decimal_axes(ax, lang, digits=2)
    save(fig, "f12_accuracy_vs_fairness", lang)


def mechanism(lang, df):
    labels = audit.group_labels(df)
    z = lambda v: (df[v] - df[v].mean()) / df[v].std()
    ach = ((z("X6RTHETK5") + z("X6MTHETK5")) / 2).to_numpy()
    y = df[TARGET].to_numpy()
    groups = [("race", g) for g in ["White", "Black", "Hispanic", "Asian"]] + \
             [("poverty", g) for g in [">=200% poverty", "100-199% poverty", "Below poverty"]]
    gifted = [np.nanmean(ach[(labels[a] == g) & (y == 1)]) for a, g in groups]
    other = [np.nanmean(ach[(labels[a] == g) & (y == 0)]) for a, g in groups]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x - 0.2, gifted, 0.4, color=PALETTE[0], label=T("in a gifted program (grade 5)", "gifted programda (5. sınıf)", lang))
    ax.bar(x + 0.2, other, 0.4, color=PALETTE[1], label=T("not in a program", "programda değil", lang))
    ax.axhline(0, color="grey", lw=1)
    ax.set_xticks(x), ax.set_xticklabels([group(g, lang, True) for _, g in groups], rotation=15)
    ax.set(ylabel=T("mean grade-2 achievement (z)", "ortalama 2. sınıf başarısı (z)", lang),
           title=T("Grade-2 achievement of program participants differs by group",
                   "Program katılımcılarının 2. sınıf başarısı gruba göre farklı", lang))
    ax.legend(fontsize=8)
    decimal_axes(ax, lang, "y", digits=1)
    save(fig, "f13_participant_achievement", lang)
    return pd.DataFrame({"attribute": [a for a, _ in groups], "group": [g for _, g in groups],
                         "achievement_gifted": gifted, "achievement_not_gifted": other})


# ---------------------------------------------------------------------------
# Descriptives and key numbers
# ---------------------------------------------------------------------------
def descriptives(df):
    y = df[TARGET].to_numpy()
    w = df["W9C19P_9T90"].to_numpy()
    pos = w > 0
    labels = audit.group_labels(df)
    rows = [{"attribute": "all", "group": "All", "n": len(df), "share": 1.0, "gifted_rate": y.mean(),
             "gifted_rate_weighted": np.average(y[pos], weights=w[pos]), "n_weighted": int(pos.sum())}]
    for att in ["race", "poverty", "sex"]:
        for g in audit.GROUP_ORDER[att]:
            m = labels[att] == g
            if m.any():
                mw = m & pos
                rows.append({"attribute": att, "group": g, "n": int(m.sum()), "share": m.mean(),
                             "gifted_rate": y[m].mean(), "n_weighted": int(mw.sum()),
                             "gifted_rate_weighted": np.average(y[mw], weights=w[mw]) if mw.any() else np.nan})
    return pd.DataFrame(rows)


def key_counts(df):
    flow = pd.read_csv(C.RESULTS / "01_sample_flow.csv")
    get = lambda prefix: int(flow.loc[flow["step"].str.strip().str.startswith(prefix), "n"].iloc[0])
    return {"n_all": get("All children"), "n_label": get("Grade-5 gifted"), "n_noprog": get("- school has no program"),
            "n_noprog_gifted": get("of which flagged gifted"), "n": get("School offers"), "n_gifted": get("- gifted"),
            "n_schools": get("Number of schools"), "n_weighted": int((df["W9C19P_9T90"] > 0).sum())}


def main():
    df = pd.read_csv(C.MODEL_DATA)
    y = df[TARGET].to_numpy()
    k = key_counts(df)
    step3 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions.csv")
    step4 = pd.read_csv(C.DATA_PROCESSED / "oof_predictions_dl.csv")
    preds = {"lr_simple": step3["p_lr_simple"].to_numpy(), "lr_full": step3["p_lr_full"].to_numpy(),
             "rf": step3["p_rf"].to_numpy(), "gru_static": step4["p_gru_static"].to_numpy(),
             "gru_seq": step4["p_gru_seq"].to_numpy()}
    fairness = pd.read_csv(C.RESULTS / "05_fairness_by_group.csv")
    shap = pd.read_csv(C.RESULTS / "06_shap_importance.csv")
    dictionary = pd.read_csv(C.DOCS / "feature_dictionary.csv")
    mitig = pd.read_csv(C.RESULTS / "07_mitigation_by_group.csv")
    shares = pd.read_csv(C.RESULTS / "09_share_sensitivity.csv")
    alt = pd.read_csv(C.RESULTS / "11_label_comparison.csv")
    ors = pd.read_csv(C.RESULTS / "13_classical_odds_ratios.csv")
    comp = pd.read_csv(C.RESULTS / "13_classical_vs_ours.csv")

    for lang in LANGS:
        study_design(lang, k)
        sample_flow(lang, k)
        gru_architecture(lang)
        roc_pr(lang, y, preds)
        fairness_race(lang, fairness)
        shap_bars(lang, shap, dictionary)
        mitigation(lang, mitig)
        share_sensitivity(lang, shares)
        alternative_label(lang, alt)
        odds_forest(lang, ors)
        accuracy_vs_gap(lang, comp)
        mech = mechanism(lang, df)
        print(f"{lang}: {len(list((FIG_DIR / lang).glob('*.png')))} figures")
    descriptives(df).round(4).to_csv(C.RESULTS / "14_descriptives.csv", index=False)
    mech.round(4).to_csv(C.RESULTS / "14_participant_achievement.csv", index=False)


if __name__ == "__main__":
    main()
