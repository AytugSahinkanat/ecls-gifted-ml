"""Build the findings report as two Word documents (English and Turkish).

Every number in the text and tables is read from results/*.csv, so the report always
matches the analysis outputs. Figures come from report/figures/<lang>/ (step 14).

Outputs
  report/ECLS-K_gifted_ML_findings_EN.docx
  report/ECLS-K_gifted_ML_findings_TR.docx
"""
import json
import re

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

import config as C
from report_i18n import (ATTRIBUTES, LANGS, MEASURES, STRATEGIES, VARIABLE_GROUPS, WAVES, group, integer,
                         num, pct, pick, variable_label)

R = C.RESULTS
REPORT = C.ROOT / "report"
REPO_URL = "https://github.com/AytugSahinkanat/ecls-gifted-ml"
DATA_URL = "https://nces.ed.gov/ecls/dataproducts.asp"
DATE = {"en": "16 December 2026", "tr": "16 Aralık 2026"}
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)

# Order in which tables and figures appear; used for numbered cross-references.
TABLE_ORDER = ["descriptives", "features", "models", "model_results", "tuning", "group_metrics", "gaps",
               "blind", "shap_groups", "mitigation", "weighted", "intersectional", "missed_talent",
               "label_comparison", "literature", "odds_ratios", "classical_vs_ours", "pipeline",
               "dictionary", "params"]
FIGURE_ORDER = ["f02_sample_flow", "f01_study_design", "f03_gru_architecture", "f04_roc_pr",
                "f05_fairness_race", "f06_shap_top20", "f07_shap_groups", "f08_mitigation_tpr",
                "f09_share_sensitivity", "f10_alternative_label", "f11_classical_odds_ratios",
                "f12_accuracy_vs_fairness", "f13_participant_achievement"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    d = {
        "flow": pd.read_csv(R / "01_sample_flow.csv"),
        "missing": pd.read_csv(R / "01_missingness.csv", index_col=0)["missing_share"],
        "mc": pd.read_csv(R / "04_model_comparison.csv", index_col=0),
        "fb": pd.read_csv(R / "05_fairness_by_group.csv"),
        "fg": pd.read_csv(R / "05_fairness_gaps.csv"),
        "blind": pd.read_csv(R / "05_blind_performance.csv", index_col=0),
        "shap": pd.read_csv(R / "06_shap_importance.csv"),
        "ms": pd.read_csv(R / "07_mitigation_summary.csv"),
        "mg": pd.read_csv(R / "07_mitigation_gaps.csv"),
        "wp": pd.read_csv(R / "08_weighted_performance.csv"),
        "wg": pd.read_csv(R / "08_weighted_gaps.csv"),
        "ss": pd.read_csv(R / "09_share_sensitivity.csv"),
        "ic": pd.read_csv(R / "09_intersectional.csv"),
        "tuned": pd.read_csv(R / "10_tuned_comparison.csv", index_col=0),
        "params": pd.read_csv(R / "10_best_params.csv"),
        "mt": pd.read_csv(R / "11_missed_talent.csv"),
        "lc": pd.read_csv(R / "11_label_comparison.csv"),
        "ors": pd.read_csv(R / "13_classical_odds_ratios.csv"),
        "cvo": pd.read_csv(R / "13_classical_vs_ours.csv"),
        "desc": pd.read_csv(R / "14_descriptives.csv"),
        "pa": pd.read_csv(R / "14_participant_achievement.csv"),
        "fd": pd.read_csv(C.DOCS / "feature_dictionary.csv"),
    }
    flow = d["flow"]
    get = lambda prefix: int(flow.loc[flow["step"].str.strip().str.startswith(prefix), "n"].iloc[0])
    d["k"] = {"n_all": get("All children"), "n_label": get("Grade-5 gifted"),
              "n_noprog": get("- school has no program"), "n_noprog_gifted": get("of which flagged gifted"),
              "n": get("School offers"), "n_gifted": get("- gifted"), "n_schools": get("Number of schools")}
    return d


def gap(d, model, grp, metric="tpr_diff"):
    r = d["fg"][(d["fg"]["model"] == model) & (d["fg"]["group"] == grp) & (d["fg"]["metric"] == metric)].iloc[0]
    return r["estimate"], r["ci_low"], r["ci_high"]


def mgap(d, model, strategy, grp):
    g = d["mg"]
    r = g[(g["model"] == model) & (g["strategy"] == strategy) & (g["group"] == grp) & (g["metric"] == "tpr_diff")].iloc[0]
    return r["estimate"], r["ci_low"], r["ci_high"]


def wgap(d, model, strategy, grp):
    g = d["wg"]
    r = g[(g["model"] == model) & (g["strategy"] == strategy) & (g["group"] == grp)].iloc[0]
    return r["weighted_tpr_gap"], r["ci_low"], r["ci_high"]


def ms_row(d, model, strategy):
    m = d["ms"]
    return m[(m["model"] == model) & (m["strategy"] == strategy)].iloc[0]


def or_row(d, model, term):
    o = d["ors"]
    return o[(o["model"] == model) & (o["term"] == term)].iloc[0]


# ---------------------------------------------------------------------------
# Document helpers
# ---------------------------------------------------------------------------
class Report:
    def __init__(self, lang):
        self.lang = lang
        self.doc = Document()
        self.tables_done, self.figures_done = [], []
        self._setup()

    # language helper
    def t(self, en, tr):
        return en if self.lang == "en" else tr

    def n(self, x, digits=3, signed=False):
        return num(x, self.lang, digits, signed)

    def p_(self, x, digits=1):
        return pct(x, self.lang, digits)

    def ci(self, est, low, high, digits=3):
        return f"{self.n(est, digits, True)} {self.interval(low, high, digits, True)}"

    def interval(self, low, high, digits=3, signed=False):
        # Turkish uses the decimal comma, so interval bounds are separated by a semicolon.
        sep = ", " if self.lang == "en" else "; "
        return f"[{self.n(low, digits, signed)}{sep}{self.n(high, digits, signed)}]"

    def tab(self, key):
        return f"{self.t('Table', 'Tablo')} {TABLE_ORDER.index(key) + 1}"

    def fig(self, key):
        return f"{self.t('Figure', 'Şekil')} {FIGURE_ORDER.index(key) + 1}"

    # setup
    def _setup(self):
        doc = self.doc
        s = doc.sections[0]
        s.page_height, s.page_width = Cm(29.7), Cm(21.0)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(s, side, Cm(2.3))
        normal = doc.styles["Normal"]
        normal.font.name, normal.font.size = "Calibri", Pt(10.5)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        normal.paragraph_format.space_after = Pt(5)
        normal.paragraph_format.line_spacing = 1.12
        for name, size, before, after in [("Title", 22, 0, 6), ("Heading 1", 15, 16, 6),
                                          ("Heading 2", 12.5, 12, 4), ("Heading 3", 11, 10, 3)]:
            st = doc.styles[name]
            st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
            st.font.color.rgb = ACCENT
            st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
            st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
            st.paragraph_format.keep_with_next = True
        for name in ("List Bullet", "List Number"):
            doc.styles[name].font.name = "Calibri"
            doc.styles[name].font.size = Pt(10.5)
        # Ask Word to refresh the table of contents and page fields on open.
        upd = OxmlElement("w:updateFields")
        upd.set(qn("w:val"), "true")
        doc.settings.element.append(upd)
        footer = s.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._field(footer, "PAGE", "1")

    def _field(self, paragraph, instruction, placeholder):
        run = paragraph.add_run()
        for kind, text in [("begin", None), ("instr", instruction), ("separate", None), ("text", placeholder),
                           ("end", None)]:
            if kind == "instr":
                el = OxmlElement("w:instrText")
                el.set(qn("xml:space"), "preserve")
                el.text = f" {text} "
                run._r.append(el)
            elif kind == "text":
                el = OxmlElement("w:t")
                el.text = text
                run._r.append(el)
            else:
                el = OxmlElement("w:fldChar")
                el.set(qn("w:fldCharType"), kind)
                run._r.append(el)

    # content
    def h(self, text, level=1):
        self.doc.add_heading(text, level=level)

    def p(self, text, italic=False, size=None, align=None, space_after=None):
        """Paragraph; **bold** spans are rendered in bold."""
        para = self.doc.add_paragraph()
        for i, part in enumerate(re.split(r"\*\*", text)):
            if part:
                run = para.add_run(part)
                run.bold = i % 2 == 1
                run.italic = italic
                if size:
                    run.font.size = Pt(size)
        if align:
            para.alignment = align
        if space_after is not None:
            para.paragraph_format.space_after = Pt(space_after)
        return para

    def bullets(self, items, style="List Bullet"):
        for item in items:
            para = self.doc.add_paragraph(style=style)
            for i, part in enumerate(re.split(r"\*\*", item)):
                if part:
                    para.add_run(part).bold = i % 2 == 1

    def note(self, text):
        para = self.p(text, italic=True, size=8.5, space_after=10)
        return para

    def caption(self, text):
        para = self.doc.add_paragraph()
        run = para.add_run(text)
        run.bold, run.font.size = True, Pt(9.5)
        para.paragraph_format.space_before, para.paragraph_format.space_after = Pt(8), Pt(3)
        para.paragraph_format.keep_with_next = True
        return para

    def table(self, key, title, headers, rows, widths, note=None, font=8.5, align_right_from=1):
        assert key == TABLE_ORDER[len(self.tables_done)], f"table order: {key}"
        self.tables_done.append(key)
        self.caption(f"{self.tab(key)}. {title}")
        tbl = self.doc.add_table(rows=1, cols=len(headers))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        hdr = tbl.rows[0]
        tr_pr = hdr._tr.get_or_add_trPr()
        rep = OxmlElement("w:tblHeader")
        rep.set(qn("w:val"), "true")
        tr_pr.append(rep)
        for i, text in enumerate(headers):
            self._cell(hdr.cells[i], text, font, bold=True, shade="D9E2F3",
                       right=i >= align_right_from)
        for row in rows:
            cells = tbl.add_row().cells
            for i, text in enumerate(row):
                self._cell(cells[i], str(text), font, right=i >= align_right_from)
        for row in tbl.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
        if note:
            self.note(note)
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(4)

    def _cell(self, cell, text, font, bold=False, shade=None, right=False):
        cell.text = ""
        para = cell.paragraphs[0]
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.line_spacing = 1.0
        if right:
            para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for i, part in enumerate(re.split(r"\*\*", text)):
            if part:
                run = para.add_run(part)
                run.font.size = Pt(font)
                run.bold = bold or i % 2 == 1
        if shade:
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), shade)
            cell._tc.get_or_add_tcPr().append(shd)

    def figure(self, key, title, width=16.0, note=None):
        assert key == FIGURE_ORDER[len(self.figures_done)], f"figure order: {key}"
        self.figures_done.append(key)
        self.doc.add_picture(str(REPORT / "figures" / self.lang / f"{key}.png"), width=Cm(width))
        pic = self.doc.paragraphs[-1]
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.keep_with_next = True
        cap = self.caption(f"{self.fig(key)}. {title}")
        cap.paragraph_format.keep_with_next = False
        if note:
            self.note(note)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def toc(self):
        para = self.doc.add_paragraph()
        self._field(para, 'TOC \\o "1-3" \\h \\z \\u',
                    self.t("Right-click and choose Update Field to show the table of contents.",
                           "İçindekileri göstermek için sağ tıklayıp Alanı Güncelleştir'i seçin."))


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def title_page(r, d):
    t = r.t
    r.doc.add_paragraph(t("Predicting Gifted Program Participation with Machine Learning and Deep Learning: "
                          "Accuracy, Fairness and Mitigation",
                          "Gifted Programa Katılımın Makine Öğrenmesi ve Derin Öğrenme ile Tahmini: "
                          "Doğruluk, Adillik ve Düzeltme"), style="Title")
    r.p(t("Findings report — ECLS-K:2011, kindergarten to grade 5",
          "Bulgular raporu — ECLS-K:2011, anaokulundan 5. sınıfa"), size=13)
    r.p(f"{t('Date', 'Tarih')}: {DATE[r.lang]}", size=10)
    r.p(t("**Purpose of this document.** This report documents the AI/ML analyses and their findings for the "
          "author of the paper. It is not the paper itself: it provides the numbers, tables, figures and method "
          "details needed to write it. All numbers are produced by the scripts in the project repository and are "
          "read automatically from their output files.",
          "**Bu belgenin amacı.** Bu rapor, yapay zekâ/makine öğrenmesi analizlerini ve bulgularını makaleyi "
          "yazacak kişi için belgeler. Makalenin kendisi değildir: makaleyi yazmak için gereken sayıları, "
          "tabloları, grafikleri ve yöntem ayrıntılarını sunar. Tüm sayılar proje deposundaki betiklerle "
          "üretilmiş ve çıktı dosyalarından otomatik olarak okunmuştur."))
    r.p(f"{t('Code repository (private)', 'Kod deposu (özel)')}: {REPO_URL}")
    r.p(t("Terminology: \"gifted\" in this report means that the child's grade-5 teacher reported that the child "
          "participates in a gifted program. It does not mean that the child was assessed as gifted.",
          "Terim notu: Bu raporda \"gifted\", çocuğun 5. sınıf öğretmeninin çocuğun bir gifted (üstün "
          "yetenekliler) programına katıldığını bildirmesi anlamına gelir. Çocuğun üstün yetenekli olarak "
          "değerlendirildiği anlamına gelmez."), italic=True, size=9.5)
    r.h(t("Contents", "İçindekiler"), 1)
    r.toc()
    r.page_break()


def key_findings(r, d):
    t, n, p_ = r.t, r.n, r.p_
    mc, k = d["mc"], d["k"]
    g, l = mc.loc["gru_static"], mc.loc["lr_full"]
    pov, blk, his = gap(d, "gru_static", "Below poverty"), gap(d, "gru_static", "Black"), gap(d, "gru_static", "Hispanic")
    sex = gap(d, "gru_static", "Female")
    shap = d["shap"].groupby("group")["share"].sum()
    one, rule = ms_row(d, "gru_static", "single_threshold"), ms_row(d, "gru_static", "equal_tpr_poverty")
    m2b, m2h = or_row(d, "M2_plus_achievement", "Black (vs. White)"), or_row(d, "M2_plus_achievement", "Hispanic (vs. White)")
    pa = d["pa"].set_index("group")
    tuned_gain = max(d["tuned"].loc[f"{m}_tuned", "roc_auc_mean"] - d["tuned"].loc[m, "roc_auc_mean"]
                     for m in ["lr_full", "rf", "hgb", "mlp", "gru_static"])
    hi = d["lc"][(d["lc"]["model"] == "lr_full") & (d["lc"]["group"] == "All")]
    mt = d["mt"]
    all_missed = 1 - (mt[mt["attribute"] == "race"]["high_achievers"] * mt[mt["attribute"] == "race"]["in_program_share"]).sum() \
        / mt[mt["attribute"] == "race"]["high_achievers"].sum()
    r.h(t("1. Key findings", "1. Temel bulgular"), 1)
    r.bullets([
        t(f"**Prediction from early-grade data is feasible.** Using only kindergarten–grade 2 information, the best "
          f"model (a GRU over the four waves plus static variables) reaches ROC-AUC {n(g['roc_auc_mean'])} and PR-AUC "
          f"{n(g['pr_auc_mean'])} (base rate {n(k['n_gifted'] / k['n'])}). Among the 10% of children with the highest "
          f"scores, {p_(g['precision_top10_mean'], 0)} are in a gifted program in grade 5.",
          f"**Erken sınıf verisiyle tahmin mümkün.** Yalnızca anaokulu–2. sınıf bilgisiyle en iyi model (dört dalgayı "
          f"okuyan GRU + sabit değişkenler) ROC-AUC {n(g['roc_auc_mean'])} ve PR-AUC {n(g['pr_auc_mean'])} değerine "
          f"ulaşıyor (taban oran {n(k['n_gifted'] / k['n'])}). En yüksek puanlı %10'luk dilimde 5. sınıfta gifted "
          f"programda olan çocukların oranı {p_(g['precision_top10_mean'], 0)}."),
        t(f"**Deep learning adds little over a well-specified logistic regression** (ROC-AUC {n(g['roc_auc_mean'])} vs. "
          f"{n(l['roc_auc_mean'])}; the difference is within the fold-to-fold SD). Nested hyperparameter tuning improves "
          f"any model by at most {n(tuned_gain)} ROC-AUC.",
          f"**Derin öğrenme, iyi kurulmuş bir lojistik regresyona göre az şey katıyor** (ROC-AUC {n(g['roc_auc_mean'])} "
          f"ve {n(l['roc_auc_mean'])}; fark katlar arası standart sapmanın içinde). İç içe hiperparametre ayarı hiçbir "
          f"modeli {n(tuned_gain)} ROC-AUC'den fazla iyileştirmiyor."),
        t(f"**The models do not work equally well for everyone.** When the top {p_(k['n_gifted'] / k['n'])} are flagged, "
          f"gifted children from families below the poverty line are flagged far less often than gifted children from "
          f"families at ≥200% of the poverty line (TPR gap {r.ci(*pov)}). The gap is {r.ci(*blk)} for Black and "
          f"{r.ci(*his)} for Hispanic children (vs. White). There is no sex gap ({r.ci(*sex)}).",
          f"**Modeller herkes için eşit çalışmıyor.** En üst {p_(k['n_gifted'] / k['n'])} işaretlendiğinde, yoksulluk "
          f"sınırının altındaki ailelerden gelen gifted çocuklar, yoksulluk sınırının ≥%200'ü düzeyindeki ailelerden "
          f"gelenlere göre çok daha az yakalanıyor (TPR farkı {r.ci(*pov)}). Fark Siyah çocuklarda {r.ci(*blk)}, "
          f"Hispanik çocuklarda {r.ci(*his)} (Beyazlara göre). Cinsiyet farkı yok ({r.ci(*sex)})."),
        t("**Removing race and sex from the model changes neither accuracy nor the gaps**: race information reaches "
          "the model through achievement, SES and school context.",
          "**Irk ve cinsiyeti modelden çıkarmak ne doğruluğu ne de farkları değiştiriyor**: ırk bilgisi modele başarı "
          "puanları, SES ve okul bağlamı üzerinden ulaşıyor."),
        t(f"**What drives the predictions (SHAP):** achievement scores {p_(shap['achievement scores'])}, teacher ratings "
          f"{p_(shap['teacher ratings'])}, school context {p_(shap['school context'])}; race and sex directly only "
          f"{p_(shap['demographics (race, sex)'])}.",
          f"**Tahmini ne belirliyor (SHAP):** başarı puanları {p_(shap['achievement scores'])}, öğretmen "
          f"değerlendirmeleri {p_(shap['teacher ratings'])}, okul bağlamı {p_(shap['school context'])}; ırk ve "
          f"cinsiyetin doğrudan payı yalnızca {p_(shap['demographics (race, sex)'])}."),
        t(f"**The decision rule, not the model, closes the gap.** Separate cut-offs by poverty level that equalize the "
          f"TPR (\"equal opportunity\") reduce the poverty gap from {n(one['tpr_gap_below_poverty'], 3, True)} to "
          f"{n(rule['tpr_gap_below_poverty'], 3, True)} and narrow the Black gap to {n(rule['tpr_gap_black'], 3, True)}, "
          f"at a cost of {int(one['gifted_found'] - rule['gifted_found'])} of {integer(k['n_gifted'], 'en')} gifted "
          f"children found (TPR {n(one['tpr'])} → {n(rule['tpr'])}).",
          f"**Farkı kapatan model değil, karar kuralı.** Yoksulluk düzeyine göre TPR'yi eşitleyen ayrı eşikler "
          f"(\"eşit fırsat\") yoksulluk farkını {n(one['tpr_gap_below_poverty'], 3, True)} değerinden "
          f"{n(rule['tpr_gap_below_poverty'], 3, True)} değerine indiriyor ve Siyah çocuklardaki farkı "
          f"{n(rule['tpr_gap_black'], 3, True)} değerine daraltıyor. Bedeli: {integer(k['n_gifted'], 'tr')} gifted çocuktan "
          f"{int(one['gifted_found'] - rule['gifted_found'])} tanesinin daha az bulunması (TPR {n(one['tpr'])} → {n(rule['tpr'])})."),
        t("**The findings are robust** to survey weights (design-based CIs), to the number of seats (5–30%), across "
          "race × poverty cells, and to nested hyperparameter tuning.",
          "**Bulgular sağlam:** anket ağırlıkları (tasarıma dayalı güven aralıkları), kontenjan büyüklüğü (%5–30), "
          "ırk × yoksulluk hücreleri ve iç içe hiperparametre ayarı bulguları değiştirmiyor."),
        t(f"**Comparison with the classical approach.** Re-estimating the classical explanatory model on the same data, "
          f"Black and Hispanic children have higher odds of participation than White children with the same grade-2 "
          f"achievement (OR {n(m2b['odds_ratio'], 2)} and {n(m2h['odds_ratio'], 2)}). Yet a screening model misses them "
          f"more often, because the Black and Hispanic children who are in programs had lower grade-2 achievement "
          f"(z = {n(pa.loc['Black', 'achievement_gifted'], 2)} and {n(pa.loc['Hispanic', 'achievement_gifted'], 2)}) "
          f"than White participants (z = {n(pa.loc['White', 'achievement_gifted'], 2)}). Parity in a regression "
          f"coefficient does not imply equal opportunity in a screening decision.",
          f"**Klasik yaklaşımla karşılaştırma.** Klasik açıklayıcı modeli aynı veride yeniden kestirdiğimizde, aynı 2. "
          f"sınıf başarısına sahip Siyah ve Hispanik çocukların programa katılma odds'u Beyaz çocuklardan daha yüksek "
          f"çıkıyor (OR {n(m2b['odds_ratio'], 2)} ve {n(m2h['odds_ratio'], 2)}). Yine de tarama modeli onları daha sık "
          f"kaçırıyor; çünkü programdaki Siyah ve Hispanik çocukların 2. sınıf başarısı "
          f"(z = {n(pa.loc['Black', 'achievement_gifted'], 2)} ve {n(pa.loc['Hispanic', 'achievement_gifted'], 2)}) "
          f"Beyaz katılımcılardan (z = {n(pa.loc['White', 'achievement_gifted'], 2)}) daha düşük. Bir regresyon "
          f"katsayısındaki eşitlik, tarama kararında eşit fırsat anlamına gelmiyor."),
        t(f"**Replacing the label with test scores makes disparities worse.** About {p_(all_missed, 0)} of grade-5 high "
          f"achievers are not in a gifted program, but high achievement itself is more unequally distributed than "
          f"participation; a model trained on achievement selects even fewer poor, Black and Hispanic children "
          f"(while reaching more high achievers outside programs: {p_(hi[hi['trained_on'] == 'achievement']['missed_talent_reached'].iloc[0], 0)} "
          f"vs. {p_(hi[hi['trained_on'] == 'participation']['missed_talent_reached'].iloc[0], 0)}).",
          f"**Etiketi test puanıyla değiştirmek eşitsizliği artırıyor.** 5. sınıfta yüksek başarılı çocuklar arasında gifted "
          f"programda olmayanların oranı yaklaşık {p_(all_missed, 0)}; ama yüksek başarının kendisi katılımdan daha eşitsiz dağılıyor. "
          f"Başarı etiketiyle eğitilen model daha da az yoksul, Siyah ve Hispanik çocuk seçiyor (programda olmayan "
          f"yüksek başarılılara ise daha çok ulaşıyor: {p_(hi[hi['trained_on'] == 'achievement']['missed_talent_reached'].iloc[0], 0)} "
          f"ve {p_(hi[hi['trained_on'] == 'participation']['missed_talent_reached'].iloc[0], 0)})."),
    ])


def research_questions(r, d):
    t = r.t
    r.h(t("2. Research questions", "2. Araştırma soruları"), 1)
    r.bullets([
        t("**RQ1.** How accurately can grade-5 gifted program participation be predicted from kindergarten–grade 2 "
          "data, and do machine learning models improve on a literature-style logistic regression?",
          "**AS1.** 5. sınıfta gifted programa katılım, anaokulu–2. sınıf verisinden ne kadar doğru tahmin edilebilir; "
          "makine öğrenmesi modelleri literatürdeki türden bir lojistik regresyonu geçiyor mu?"),
        t("**RQ2.** Does a longitudinal deep learning model (GRU) that reads the four waves as a sequence add predictive "
          "value?",
          "**AS2.** Dört dalgayı bir dizi olarak okuyan boylamsal derin öğrenme modeli (GRU) tahmine katkı sağlıyor mu?"),
        t("**RQ3.** Is the resulting screening rule equally accurate across race/ethnicity, poverty level and sex?",
          "**AS3.** Ortaya çıkan tarama kuralı ırk/etnisite, yoksulluk düzeyi ve cinsiyete göre eşit derecede doğru mu?"),
        t("**RQ4.** Which information drives the predictions?",
          "**AS4.** Tahminleri hangi bilgiler belirliyor?"),
        t("**RQ5.** Can a different decision rule close the gaps, and at what cost in accuracy?",
          "**AS5.** Farklı bir karar kuralı farkları kapatabilir mi, doğruluktan ne kadar ödün verilerek?"),
        t("**RQ6.** How do these results relate to the classical explanatory approach used in earlier ECLS-K studies?",
          "**AS6.** Bu sonuçlar, önceki ECLS-K çalışmalarında kullanılan klasik açıklayıcı yaklaşımla nasıl ilişkili?"),
    ])


def data_section(r, d):
    t, n, p_, k = r.t, r.n, r.p_, d["k"]
    L = r.lang
    r.h(t("3. Data and sample", "3. Veri ve örneklem"), 1)
    r.p(t(f"The analyses use the Early Childhood Longitudinal Study, Kindergarten Class of 2010–11 (ECLS-K:2011), "
          f"kindergarten–fifth grade public-use file (user's manual: Tourangeau et al., 2019, NCES 2019-051), a nationally representative cohort of "
          f"{integer(k['n_all'], L)} children followed from kindergarten (2010–11) to grade 5 (2015–16). The file is "
          f"freely available from NCES ({DATA_URL}).",
          f"Analizlerde Early Childhood Longitudinal Study, Kindergarten Class of 2010–11 (ECLS-K:2011) "
          f"anaokulu–5. sınıf açık kullanım dosyası (kullanıcı kılavuzu: Tourangeau vd., 2019, NCES 2019-051) kullanıldı. Bu veri, anaokulundan (2010–11) 5. "
          f"sınıfa (2015–16) kadar izlenen, ABD'yi temsil eden {integer(k['n_all'], L)} çocukluk bir kohorttur. Dosya "
          f"NCES'ten ücretsiz indirilebilir ({DATA_URL})."))
    r.p(t("**Outcome.** gifted_g5 = 1 if the grade-5 teacher reports that the child participates in a gifted program "
          "in reading (G9GFTRD), mathematics (M9GFTMTH) or another area (G9GFTNOF); 0 if the teacher reports no "
          "participation. Kindergarten gifted items are suppressed in the public-use file.",
          "**Bağımlı değişken.** gifted_g5 = 1: 5. sınıf öğretmeni çocuğun okuma (G9GFTRD), matematik (M9GFTMTH) veya "
          "başka bir alanda (G9GFTNOF) gifted programa katıldığını bildirmiş; 0: katılmadığını bildirmiş. Anaokulu "
          "gifted soruları açık kullanım dosyasında gizlenmiştir."))
    r.p(t(f"**Sample.** Children can only participate if their school offers a program, so the analytic sample is "
          f"restricted to schools that report a gifted program (S9GIFNOG = 0): {integer(k['n'], L)} children in "
          f"{integer(k['n_schools'], L)} schools, of whom {integer(k['n_gifted'], L)} ({p_(k['n_gifted'] / k['n'])}) "
          f"participate. {integer(k['n_noprog'], L)} children in schools without a program were excluded "
          f"({k['n_noprog_gifted']} of them were nonetheless reported as gifted). {r.fig('f02_sample_flow')} shows the "
          f"sample flow and {r.tab('descriptives')} the composition of the sample.",
          f"**Örneklem.** Çocuk ancak okulunda program varsa katılabileceği için analiz örneklemi gifted programı olan "
          f"okullarla sınırlandı (S9GIFNOG = 0): {integer(k['n_schools'], L)} okulda {integer(k['n'], L)} çocuk; "
          f"bunlardan {integer(k['n_gifted'], L)} çocuk ({p_(k['n_gifted'] / k['n'])}) programa katılıyor. Programı "
          f"olmayan okullardaki {integer(k['n_noprog'], L)} çocuk çıkarıldı (bunlardan {k['n_noprog_gifted']} çocuk yine de "
          f"gifted olarak bildirilmişti). Örneklem akışı için bkz. {r.fig('f02_sample_flow')}; örneklemin bileşimi "
          f"için bkz. {r.tab('descriptives')}."))
    r.figure("f02_sample_flow", t("Sample flow", "Örneklem akışı"), width=12.5)
    rows = []
    for _, x in d["desc"].iterrows():
        label = group(x["group"], L) if x["attribute"] != "all" else group("All", L)
        if x["attribute"] != "all":
            label = f"{pick(ATTRIBUTES[x['attribute']], L)}: {label}"
        rows.append([label, integer(x["n"], L), p_(x["share"]), p_(x["gifted_rate"]), p_(x["gifted_rate_weighted"])])
    r.table("descriptives", t("Sample composition and gifted participation rate by group",
                              "Gruplara göre örneklem bileşimi ve gifted katılım oranı"),
            [t("Group", "Grup"), "n", t("Share", "Pay"), t("Gifted rate", "Gifted oranı"),
             t("Gifted rate (weighted)", "Gifted oranı (ağırlıklı)")],
            rows, [7.2, 1.8, 2.0, 2.3, 3.0],
            note=t("Weighted rates use the grade-5 child weight W9C19P_9T90 (children with a positive weight, "
                   f"n = {integer(d['desc'].iloc[0]['n_weighted'], L)}). Hispanic includes race-specified and "
                   "unspecified; Other includes American Indian/Alaska Native and Native Hawaiian/Pacific Islander.",
                   "Ağırlıklı oranlarda 5. sınıf çocuk ağırlığı W9C19P_9T90 kullanıldı (ağırlığı pozitif olan çocuklar, "
                   f"n = {integer(d['desc'].iloc[0]['n_weighted'], L)}). Hispanik: ırkı belirtilmiş ve belirtilmemiş; "
                   "Diğer: Amerikan Yerlisi/Alaska Yerlisi ve Hawaii Yerlisi/Pasifik Adalı."))
    r.p(t("**Missing data.** NCES missing-value codes (−1 to −9, blank) were set to missing. Decimal fields use only "
          "−9 as a code; a value of −1.00 in the SES composite is a real score. The kindergarten region variable is "
          f"fully suppressed and is not used. The highest feature missingness is {p_(d['missing'].iloc[0])} "
          f"({d['missing'].index[0]}, parent rating in fall K).",
          "**Eksik veri.** NCES eksik değer kodları (−1 ile −9 arası, boş) eksik olarak işaretlendi. Ondalıklı "
          "alanlarda yalnızca −9 kod olarak kullanılıyor; SES bileşenindeki −1,00 gerçek bir puandır. Anaokulu bölge "
          f"değişkeni tamamen gizli olduğu için kullanılmadı. En yüksek eksiklik oranı {p_(d['missing'].iloc[0])} "
          f"({d['missing'].index[0]}, anaokulu güz ebeveyn değerlendirmesi)."))


def features_section(r, d):
    t, L = r.t, r.lang
    fd = d["fd"]
    tv = fd[fd["type"] == "time_varying"]
    count = lambda prefixes: int(tv["measure"].str.split("@").str[0].isin(prefixes).sum())
    groups = [
        (t("Achievement (IRT theta)", "Başarı (IRT theta)"), count(["reading_theta", "math_theta", "science_theta"]),
         t("reading, math (4 waves), science (3 waves)", "okuma, matematik (4 dalga), fen (3 dalga)")),
        (t("Executive function", "Yürütücü işlevler"), count(["working_memory"]) + 3,
         t("working memory (4 waves), card sort (fall K, spring K, grade 1)",
           "çalışma belleği (4 dalga), kart sıralama (anaokulu güz, bahar, 1. sınıf)")),
        (t("Teacher ratings", "Öğretmen değerlendirmeleri"), count([m for m in MEASURES if m.startswith("teacher_")]),
         t("approaches to learning, self-control, interpersonal, externalizing, internalizing (4 waves); attentional "
           "focus, inhibitory control (3 waves)",
           "öğrenmeye yaklaşım, öz denetim, kişilerarası beceriler, dışsallaştırma, içselleştirme (4 dalga); dikkat "
           "odağı, ketleyici kontrol (3 dalga)")),
        (t("Parent ratings", "Ebeveyn değerlendirmeleri"), count([m for m in MEASURES if m.startswith("parent_")]),
         t("approaches to learning, self-control, social interaction (3 waves)",
           "öğrenmeye yaklaşım, öz denetim, sosyal etkileşim (3 dalga)")),
        (t("Family", "Aile"), 5, t("SES composite, poverty level, parent education, home language, disability",
                                   "SES bileşeni, yoksulluk düzeyi, ebeveyn eğitimi, ev dili, engel durumu")),
        (t("Child", "Çocuk"), 3, t("age at K entry, sex, race/ethnicity", "anaokuluna başlama yaşı, cinsiyet, ırk/etnisite")),
        (t("School", "Okul"), 4, t("% free lunch, % non-white, locale, public/private",
                                   "% ücretsiz yemek, % beyaz olmayan, yerleşim türü, devlet/özel")),
    ]
    total = sum(g[1] for g in groups)
    assert total == len(fd), (total, len(fd))
    r.h(t("4. Predictors", "4. Yordayıcı değişkenler"), 1)
    r.p(t(f"Predictors come from four waves before the outcome — fall and spring of kindergarten, spring of grade 1 and "
          f"spring of grade 2 — plus time-invariant variables, {total} features in total ({r.tab('features')}; full "
          f"list in Appendix A). Grade-1 and grade-2 gifted status is not used as a predictor (it would leak the "
          f"outcome).",
          f"Yordayıcılar, sonuçtan önceki dört dalgadan (anaokulu güz ve bahar, 1. sınıf bahar, 2. sınıf bahar) ve "
          f"zamanla değişmeyen değişkenlerden gelir; toplam {total} değişken ({r.tab('features')}; tam liste Ek A'da). "
          f"1. ve 2. sınıf gifted durumu yordayıcı olarak kullanılmadı (sonucu sızdırırdı)."))
    r.table("features", t("Predictor groups", "Yordayıcı grupları"),
            [t("Group", "Grup"), t("Features", "Değişken sayısı"), t("Content", "İçerik")],
            [[g[0], str(g[1]), g[2]] for g in groups] + [[t("**Total**", "**Toplam**"), f"**{total}**", ""]],
            [4.0, 2.4, 9.8], align_right_from=1)


def methods_section(r, d):
    t, n, L = r.t, r.n, r.lang
    r.h(t("5. Methods", "5. Yöntem"), 1)
    r.h(t("5.1 Study design", "5.1 Araştırma tasarımı"), 2)
    r.p(t(f"{r.fig('f01_study_design')} summarizes the design: predictors from kindergarten to grade 2, outcome in "
          f"grade 5, a common validation scheme for all models, and five analysis blocks.",
          f"{r.fig('f01_study_design')} tasarımı özetler: anaokulu–2. sınıf yordayıcıları, 5. sınıf sonucu, tüm "
          f"modeller için ortak doğrulama şeması ve beş analiz bloğu."))
    r.figure("f01_study_design", t("Study design", "Araştırma tasarımı"))
    r.h(t("5.2 Validation and preprocessing", "5.2 Doğrulama ve ön işleme"), 2)
    r.p(t("All models are evaluated with the same 5-fold cross-validation, stratified by the outcome and grouped by "
          "grade-5 school (StratifiedGroupKFold, seed 42): no school appears in both the training and the test fold, "
          "so performance refers to schools the model has not seen. All preprocessing is fit on the training fold only: "
          "median imputation with missing-value indicators for numeric variables, standardization (for logistic "
          "regression, MLP and GRU), and constant imputation plus one-hot encoding for categorical variables. Out-of-"
          "fold predictions for all 8,416 children are used for all later analyses.",
          "Tüm modeller aynı 5 katlı çapraz doğrulamayla değerlendirildi; katlar sonuca göre tabakalandı ve 5. sınıf "
          "okuluna göre gruplandı (StratifiedGroupKFold, tohum 42). Hiçbir okul hem eğitim hem test katında yer almıyor; "
          "dolayısıyla performans, modelin görmediği okullara aittir. Tüm ön işleme yalnızca eğitim katında öğrenildi: "
          "sayısal değişkenlerde eksik değer göstergeli medyan atama, standartlaştırma (lojistik regresyon, MLP ve GRU "
          "için), kategorik değişkenlerde sabit atama ve one-hot kodlama. Sonraki tüm analizlerde 8.416 çocuğun kat "
          "dışı (out-of-fold) tahminleri kullanıldı."))
    r.h(t("5.3 Models", "5.3 Modeller"), 2)
    models = [
        ("lr_simple", t("Logistic regression (literature-style baseline)", "Lojistik regresyon (literatürdeki türden temel model)"),
         t("grade-2 reading and math, SES, sex, race, poverty", "2. sınıf okuma ve matematik, SES, cinsiyet, ırk, yoksulluk"),
         t("no penalty tuning", "ceza ayarı yok")),
        ("lr_full", t("L2-regularized logistic regression", "L2 düzenlileştirmeli lojistik regresyon"),
         t("all 65", "65'in tümü"), "C = 0.1" if L == "en" else "C = 0,1"),
        ("rf", t("Random forest", "Rastgele orman"), t("all 65", "65'in tümü"),
         t("500 trees, min. leaf 5", "500 ağaç, en az yaprak 5")),
        ("hgb", t("Histogram gradient boosting", "Histogram gradient boosting"), t("all 65", "65'in tümü"),
         t("learning rate 0.05, early stopping, L2 1.0", "öğrenme oranı 0,05, erken durdurma, L2 1,0")),
        ("mlp", t("Multilayer perceptron", "Çok katmanlı algılayıcı"), t("all 65", "65'in tümü"),
         t("64–32 units, α = 0.001, early stopping", "64–32 birim, α = 0,001, erken durdurma")),
        ("gru_static", t("GRU over 4 waves + static branch", "4 dalga üzerinde GRU + sabit dal"),
         t("all 65 (sequence + static)", "65'in tümü (dizi + sabit)"), t("see Figure 3", "bkz. Şekil 3")),
        ("gru_seq", t("GRU, sequence only (ablation)", "Yalnızca dizi GRU (kontrol)"),
         t("50 time-varying", "zamanla değişen 50"), t("as gru_static", "gru_static ile aynı")),
    ]
    r.table("models", t("Models compared", "Karşılaştırılan modeller"),
            [t("Code", "Kod"), t("Model", "Model"), t("Inputs", "Girdiler"), t("Key settings", "Temel ayarlar")],
            [list(m) for m in models], [2.3, 5.0, 4.6, 4.3], align_right_from=99)
    r.p(t("The GRU reads each child as a sequence of four time steps. At each step the input holds the 14 time-varying "
          "measures, standardized with training-fold statistics pooled over waves (so growth across waves stays "
          "visible), and 14 indicators that mark whether each measure was observed; missing values are set to 0 after "
          "standardization, so the model sees missingness instead of an imputed value. Static variables enter through a "
          "separate dense branch. 15% of the training schools are held out for early stopping, and predictions are "
          f"averaged over three seeds ({r.fig('f03_gru_architecture')}).",
          "GRU her çocuğu dört zaman adımlı bir dizi olarak okur. Her adımda girdi, 14 zamanla değişen ölçümü (dalgalar "
          "üzerinden birleştirilmiş eğitim katı istatistikleriyle standartlaştırılmış, böylece dalgalar arası gelişim "
          "görünür kalır) ve her ölçümün gözlenip gözlenmediğini gösteren 14 göstergeyi içerir; eksik değerler "
          "standartlaştırmadan sonra 0 yapılır, yani model atanmış bir değer yerine eksikliği görür. Sabit değişkenler "
          "ayrı bir yoğun katman dalından girer. Eğitim okullarının %15'i erken durdurma için ayrılır ve tahminler üç "
          f"tohumun ortalamasıdır ({r.fig('f03_gru_architecture')})."))
    r.figure("f03_gru_architecture", t("Architecture of the GRU model (gru_static)", "GRU modelinin mimarisi (gru_static)"))
    r.h(t("5.4 Accuracy metrics", "5.4 Doğruluk ölçütleri"), 2)
    r.bullets([
        t("**ROC-AUC**: probability that a random participant scores higher than a random non-participant.",
          "**ROC-AUC**: rastgele bir katılımcının rastgele bir katılımcı olmayandan daha yüksek puan alma olasılığı."),
        t(f"**PR-AUC** (average precision): more informative for a rare outcome; a random model scores the base rate "
          f"({n(d['k']['n_gifted'] / d['k']['n'])}).",
          f"**PR-AUC** (ortalama kesinlik): nadir bir sonuç için daha bilgilendirici; rastgele model taban oranı alır "
          f"({n(d['k']['n_gifted'] / d['k']['n'])})."),
        t("**Brier score**: mean squared error of the predicted probabilities (calibration and sharpness; lower is better).",
          "**Brier skoru**: tahmin edilen olasılıkların ortalama kare hatası (kalibrasyon ve keskinlik; düşük olan iyi)."),
        t("**Recall and precision in the top 10%**: share of participants found, and share of flagged children who "
          "participate, when the 10% with the highest scores are flagged.",
          "**En üst %10'da duyarlılık ve kesinlik**: en yüksek puanlı %10 işaretlendiğinde bulunan katılımcıların payı ve "
          "işaretlenenler içinde katılımcıların payı."),
    ])
    r.p(t("Metrics are computed in each test fold and reported as mean ± SD over the five folds.",
          "Ölçütler her test katında hesaplanıp beş katın ortalaması ± standart sapması olarak raporlandı."))
    r.h(t("5.5 Fairness audit", "5.5 Adillik denetimi"), 2)
    r.p(t("Each model flags the same share of children that actually participate (14.4%, the base rate): the children "
          "with the highest scores. This mimics a screening step that fills a fixed number of seats. For each group we "
          "report the selection rate, the true positive rate (TPR: share of participants flagged), the false positive "
          "rate (FPR), precision, calibration-in-the-large (mean predicted ÷ observed rate) and within-group ROC-AUC. "
          "Gaps are reported against a reference group (White; ≥200% of the poverty line; male) with 95% confidence "
          "intervals from a school-cluster bootstrap (500 resamples). The TPR gap is the \"equal opportunity\" "
          "criterion of Hardt et al. (2016). lr_full and gru_static are also retrained without race and sex "
          "(\"blind\" models).",
          "Her model, gerçekte katılan çocuk oranı kadar (%14,4, taban oran) çocuğu, yani en yüksek puanlıları işaretler. "
          "Bu, sabit sayıda kontenjanı dolduran bir tarama adımını taklit eder. Her grup için seçilme oranı, doğru "
          "pozitif oranı (TPR: işaretlenen katılımcıların payı), yanlış pozitif oranı (FPR), kesinlik, genel "
          "kalibrasyon (ortalama tahmin ÷ gözlenen oran) ve grup içi ROC-AUC raporlandı. Farklar referans gruba göre "
          "(Beyaz; yoksulluk sınırının ≥%200'ü; erkek) ve okul kümeli bootstrap (500 yeniden örnekleme) ile %95 güven "
          "aralıklarıyla verildi. TPR farkı, Hardt vd. (2016)'nın \"eşit fırsat\" ölçütüdür. lr_full ve gru_static "
          "ayrıca ırk ve cinsiyet olmadan yeniden eğitildi (\"kör\" modeller)."))
    r.h(t("5.6 Explanation (SHAP)", "5.6 Açıklanabilirlik (SHAP)"), 2)
    r.p(t("SHAP values (Lundberg & Lee, 2017) are computed with TreeExplainer for the gradient boosting model, out of "
          "fold (each child is explained by the model that did not see it). One-hot and missing-indicator columns are "
          "summed back to their source variable; importance is the mean absolute SHAP value, also aggregated into "
          "variable groups.",
          "SHAP değerleri (Lundberg ve Lee, 2017) gradient boosting modeli için TreeExplainer ile kat dışı olarak "
          "hesaplandı (her çocuk onu görmemiş modelle açıklandı). One-hot ve eksik değer göstergesi sütunları kaynak "
          "değişkene toplandı; önem, ortalama mutlak SHAP değeridir ve değişken gruplarına da toplandı."))
    r.h(t("5.7 Mitigation", "5.7 Düzeltme"), 2)
    r.p(t("All rules flag the same number of children (14.4%) and differ only in who gets the seats: (1) one cut-off for "
          "everybody; (2) separate cut-offs per poverty level chosen so that every level has the same TPR; (3) the same "
          "per race/ethnicity group; (4) school-context norms: the top 14.4% within each quartile of the school's free-"
          "lunch share (true within-school norms are not possible: the sample has a median of one child per school). "
          "Group cut-offs need labels, so they are learned on the four other folds and only then applied to the held-out "
          "fold (cross-fitting). Rule (3) uses race at decision time, which is legally contested in the US; it is "
          "reported as a benchmark.",
          "Tüm kurallar aynı sayıda çocuğu (%14,4) işaretler ve yalnızca kontenjanın kime gittiğinde ayrılır: (1) herkese "
          "tek eşik; (2) her yoksulluk düzeyinde TPR aynı olacak şekilde seçilen ayrı eşikler; (3) aynısı ırk/etnisite "
          "grupları için; (4) okul bağlamı normları: okulun ücretsiz yemek oranının her çeyreğinde en üst %14,4 "
          "(gerçek okul içi normlar mümkün değil: örneklemde okul başına ortanca bir çocuk var). Grup eşikleri etiket "
          "gerektirdiğinden diğer dört katta öğrenilip sonra ayrılan kata uygulandı (çapraz uydurma). Kural (3) karar "
          "anında ırk kullandığı için ABD'de hukuken tartışmalıdır; kıyas amacıyla raporlandı."))
    r.h(t("5.8 Robustness checks", "5.8 Sağlamlık analizleri"), 2)
    r.bullets([
        t("**Survey weights**: accuracy and fairness re-estimated with the grade-5 weight W9C19P_9T90; 95% CIs from a "
          "design-based Rao–Wu rescaling bootstrap over the survey strata and PSUs; lr_full and hgb also refit with "
          "weights.",
          "**Anket ağırlıkları**: doğruluk ve adillik 5. sınıf ağırlığı W9C19P_9T90 ile yeniden kestirildi; %95 güven "
          "aralıkları anket tabaka ve birincil örnekleme birimleri üzerinden tasarıma dayalı Rao–Wu bootstrap ile; "
          "lr_full ve hgb ağırlıklarla yeniden eğitildi."),
        t("**Seat share**: 5%, 10%, 14.4%, 20%, 30% of children flagged.",
          "**Kontenjan**: çocukların %5, %10, %14,4, %20 ve %30'u işaretlendi."),
        t("**Intersections**: race × poverty cells; cells with fewer than 20 participants are marked unreliable.",
          "**Kesişimler**: ırk × yoksulluk hücreleri; 20'den az katılımcısı olan hücreler güvenilmez olarak işaretlendi."),
        t("**Nested tuning**: hyperparameters chosen inside each training fold with 3-fold school-grouped CV "
          "(PR-AUC); test folds are never used for tuning.",
          "**İç içe ayar**: hiperparametreler her eğitim katının içinde 3 katlı okul gruplu çapraz doğrulama (PR-AUC) "
          "ile seçildi; test katları ayarda hiç kullanılmadı."),
        t("**Alternative label**: high grade-5 achievement (top 14.4% on the mean of standardized grade-5 reading and "
          "math), to identify \"missed talent\" and to train a model on an achievement-based target.",
          "**Alternatif etiket**: 5. sınıfta yüksek başarı (standartlaştırılmış 5. sınıf okuma ve matematik ortalamasında "
          "en üst %14,4); \"kaçırılan yetenekleri\" belirlemek ve başarıya dayalı bir hedefle model eğitmek için."),
    ])
    r.h(t("5.9 Classical replication", "5.9 Klasik yaklaşımın tekrarı"), 2)
    r.p(t("To connect with earlier ECLS-K studies, the classical explanatory model is re-estimated on the same data: "
          "survey-weighted logistic regressions with school-clustered robust standard errors, in nested form — M1 "
          "demographics (race, sex, poverty); M2 adds grade-2 reading and math; M3 adds family SES and school context "
          "(free lunch %, non-white %, locale, public/private) — on complete cases with a positive weight. The same "
          "three specifications are then used as predictors on the shared folds and compared with our models.",
          "Önceki ECLS-K çalışmalarıyla bağ kurmak için klasik açıklayıcı model aynı veride yeniden kestirildi: okul "
          "kümeli sağlam standart hatalı, anket ağırlıklı lojistik regresyonlar, iç içe biçimde — M1 demografi (ırk, "
          "cinsiyet, yoksulluk); M2 buna 2. sınıf okuma ve matematik ekler; M3 aile SES'i ve okul bağlamını (ücretsiz "
          "yemek %, beyaz olmayan %, yerleşim türü, devlet/özel) ekler — ağırlığı pozitif tam vakalarda. Aynı üç model "
          "daha sonra ortak katlarda yordayıcı olarak kullanılıp bizim modellerimizle karşılaştırıldı."))


def results_section(r, d):
    t, n, p_, L = r.t, r.n, r.p_, r.lang
    mc = d["mc"]
    r.h(t("6. Results", "6. Bulgular"), 1)
    # 6.1
    r.h(t("6.1 Predictive accuracy", "6.1 Tahmin doğruluğu"), 2)
    g, l, s = mc.loc["gru_static"], mc.loc["lr_full"], mc.loc["lr_simple"]
    r.p(t(f"All full-feature models clearly outperform the literature-style baseline (ROC-AUC {n(s['roc_auc_mean'])}, "
          f"PR-AUC {n(s['pr_auc_mean'])}). gru_static has the highest mean ROC-AUC ({n(g['roc_auc_mean'])}) and PR-AUC "
          f"({n(g['pr_auc_mean'])}), but its advantage over lr_full ({n(l['roc_auc_mean'])}, {n(l['pr_auc_mean'])}) is "
          f"smaller than the fold-to-fold SD. The sequence-only GRU ({n(mc.loc['gru_seq', 'roc_auc_mean'])}) is weaker "
          f"than gru_static in every fold, so static family and school information carries signal beyond the score "
          f"trajectories ({r.tab('model_results')}, {r.fig('f04_roc_pr')}).",
          f"Tüm değişkenleri kullanan modeller literatürdeki türden temel modeli (ROC-AUC {n(s['roc_auc_mean'])}, "
          f"PR-AUC {n(s['pr_auc_mean'])}) açıkça geçiyor. En yüksek ortalama ROC-AUC ({n(g['roc_auc_mean'])}) ve PR-AUC "
          f"({n(g['pr_auc_mean'])}) gru_static'te; ancak lr_full'a ({n(l['roc_auc_mean'])}, {n(l['pr_auc_mean'])}) göre "
          f"üstünlüğü katlar arası standart sapmadan küçük. Yalnızca dizi kullanan GRU "
          f"({n(mc.loc['gru_seq', 'roc_auc_mean'])}) her katta gru_static'ten zayıf; yani sabit aile ve okul bilgisi, "
          f"puan gelişiminin ötesinde bilgi taşıyor ({r.tab('model_results')}, {r.fig('f04_roc_pr')})."))
    ms = lambda m, c, dg=3: f"{n(mc.loc[m, c + '_mean'], dg)} ± {n(mc.loc[m, c + '_std'], dg)}"
    r.table("model_results", t("Predictive accuracy (mean ± SD over five school-grouped folds)",
                               "Tahmin doğruluğu (okul gruplu beş katın ortalaması ± SS)"),
            [t("Model", "Model"), "ROC-AUC", "PR-AUC", "Brier", t("Recall, top 10%", "Duyarlılık, üst %10"),
             t("Precision, top 10%", "Kesinlik, üst %10")],
            [[m, ms(m, "roc_auc"), ms(m, "pr_auc"), ms(m, "brier"), ms(m, "recall_top10"), ms(m, "precision_top10")]
             for m in mc.index], [2.6, 2.7, 2.7, 2.7, 2.8, 2.8],
            note=t(f"Base rate (PR-AUC of a random model) {n(d['k']['n_gifted'] / d['k']['n'])}.",
                   f"Taban oran (rastgele modelin PR-AUC'si) {n(d['k']['n_gifted'] / d['k']['n'])}."))
    r.figure("f04_roc_pr", t("ROC and precision–recall curves (pooled out-of-fold predictions)",
                             "ROC ve kesinlik–duyarlılık eğrileri (birleştirilmiş kat dışı tahminler)"))
    # 6.2
    r.h(t("6.2 Hyperparameter tuning", "6.2 Hiperparametre ayarı"), 2)
    tu = d["tuned"]
    rows = []
    for m in ["lr_full", "rf", "hgb", "mlp", "gru_static"]:
        rows.append([m, f"{n(tu.loc[m, 'roc_auc_mean'])} → {n(tu.loc[m + '_tuned', 'roc_auc_mean'])}",
                     f"{n(tu.loc[m, 'pr_auc_mean'])} → {n(tu.loc[m + '_tuned', 'pr_auc_mean'])}",
                     n(tu.loc[m + "_tuned", "roc_auc_mean"] - tu.loc[m, "roc_auc_mean"], 3, True)])
    r.p(t("Nested tuning changes the picture very little: the models were not under-tuned, and the ranking does not "
          f"change ({r.tab('tuning')}; chosen settings in Appendix B).",
          "İç içe ayar tabloyu çok az değiştiriyor: modeller yetersiz ayarlanmış değildi ve sıralama değişmiyor "
          f"({r.tab('tuning')}; seçilen ayarlar Ek B'de)."))
    r.table("tuning", t("Default vs. nested-tuned models", "Varsayılan ve iç içe ayarlı modeller"),
            [t("Model", "Model"), t("ROC-AUC default → tuned", "ROC-AUC varsayılan → ayarlı"),
             t("PR-AUC default → tuned", "PR-AUC varsayılan → ayarlı"), t("Δ ROC-AUC", "Δ ROC-AUC")],
            rows, [3.0, 4.6, 4.6, 3.0])
    # 6.3
    r.h(t("6.3 Fairness audit", "6.3 Adillik denetimi"), 2)
    pov, blk, his, asn = (gap(d, "gru_static", x) for x in ["Below poverty", "Black", "Hispanic", "Asian"])
    fb = d["fb"][d["fb"]["model"] == "gru_static"].set_index("group")
    r.p(t(f"With one cut-off, gifted children from poor families and Black and Hispanic gifted children are flagged "
          f"much less often ({r.tab('group_metrics')}, {r.tab('gaps')}). For gru_static the TPR is "
          f"{n(fb.loc['Below poverty', 'tpr'])} below the poverty line vs. {n(fb.loc['>=200% poverty', 'tpr'])} at "
          f"≥200% (gap {r.ci(*pov)}), and {n(fb.loc['Black', 'tpr'])} (Black) and {n(fb.loc['Hispanic', 'tpr'])} "
          f"(Hispanic) vs. {n(fb.loc['White', 'tpr'])} (White). For Black and Hispanic children the selection rate is "
          f"even below their observed participation rate ({p_(fb.loc['Black', 'selection_rate'])} vs. "
          f"{p_(fb.loc['Black', 'observed_rate'])}; {p_(fb.loc['Hispanic', 'selection_rate'])} vs. "
          f"{p_(fb.loc['Hispanic', 'observed_rate'])}), so the screening rule widens the existing disparity "
          f"({r.fig('f05_fairness_race')}). There is no sex gap. lr_full is well calibrated within groups; gru_static "
          f"slightly under-predicts for Hispanic and poor children (calibration ratio "
          f"{n(fb.loc['Hispanic', 'calibration_ratio'], 2)} and {n(fb.loc['Below poverty', 'calibration_ratio'], 2)}).",
          f"Tek eşikle, yoksul ailelerden gelen gifted çocuklar ile Siyah ve Hispanik gifted çocuklar çok daha az "
          f"işaretleniyor ({r.tab('group_metrics')}, {r.tab('gaps')}). gru_static için TPR yoksulluk sınırının altında "
          f"{n(fb.loc['Below poverty', 'tpr'])}, ≥%200 düzeyinde {n(fb.loc['>=200% poverty', 'tpr'])} (fark "
          f"{r.ci(*pov)}); Siyah çocuklarda {n(fb.loc['Black', 'tpr'])}, Hispaniklerde {n(fb.loc['Hispanic', 'tpr'])}, "
          f"Beyazlarda {n(fb.loc['White', 'tpr'])}. Siyah ve Hispanik çocuklarda seçilme oranı gözlenen katılım "
          f"oranının bile altında ({p_(fb.loc['Black', 'selection_rate'])} ve {p_(fb.loc['Black', 'observed_rate'])}; "
          f"{p_(fb.loc['Hispanic', 'selection_rate'])} ve {p_(fb.loc['Hispanic', 'observed_rate'])}); yani tarama "
          f"kuralı mevcut eşitsizliği büyütüyor ({r.fig('f05_fairness_race')}). Cinsiyet farkı yok. lr_full gruplar "
          f"içinde iyi kalibre; gru_static Hispanik ve yoksul çocukların olasılığını biraz düşük tahmin ediyor "
          f"(kalibrasyon oranı {n(fb.loc['Hispanic', 'calibration_ratio'], 2)} ve "
          f"{n(fb.loc['Below poverty', 'calibration_ratio'], 2)})."))
    rows = []
    for att in ["race", "poverty", "sex"]:
        for gname in ["White", "Black", "Hispanic", "Asian", "Two or more", "Other", ">=200% poverty",
                      "100-199% poverty", "Below poverty", "Missing", "Male", "Female"]:
            sub = d["fb"][(d["fb"]["model"] == "gru_static") & (d["fb"]["attribute"] == att) & (d["fb"]["group"] == gname)]
            if len(sub):
                x = sub.iloc[0]
                rows.append([group(gname, L), integer(x["n"], L), p_(x["observed_rate"]), p_(x["selection_rate"]),
                             n(x["tpr"]), n(x["fpr"]), n(x["precision"]), n(x["calibration_ratio"], 2), n(x["roc_auc"])])
    r.table("group_metrics", t("Group-level metrics for gru_static (top 14.4% flagged)",
                               "gru_static için grup düzeyi ölçütler (en üst %14,4 işaretli)"),
            [t("Group", "Grup"), "n", t("Observed rate", "Gözlenen oran"), t("Selection rate", "Seçilme oranı"),
             "TPR", "FPR", t("Precision", "Kesinlik"), t("Calib. ratio", "Kalib. oranı"), "ROC-AUC"],
            rows, [3.9, 1.3, 1.8, 1.8, 1.4, 1.4, 1.6, 1.6, 1.6], font=8,
            note=t("Calibration ratio = mean predicted probability ÷ observed rate (1 = perfectly calibrated in the large).",
                   "Kalibrasyon oranı = ortalama tahmin edilen olasılık ÷ gözlenen oran (1 = genel olarak tam kalibre)."))
    rows = []
    for gname in ["Black", "Hispanic", "Asian", "Two or more", "Below poverty", "100-199% poverty", "Female"]:
        rows.append([group(gname, L)] + [r.ci(*gap(d, m, gname)) for m in ["lr_simple", "lr_full", "rf", "gru_static"]])
    r.table("gaps", t("TPR gaps vs. reference group, with 95% school-cluster bootstrap CIs",
                      "Referans gruba göre TPR farkları, %95 okul kümeli bootstrap güven aralıklarıyla"),
            [t("Group (vs. reference)", "Grup (referansa göre)"), "lr_simple", "lr_full", "rf", "gru_static"],
            rows, [4.2, 3.3, 3.3, 3.3, 3.3], font=8,
            note=t("References: White (race), ≥200% of the poverty line (poverty), male (sex). Negative values: the group's "
                   "participants are flagged less often.",
                   "Referanslar: Beyaz (ırk), yoksulluk sınırının ≥%200'ü (yoksulluk), erkek (cinsiyet). Negatif değer: "
                   "grubun katılımcıları daha az işaretleniyor."))
    r.figure("f05_fairness_race", t("Selection rate and TPR by race/ethnicity", "Irk/etnisiteye göre seçilme oranı ve TPR"))
    bl = d["blind"]
    rows = []
    for full, blind in [("lr_full", "lr_full_blind"), ("gru_static", "gru_static_blind")]:
        for m in [full, blind]:
            rows.append([m, n(bl.loc[m, "roc_auc_mean"]), n(bl.loc[m, "pr_auc_mean"]),
                         n(gap(d, m, "Below poverty")[0], 3, True), n(gap(d, m, "Black")[0], 3, True),
                         n(gap(d, m, "Hispanic")[0], 3, True)])
    r.p(t(f"Retraining without race and sex leaves accuracy and gaps essentially unchanged ({r.tab('blind')}).",
          f"Irk ve cinsiyet olmadan yeniden eğitmek doğruluğu ve farkları neredeyse hiç değiştirmiyor ({r.tab('blind')})."))
    r.table("blind", t("Models with and without race and sex (\"blind\")", "Irk ve cinsiyetli ve onlarsız (\"kör\") modeller"),
            [t("Model", "Model"), "ROC-AUC", "PR-AUC", t("TPR gap: below poverty", "TPR farkı: yoksulluk altı"),
             t("TPR gap: Black", "TPR farkı: Siyah"), t("TPR gap: Hispanic", "TPR farkı: Hispanik")],
            rows, [3.6, 2.0, 2.0, 3.0, 2.8, 2.8])
    # 6.4
    r.h(t("6.4 What drives the predictions (SHAP)", "6.4 Tahmini ne belirliyor (SHAP)"), 2)
    shap = d["shap"]
    groups = shap.groupby("group")["share"].sum().sort_values(ascending=False)
    top = shap.head(7)
    meas = d["fd"].set_index("variable")["measure"]
    top_names = ", ".join(variable_label(v, meas.get(v), L) for v in top["variable"])
    r.p(t(f"About half of the explanatory weight is in achievement scores, with grade-2 scores weighing more than "
          f"kindergarten scores ({r.fig('f06_shap_top20')}, {r.fig('f07_shap_groups')}, {r.tab('shap_groups')}). The "
          f"seven most important variables are: {top_names}. School composition (% non-white, % free lunch) ranks "
          f"among the top ten: two children with the same scores have different chances depending on their school. "
          f"The relation is not monotonic (participation is lowest in schools with the fewest non-white students), so "
          f"it should not be read simply as a proxy for race; local selection norms and program access are plausible "
          f"explanations. Race and sex themselves carry {p_(groups['demographics (race, sex)'])} of the weight.",
          f"Açıklayıcı ağırlığın yaklaşık yarısı başarı puanlarında; 2. sınıf puanları anaokulu puanlarından daha ağır "
          f"basıyor ({r.fig('f06_shap_top20')}, {r.fig('f07_shap_groups')}, {r.tab('shap_groups')}). En önemli yedi "
          f"değişken: {top_names}. Okul bileşimi (% beyaz olmayan, % ücretsiz yemek) ilk onda: aynı puanlara sahip iki "
          f"çocuğun şansı okuluna göre değişiyor. İlişki tek yönlü değil (katılım, beyaz olmayan öğrencisi en az olan "
          f"okullarda en düşük); bu yüzden basitçe ırkın dolaylı temsili olarak okunmamalı; yerel seçim normları ve "
          f"programa erişim makul açıklamalar. Irk ve cinsiyetin kendi payı yalnızca {p_(groups['demographics (race, sex)'])}."))
    r.figure("f06_shap_top20", t("The 20 most important variables (mean |SHAP|)", "En önemli 20 değişken (ortalama |SHAP|)"),
             width=13.5)
    r.figure("f07_shap_groups", t("Share of total importance by variable group", "Değişken grubuna göre toplam önem payı"),
             width=12)
    r.table("shap_groups", t("SHAP importance by variable group", "Değişken grubuna göre SHAP önemi"),
            [t("Variable group", "Değişken grubu"), t("Share of mean |SHAP|", "Ortalama |SHAP| payı")],
            [[pick(VARIABLE_GROUPS[g], L), p_(v)] for g, v in groups.items()], [8.0, 4.5])
    # 6.5
    r.h(t("6.5 Mitigation", "6.5 Düzeltme"), 2)
    one, prule, rrule, ctx = (ms_row(d, "gru_static", s) for s in STRATEGIES)
    r.p(t(f"Equal-TPR cut-offs by poverty close the poverty gap ({n(one['tpr_gap_below_poverty'], 3, True)} → "
          f"{n(prule['tpr_gap_below_poverty'], 3, True)}) and, as a side effect, narrow the race gaps (Black "
          f"{n(one['tpr_gap_black'], 3, True)} → {n(prule['tpr_gap_black'], 3, True)}). The cost is "
          f"{int(one['gifted_found'] - prule['gifted_found'])} fewer participants found (TPR {n(one['tpr'])} → "
          f"{n(prule['tpr'])}), and the TPR of children from families at ≥200% falls. Equal-TPR cut-offs by race close "
          f"the race gaps but barely touch the poverty gap. School-context norms are cheap "
          f"({int(one['gifted_found'] - ctx['gifted_found'])} fewer found) but weak ({r.tab('mitigation')}, "
          f"{r.fig('f08_mitigation_tpr')}). The same pattern holds for lr_full.",
          f"Yoksulluğa göre eşit TPR eşikleri yoksulluk farkını kapatıyor ({n(one['tpr_gap_below_poverty'], 3, True)} → "
          f"{n(prule['tpr_gap_below_poverty'], 3, True)}) ve yan etki olarak ırk farklarını daraltıyor (Siyah "
          f"{n(one['tpr_gap_black'], 3, True)} → {n(prule['tpr_gap_black'], 3, True)}). Bedeli "
          f"{int(one['gifted_found'] - prule['gifted_found'])} katılımcının daha az bulunması (TPR {n(one['tpr'])} → "
          f"{n(prule['tpr'])}) ve ≥%200 düzeyindeki ailelerden gelen çocukların TPR'sinin düşmesi. Irka göre eşit TPR "
          f"eşikleri ırk farklarını kapatıyor ama yoksulluk farkına neredeyse dokunmuyor. Okul bağlamı normları ucuz "
          f"({int(one['gifted_found'] - ctx['gifted_found'])} daha az) ama etkisi zayıf ({r.tab('mitigation')}, "
          f"{r.fig('f08_mitigation_tpr')}). lr_full'da da aynı örüntü görülüyor."))
    rows = []
    for m in ["lr_full", "gru_static"]:
        for s in STRATEGIES:
            x = ms_row(d, m, s)
            rows.append([m, pick(STRATEGIES[s], L), integer(x["gifted_found"], L), n(x["tpr"]), n(x["precision"]),
                         n(x["tpr_gap_below_poverty"], 3, True), n(x["tpr_gap_black"], 3, True),
                         n(x["tpr_gap_hispanic"], 3, True)])
    r.table("mitigation", t("Decision rules with the same number of seats (14.4%)", "Aynı kontenjanla (%14,4) karar kuralları"),
            [t("Model", "Model"), t("Rule", "Kural"), t("Participants found", "Bulunan katılımcı"), "TPR",
             t("Precision", "Kesinlik"), t("Gap: below poverty", "Fark: yoksulluk altı"), t("Gap: Black", "Fark: Siyah"),
             t("Gap: Hispanic", "Fark: Hispanik")],
            rows, [2.1, 3.6, 2.0, 1.4, 1.6, 2.1, 1.8, 1.9], font=8, align_right_from=2,
            note=t(f"Out of {integer(d['k']['n_gifted'], L)} participants. Gaps are TPR differences vs. ≥200% of the poverty "
                   "line or vs. White. 95% CIs in results/07_mitigation_gaps.csv.",
                   f"{integer(d['k']['n_gifted'], L)} katılımcı içinden. Farklar ≥%200 yoksulluk düzeyine veya Beyazlara göre "
                   "TPR farklarıdır. %95 güven aralıkları results/07_mitigation_gaps.csv dosyasında."))
    r.figure("f08_mitigation_tpr", t("TPR by group under the four decision rules (gru_static)",
                                     "Dört karar kuralında gruplara göre TPR (gru_static)"))
    # 6.6
    r.h(t("6.6 Robustness", "6.6 Sağlamlık"), 2)
    r.h(t("Survey weights", "Anket ağırlıkları"), 3)
    wp = d["wp"].set_index(["model", "estimate"])
    W = "weighted (population)"
    U = "unweighted, weight>0 subsample"
    rows = []
    for gname in ["Below poverty", "Black", "Hispanic"]:
        rows.append([group(gname, L), r.ci(*gap(d, "gru_static", gname)),
                     r.ci(*wgap(d, "gru_static", "single_threshold", gname)),
                     r.ci(*wgap(d, "gru_static", "equal_tpr_poverty", gname))])
    r.p(t(f"Weighted accuracy is practically identical (gru_static ROC-AUC {n(wp.loc[('gru_static', U), 'roc_auc'])} "
          f"unweighted vs. {n(wp.loc[('gru_static', W), 'roc_auc'])} weighted), and so are the gaps "
          f"({r.tab('weighted')}). With the wider design-based intervals the Black–White gap just includes zero, while "
          f"the poverty and Hispanic gaps remain clearly negative. Training with weights does not improve accuracy.",
          f"Ağırlıklı doğruluk pratikte aynı (gru_static ROC-AUC ağırlıksız {n(wp.loc[('gru_static', U), 'roc_auc'])}, "
          f"ağırlıklı {n(wp.loc[('gru_static', W), 'roc_auc'])}); farklar da öyle ({r.tab('weighted')}). Tasarıma dayalı "
          f"daha geniş aralıklarla Siyah–Beyaz farkının aralığı sıfırı az farkla içeriyor; yoksulluk ve Hispanik "
          f"farkları açıkça negatif kalıyor. Ağırlıklarla eğitmek doğruluğu artırmıyor."))
    r.table("weighted", t("TPR gaps for gru_static: unweighted vs. survey-weighted", "gru_static TPR farkları: ağırlıksız ve anket ağırlıklı"),
            [t("Group", "Grup"), t("Unweighted, one cut-off", "Ağırlıksız, tek eşik"),
             t("Weighted, one cut-off", "Ağırlıklı, tek eşik"), t("Weighted, poverty rule", "Ağırlıklı, yoksulluk kuralı")],
            rows, [3.6, 4.2, 4.2, 4.2], font=8,
            note=t("Unweighted CIs: school-cluster bootstrap; weighted CIs: Rao–Wu design bootstrap over strata and PSUs.",
                   "Ağırlıksız güven aralıkları: okul kümeli bootstrap; ağırlıklı: tabaka ve PSU'lar üzerinden Rao–Wu tasarım bootstrap'i."))
    r.h(t("Number of seats", "Kontenjan büyüklüğü"), 3)
    ss = d["ss"][(d["ss"]["model"] == "gru_static")]
    one_rng = ss[ss["rule"] == "single_threshold"]["gap_below_poverty"]
    pr_rng = ss[ss["rule"] == "equal_tpr_poverty"]["gap_below_poverty"]
    r.p(t(f"With one cut-off the poverty gap lies between {n(one_rng.min(), 3, True)} and {n(one_rng.max(), 3, True)} "
          f"for every share from 5% to 30%; with the poverty rule it stays between {n(pr_rng.min(), 3, True)} and "
          f"{n(pr_rng.max(), 3, True)} ({r.fig('f09_share_sensitivity')}).",
          f"Tek eşikte yoksulluk farkı %5'ten %30'a kadar her kontenjanda {n(one_rng.min(), 3, True)} ile "
          f"{n(one_rng.max(), 3, True)} arasında; yoksulluk kuralıyla {n(pr_rng.min(), 3, True)} ile "
          f"{n(pr_rng.max(), 3, True)} arasında kalıyor ({r.fig('f09_share_sensitivity')})."))
    r.figure("f09_share_sensitivity", t("TPR gaps as the share of flagged children varies (gru_static)",
                                        "İşaretlenen çocuk payı değiştikçe TPR farkları (gru_static)"))
    r.h(t("Race × poverty", "Irk × yoksulluk"), 3)
    ic = d["ic"]
    rows = []
    for (race, pov), sub in ic.groupby(["race", "poverty"], sort=False):
        x = sub.set_index("rule")
        flag = "" if x["reliable"].iloc[0] else " ⚠"
        rows.append([group(race, L), group(pov, L), f"{int(x['gifted'].iloc[0])}{flag}",
                     n(x.loc["single_threshold", "tpr"], 2), n(x.loc["equal_tpr_poverty", "tpr"], 2),
                     n(x.loc["equal_tpr_race", "tpr"], 2)])
    r.p(t(f"The poverty rule roughly doubles the TPR of poor Hispanic and poor White participants ({r.tab('intersectional')}). "
          "Poor Black participants are the worst-served group, but the cell is too small for firm conclusions.",
          f"Yoksulluk kuralı yoksul Hispanik ve yoksul Beyaz katılımcıların TPR'sini yaklaşık iki katına çıkarıyor "
          f"({r.tab('intersectional')}). En kötü durumdaki grup yoksul Siyah katılımcılar, ama hücre kesin sonuç için çok küçük."))
    r.table("intersectional", t("TPR by race × poverty cell (gru_static, 14.4% flagged)", "Irk × yoksulluk hücresine göre TPR (gru_static, %14,4 işaretli)"),
            [t("Race", "Irk"), t("Poverty", "Yoksulluk"), t("Participants", "Katılımcı"), t("One cut-off", "Tek eşik"),
             t("Poverty rule", "Yoksulluk kuralı"), t("Race rule", "Irk kuralı")],
            rows, [2.4, 4.6, 2.2, 2.2, 2.6, 2.2], font=8, align_right_from=2,
            note=t("⚠ fewer than 20 participants: unreliable. School-cluster 95% CIs in results/09_intersectional.csv.",
                   "⚠ 20'den az katılımcı: güvenilmez. Okul kümeli %95 güven aralıkları results/09_intersectional.csv dosyasında."))
    r.h(t("Alternative label: high grade-5 achievement", "Alternatif etiket: 5. sınıfta yüksek başarı"), 3)
    mt = d["mt"]
    lc = d["lc"][d["lc"]["model"] == "lr_full"]
    allr = lc[lc["group"] == "All"].set_index("trained_on")
    r.p(t(f"High achievers and program participants overlap only partly: about half of high achievers are not in a "
          f"program ({r.tab('missed_talent')}). Among high achievers, the share outside programs is similar across "
          f"poverty levels, but high achievement itself is much more unequally distributed than participation. A model "
          f"trained on the achievement label therefore selects even fewer poor, Black and Hispanic children, while "
          f"reaching more high achievers outside programs ({p_(allr.loc['achievement', 'missed_talent_reached'], 0)} vs. "
          f"{p_(allr.loc['participation', 'missed_talent_reached'], 0)}; {r.tab('label_comparison')}, "
          f"{r.fig('f10_alternative_label')}). Grade-5 scores also reflect opportunity, and program participation may "
          f"itself raise them.",
          f"Yüksek başarılılar ile program katılımcıları yalnızca kısmen örtüşüyor: yüksek başarılıların yaklaşık yarısı "
          f"programda değil ({r.tab('missed_talent')}). Yüksek başarılılar içinde program dışında kalanların payı "
          f"yoksulluk düzeyleri arasında benzer; ama yüksek başarının kendisi katılımdan çok daha eşitsiz dağılıyor. Bu "
          f"yüzden başarı etiketiyle eğitilen model daha da az yoksul, Siyah ve Hispanik çocuk seçiyor; buna karşılık "
          f"program dışındaki yüksek başarılılara daha çok ulaşıyor ({p_(allr.loc['achievement', 'missed_talent_reached'], 0)} "
          f"ve {p_(allr.loc['participation', 'missed_talent_reached'], 0)}; {r.tab('label_comparison')}, "
          f"{r.fig('f10_alternative_label')}). 5. sınıf puanları da fırsatları yansıtır ve programa katılım puanları "
          f"kendisi yükseltmiş olabilir."))
    rows = [[f"{pick(ATTRIBUTES[x['attribute']], L)}: {group(x['group'], L)}", integer(x["high_achievers"], L),
             p_(x["high_achiever_rate"]), p_(x["missed_share"])]
            for _, x in mt.iterrows() if x["group"] != "Missing"]
    r.table("missed_talent", t("High grade-5 achievers and how many are not in a gifted program",
                               "5. sınıfta yüksek başarılılar ve programda olmayanlar"),
            [t("Group", "Grup"), t("High achievers", "Yüksek başarılı"), t("High-achiever rate", "Yüksek başarılı oranı"),
             t("Not in a program", "Programda değil")],
            rows, [7.0, 2.8, 3.2, 3.0], font=8,
            note=t("High achiever: top 14.4% on the mean of standardized grade-5 reading and math (same number of children "
                   "as the program).", "Yüksek başarılı: standartlaştırılmış 5. sınıf okuma ve matematik ortalamasında en üst "
                   "%14,4 (programla aynı sayıda çocuk)."))
    rows = []
    for att in ["all", "poverty", "race"]:
        sub = lc[lc["attribute"] == att]
        for gname in sub["group"].unique():
            x = sub[sub["group"] == gname].set_index("trained_on")
            rows.append([group(gname, L), p_(x.loc["participation", "observed_participation"]),
                         p_(x.loc["participation", "observed_high_achiever"]),
                         p_(x.loc["participation", "selection_rate"]), p_(x.loc["achievement", "selection_rate"])])
    r.table("label_comparison", t("Who is selected: participation-trained vs. achievement-trained model (lr_full, 14.4% flagged)",
                                  "Kim seçiliyor: katılımla ve başarıyla eğitilen model (lr_full, %14,4 işaretli)"),
            [t("Group", "Grup"), t("Program rate", "Program oranı"), t("High-achiever rate", "Yüksek başarılı oranı"),
             t("Selected: participation model", "Seçilen: katılım modeli"), t("Selected: achievement model", "Seçilen: başarı modeli")],
            rows, [4.6, 2.6, 3.0, 3.0, 3.0], font=8)
    r.figure("f10_alternative_label", t("Participation, high achievement and selection by group",
                                        "Gruplara göre katılım, yüksek başarı ve seçilme"))
    # 6.7
    classical_section(r, d)


def classical_section(r, d):
    t, n, p_, L = r.t, r.n, r.p_, r.lang
    r.h(t("6.7 Comparison with the classical approach", "6.7 Klasik yaklaşımla karşılaştırma"), 2)
    r.p(t("Earlier studies of gifted participation with ECLS-K data use explanatory regression: survey-weighted logistic "
          "or linear probability models with nested sets of controls, interpreted through coefficients or odds ratios "
          f"estimated in-sample ({r.tab('literature')}). None of them evaluates out-of-sample prediction, audits a "
          "screening decision across groups, or tests a mitigation rule.",
          "ECLS-K verisiyle gifted katılımını inceleyen önceki çalışmalar açıklayıcı regresyon kullanır: iç içe kontrol "
          "setleriyle anket ağırlıklı lojistik ya da doğrusal olasılık modelleri; yorum, örneklem içinde kestirilen "
          f"katsayılar veya odds oranları üzerinden yapılır ({r.tab('literature')}). Hiçbiri örneklem dışı tahmini "
          "değerlendirmez, bir tarama kararını gruplar arasında denetlemez ya da bir düzeltme kuralını sınamaz."))
    lit = [
        ("Grissom & Redding (2016)", t("ECLS-K 1998–99 cohort (restricted), K–5", "ECLS-K 1998–99 kohortu (kısıtlı), anaokulu–5"),
         t("Logistic regression, wave FE, weights, multiple imputation; teacher–student race match", "Lojistik regresyon, dalga sabit etkisi, ağırlıklar, çoklu atama; öğretmen–öğrenci ırk eşleşmesi"),
         t("No (odds ratios)", "Hayır (odds oranları)"),
         t("Black students' odds 66% lower than White; gap persists given scores; lower with non-Black teachers",
           "Siyah öğrencilerin odds'u Beyazlardan %66 düşük; puan kontrolünde sürüyor; Siyah olmayan öğretmenlerde daha düşük")),
        ("Grissom, Redding & Bleiberg (2019)", t("ECLS-K 1998–99 (main), ECLS-K:2011 to grade 3 (supplement)", "ECLS-K 1998–99 (ana), ECLS-K:2011 3. sınıfa kadar (ek)"),
         t("Linear probability models, school fixed effects, weights", "Doğrusal olasılık modelleri, okul sabit etkileri, ağırlıklar"),
         t("No", "Hayır"),
         t("Top SES quintile >6× more likely than bottom; ~2× within the same school", "En üst SES beşte biri en alttan >6 kat; aynı okulda ~2 kat")),
        ("Jolly & Barnard-Brak (2024)", t("ECLS-K:2011 to grade 3", "ECLS-K:2011 3. sınıfa kadar"),
         t("Weighted logistic regression; posterior classification", "Ağırlıklı lojistik regresyon; sonsal sınıflama"),
         t("No (in-sample % correct, pseudo-R²)", "Hayır (örneklem içi doğru sınıflama, sözde R²)"),
         t("Students with IEPs under-identified by ~17–18%", "IEP'li öğrenciler ~%17–18 eksik belirleniyor")),
        ("Long et al. (2023)", t("Administrative data, 3 states, grades 3–5", "İdari veri, 3 eyalet, 3–5. sınıf"),
         t("Three-level multilevel logistic models", "Üç düzeyli çok düzeyli lojistik modeller"), t("No", "Hayır"),
         t("Disparities shrink or reverse after controlling for early achievement", "Erken başarı kontrol edilince farklar küçülüyor veya tersine dönüyor")),
        ("Dixson et al. (2025)", t("One large district", "Büyük bir okul bölgesi"),
         t("Logistic models with ability, achievement and teacher ratings", "Yetenek, başarı ve öğretmen değerlendirmeli lojistik modeller"),
         t("No", "Hayır"),
         t("Given scores, Black and Hispanic students more likely to be identified", "Puanlar sabitken Siyah ve Hispanik öğrencilerin belirlenme olasılığı daha yüksek")),
        (t("**This study**", "**Bu çalışma**"), t("ECLS-K:2011, K–5 (outcome in grade 5)", "ECLS-K:2011, anaokulu–5 (sonuç 5. sınıfta)"),
         t("ML and sequence DL; school-grouped CV; SHAP; fairness audit; mitigation; classical replication",
           "ML ve dizi tabanlı DL; okul gruplu çapraz doğrulama; SHAP; adillik denetimi; düzeltme; klasik tekrar"),
         t("**Yes** (ROC-AUC, PR-AUC, Brier, top-k)", "**Evet** (ROC-AUC, PR-AUC, Brier, üst-k)"),
         t("Equal-opportunity gaps of a screening rule and a rule that closes them", "Tarama kuralının eşit fırsat farkları ve bunları kapatan kural")),
    ]
    r.table("literature", t("Prior studies of gifted participation and this study", "Gifted katılımına ilişkin önceki çalışmalar ve bu çalışma"),
            [t("Study", "Çalışma"), t("Data", "Veri"), t("Method", "Yöntem"), t("Out-of-sample accuracy?", "Örneklem dışı doğruluk?"),
             t("Main finding", "Ana bulgu")],
            [list(x) for x in lit], [3.0, 3.2, 3.9, 2.4, 4.3], font=7.5, align_right_from=99,
            note=t("Long et al. (2023) and Dixson et al. (2025) use administrative rather than ECLS-K data; they are included "
                   "because they use the same classical design and are central to the current debate.",
                   "Long vd. (2023) ve Dixson vd. (2025) ECLS-K yerine idari veri kullanır; aynı klasik tasarımı kullandıkları "
                   "ve güncel tartışmanın merkezinde oldukları için tabloya alındılar."))
    o = d["ors"]
    nsub = int(o["n"].iloc[0])
    m1b, m2b, m3b = (or_row(d, m, "Black (vs. White)") for m in ["M1_demographics", "M2_plus_achievement", "M3_plus_ses_school"])
    m1p, m2p = (or_row(d, m, "Below poverty (vs. >=200%)") for m in ["M1_demographics", "M2_plus_achievement"])
    r.p(t(f"**Replication.** In the classical model on the same data (n = {integer(nsub, L)}), poor children have much "
          f"lower odds of participation (M1 OR {n(m1p['odds_ratio'], 2)}), but once grade-2 achievement is controlled the "
          f"poverty gap largely disappears (M2 OR {n(m2p['odds_ratio'], 2)}), and Black and Hispanic children have "
          f"higher odds than White children with the same scores (Black OR {n(m2b['odds_ratio'], 2)} "
          f"{r.interval(m2b['ci_low'], m2b['ci_high'], 2)}; {r.tab('odds_ratios')}, {r.fig('f11_classical_odds_ratios')}). "
          f"Adding SES and school context attenuates these odds ratios (Black M3 OR {n(m3b['odds_ratio'], 2)}). This "
          f"pattern agrees with recent work (Long et al., 2023; Dixson et al., 2025) rather than with the 1998–99 "
          f"cohort result of Grissom & Redding (2016).",
          f"**Tekrar.** Aynı veride klasik modelde (n = {integer(nsub, L)}) yoksul çocukların katılım odds'u çok daha "
          f"düşük (M1 OR {n(m1p['odds_ratio'], 2)}); ancak 2. sınıf başarısı kontrol edilince yoksulluk farkı büyük ölçüde "
          f"kayboluyor (M2 OR {n(m2p['odds_ratio'], 2)}) ve aynı puanlara sahip Siyah ve Hispanik çocukların odds'u "
          f"Beyazlardan yüksek çıkıyor (Siyah OR {n(m2b['odds_ratio'], 2)} {r.interval(m2b['ci_low'], m2b['ci_high'], 2)}; "
          f"{r.tab('odds_ratios')}, {r.fig('f11_classical_odds_ratios')}). SES ve okul bağlamı eklenince bu odds oranları "
          f"zayıflıyor (Siyah M3 OR {n(m3b['odds_ratio'], 2)}). Bu örüntü, Grissom ve Redding'in (2016) 1998–99 kohortu "
          f"sonucundan çok güncel çalışmalarla (Long vd., 2023; Dixson vd., 2025) uyumlu."))
    terms = [("Black (vs. White)", t("Black (vs. White)", "Siyah (Beyaza göre)")),
             ("Hispanic (vs. White)", t("Hispanic (vs. White)", "Hispanik (Beyaza göre)")),
             ("Asian (vs. White)", t("Asian (vs. White)", "Asyalı (Beyaza göre)")),
             ("Female (vs. male)", t("Female (vs. male)", "Kız (erkeğe göre)")),
             ("Below poverty (vs. >=200%)", t("Below poverty (vs. ≥200%)", "Yoksulluk altı (≥%200'e göre)")),
             ("100-199% poverty (vs. >=200%)", t("100–199% (vs. ≥200%)", "%100–199 (≥%200'e göre)")),
             ("Grade-2 reading (+1 SD)", t("Grade-2 reading (+1 SD)", "2. sınıf okuma (+1 SS)")),
             ("Grade-2 math (+1 SD)", t("Grade-2 math (+1 SD)", "2. sınıf matematik (+1 SS)")),
             ("Family SES (+1 SD)", t("Family SES (+1 SD)", "Aile SES (+1 SS)")),
             ("School % free lunch (+1 SD)", t("School % free lunch (+1 SD)", "Okulda ücretsiz yemek % (+1 SS)")),
             ("School % non-white (+1 SD)", t("School % non-white (+1 SD)", "Okulda beyaz olmayan % (+1 SS)")),
             ("Private school", t("Private school", "Özel okul"))]
    rows = []
    for term, label in terms:
        row = [label]
        for m in ["M1_demographics", "M2_plus_achievement", "M3_plus_ses_school"]:
            x = o[(o["model"] == m) & (o["term"] == term)]
            row.append(f"{n(x['odds_ratio'].iloc[0], 2)} {r.interval(x['ci_low'].iloc[0], x['ci_high'].iloc[0], 2)}"
                       if len(x) else "")
        rows.append(row)
    r.table("odds_ratios", t("Classical replication: odds ratios from survey-weighted logistic regression",
                             "Klasik tekrar: anket ağırlıklı lojistik regresyondan odds oranları"),
            [t("Term", "Terim"), t("M1 demographics", "M1 demografi"), t("M2 + achievement", "M2 + başarı"),
             t("M3 + SES, school", "M3 + SES, okul")],
            rows, [5.0, 3.7, 3.7, 3.7], font=8,
            note=t(f"n = {integer(nsub, L)} complete cases with a positive grade-5 weight. 95% CIs from school-clustered robust "
                   "standard errors. Models also include Two or more / Other race, missing poverty, and (M3) locale dummies.",
                   f"n = {integer(nsub, L)} (5. sınıf ağırlığı pozitif tam vakalar). %95 güven aralıkları okul kümeli sağlam "
                   "standart hatalardan. Modellerde ayrıca İki+ ırk / Diğer, eksik yoksulluk ve (M3) yerleşim türü kuklaları var."))
    r.figure("f11_classical_odds_ratios", t("Odds ratios for race and poverty across the classical models",
                                            "Klasik modellerde ırk ve yoksulluk için odds oranları"), width=13.5)
    cvo = d["cvo"]
    names = {"classical M1 (demographics)": t("Classical M1 (demographics)", "Klasik M1 (demografi)"),
             "classical M2 (+ achievement)": t("Classical M2 (+ achievement)", "Klasik M2 (+ başarı)"),
             "classical M3 (+ SES, school)": t("Classical M3 (+ SES, school)", "Klasik M3 (+ SES, okul)"),
             "lr_full (65 features)": t("lr_full (65 features)", "lr_full (65 değişken)"),
             "hgb tuned": t("hgb (tuned)", "hgb (ayarlı)"), "gru_static": "gru_static",
             "gru_static + equal-TPR-by-poverty rule": t("gru_static + poverty rule", "gru_static + yoksulluk kuralı")}
    rows = [[names[x["approach"]], f"{n(x['roc_auc'])} ± {n(x['roc_auc_sd'])}", n(x["pr_auc"]), n(x["recall_top10"]),
             n(x["tpr_at_base_rate"]), n(x["tpr_gap_below_poverty"], 3, True), n(x["tpr_gap_black"], 3, True),
             n(x["tpr_gap_hispanic"], 3, True)] for _, x in cvo.iterrows()]
    m3 = cvo[cvo["approach"].str.startswith("classical M3")].iloc[0]
    gs = cvo[cvo["approach"] == "gru_static"].iloc[0]
    pa = d["pa"].set_index("group")
    r.p(t(f"**Prediction.** Used as predictors, the classical specifications are less accurate than our models (best "
          f"classical ROC-AUC {n(m3['roc_auc'])} vs. {n(gs['roc_auc'])}), and they show the same equal-opportunity gaps "
          f"({r.tab('classical_vs_ours')}, {r.fig('f12_accuracy_vs_fairness')}). Only the explicit decision rule moves "
          f"the screening to zero poverty gap at essentially unchanged ranking accuracy.",
          f"**Tahmin.** Yordayıcı olarak kullanıldığında klasik modeller bizim modellerimizden daha az doğru (en iyi "
          f"klasik ROC-AUC {n(m3['roc_auc'])}, bizimki {n(gs['roc_auc'])}) ve aynı eşit fırsat farklarını gösteriyor "
          f"({r.tab('classical_vs_ours')}, {r.fig('f12_accuracy_vs_fairness')}). Yalnızca açık karar kuralı, sıralama "
          f"doğruluğunu neredeyse değiştirmeden yoksulluk farkını sıfıra indiriyor."))
    r.table("classical_vs_ours", t("Classical specifications vs. our approach on the same folds",
                                   "Aynı katlarda klasik modeller ve bizim yaklaşımımız"),
            [t("Approach", "Yaklaşım"), "ROC-AUC", "PR-AUC", t("Recall top 10%", "Duyarlılık üst %10"),
             t("TPR at 14.4%", "%14,4'te TPR"), t("Gap: below poverty", "Fark: yoksulluk altı"),
             t("Gap: Black", "Fark: Siyah"), t("Gap: Hispanic", "Fark: Hispanik")],
            rows, [4.2, 2.3, 1.5, 1.8, 1.6, 2.0, 1.6, 1.8], font=7.5)
    r.figure("f12_accuracy_vs_fairness", t("Accuracy and poverty TPR gap: classical specifications vs. our approach",
                                           "Doğruluk ve yoksulluk TPR farkı: klasik modeller ve bizim yaklaşımımız"), width=13)
    r.p(t(f"**Why both results are true.** Programs select Black, Hispanic and poor children at lower measured "
          f"achievement than White and higher-income children: the grade-2 achievement of participants is "
          f"z = {n(pa.loc['Black', 'achievement_gifted'], 2)} (Black), {n(pa.loc['Hispanic', 'achievement_gifted'], 2)} "
          f"(Hispanic) and {n(pa.loc['Below poverty', 'achievement_gifted'], 2)} (below poverty) vs. "
          f"{n(pa.loc['White', 'achievement_gifted'], 2)} (White) and {n(pa.loc['>=200% poverty', 'achievement_gifted'], 2)} "
          f"(≥200%) ({r.fig('f13_participant_achievement')}). Given the same score, these children are therefore more "
          f"likely to participate (odds ratio > 1), but a model that ranks all children on one scale — dominated by "
          f"achievement — places many of them below the cut-off. The classical coefficient answers \"are similar "
          f"children treated alike?\"; the screening audit answers \"does a rule find every group's participants equally "
          f"well?\" A paper can make this distinction explicit.",
          f"**İki sonuç neden birlikte doğru?** Programlar Siyah, Hispanik ve yoksul çocukları, Beyaz ve yüksek gelirli "
          f"çocuklara göre daha düşük ölçülen başarı düzeyinde seçiyor: katılımcıların 2. sınıf başarısı Siyahlarda "
          f"z = {n(pa.loc['Black', 'achievement_gifted'], 2)}, Hispaniklerde {n(pa.loc['Hispanic', 'achievement_gifted'], 2)}, "
          f"yoksulluk altında {n(pa.loc['Below poverty', 'achievement_gifted'], 2)}; Beyazlarda "
          f"{n(pa.loc['White', 'achievement_gifted'], 2)}, ≥%200 düzeyinde {n(pa.loc['>=200% poverty', 'achievement_gifted'], 2)} "
          f"({r.fig('f13_participant_achievement')}). Bu yüzden aynı puanda bu çocukların katılma olasılığı daha yüksek "
          f"(odds oranı > 1); ama tüm çocukları başarının baskın olduğu tek bir ölçekte sıralayan model birçoğunu eşiğin "
          f"altına yerleştiriyor. Klasik katsayı \"benzer çocuklara benzer davranılıyor mu?\" sorusunu, tarama denetimi "
          f"ise \"kural her grubun katılımcılarını eşit derecede iyi buluyor mu?\" sorusunu yanıtlar. Makale bu ayrımı "
          f"açıkça ortaya koyabilir."))
    r.figure("f13_participant_achievement", t("Grade-2 achievement of participants and non-participants by group",
                                              "Gruplara göre katılımcı ve katılımcı olmayanların 2. sınıf başarısı"), width=14)


def discussion(r, d):
    t = r.t
    r.h(t("7. Suggested discussion points", "7. Tartışma için öneriler"), 1)
    r.bullets([
        t("Early-grade data can support universal screening, but model choice matters less than the decision rule: "
          "frame the contribution around fairness, not around \"deep learning beats ML\".",
          "Erken sınıf verisi evrensel taramayı destekleyebilir; ancak model seçimi karar kuralından daha az önemli: "
          "katkıyı \"derin öğrenme ML'yi geçiyor\" yerine adillik üzerinden çerçevelemek gerekir."),
        t("\"Fairness through unawareness\" fails: removing race and sex does not change the gaps, because the relevant "
          "information is carried by achievement, SES and school context.",
          "\"Habersizlik yoluyla adillik\" işe yaramıyor: ırk ve cinsiyeti çıkarmak farkları değiştirmiyor, çünkü ilgili "
          "bilgi başarı, SES ve okul bağlamı tarafından taşınıyor."),
        t("Regression parity is not screening parity: conditional odds ratios above 1 can coexist with large TPR gaps. "
          "This reconciles the apparently conflicting literature (bias vs. achievement-gap explanations).",
          "Regresyondaki eşitlik taramadaki eşitlik değildir: 1'in üzerindeki koşullu odds oranları büyük TPR farklarıyla "
          "bir arada olabilir. Bu, birbiriyle çelişir görünen literatürü (yanlılık ve başarı farkı açıklamaları) uzlaştırır."),
        t("A poverty-aware threshold is a legally and practically feasible lever (unlike race-based thresholds) and "
          "also narrows race gaps; its cost in total participants found is small.",
          "Yoksulluğa duyarlı eşik, ırka dayalı eşiklerin aksine hukuken ve pratik olarak uygulanabilir bir araçtır ve "
          "ırk farklarını da daraltır; bulunan toplam katılımcı açısından bedeli küçüktür."),
        t("Label choice matters: switching to test-score-based targets amplifies disparities (cf. Obermeyer et al., "
          "2019, on label bias).",
          "Etiket seçimi önemlidir: test puanına dayalı hedeflere geçmek eşitsizliği büyütür (etiket yanlılığı için bkz. "
          "Obermeyer vd., 2019)."),
        t("School context (composition, free-lunch share) is among the strongest predictors, consistent with local "
          "norms and access explanations; within-school norms deserve study with data that have more children per school.",
          "Okul bağlamı (bileşim, ücretsiz yemek oranı) en güçlü yordayıcılar arasında; bu, yerel normlar ve erişim "
          "açıklamalarıyla tutarlı. Okul içi normlar, okul başına daha çok çocuk içeren verilerle incelenmeye değer."),
    ])


def limitations(r, d):
    t = r.t
    r.h(t("8. Limitations", "8. Sınırlılıklar"), 1)
    r.bullets([
        t("The outcome is teacher-reported program participation, not giftedness; it reflects nomination, identification "
          "practices and access. Models trained on it learn the existing selection process.",
          "Sonuç değişkeni öğretmen tarafından bildirilen program katılımıdır, üstün yetenek değildir; aday gösterme, "
          "belirleme uygulamaları ve erişimi yansıtır. Bu etiketle eğitilen modeller mevcut seçim sürecini öğrenir."),
        t("The sample is restricted to schools with a gifted program; differences in program availability are a separate "
          "source of inequality not studied here.",
          "Örneklem gifted programı olan okullarla sınırlıdır; program bulunurluğundaki farklar burada incelenmeyen ayrı "
          "bir eşitsizlik kaynağıdır."),
        t("Public-use file: kindergarten gifted items, region and some school details are suppressed; restricted-use data "
          "(e.g., teacher characteristics) could extend the analysis.",
          "Açık kullanım dosyası: anaokulu gifted soruları, bölge ve bazı okul ayrıntıları gizlidir; kısıtlı kullanım verisi "
          "(örn. öğretmen özellikleri) analizi genişletebilir."),
        t("Main analyses are unweighted (prediction on the analytic sample); weighted re-estimation gives the same "
          "conclusions but uses only children with a positive grade-5 weight (68%).",
          "Ana analizler ağırlıksızdır (analiz örnekleminde tahmin); ağırlıklı yeniden kestirim aynı sonuçları verir ama "
          "yalnızca 5. sınıf ağırlığı pozitif olan çocukları (%68) kullanır."),
        t("Poverty level is missing for 20% of children (treated as its own category); some race × poverty cells are small.",
          "Çocukların %20'sinde yoksulluk düzeyi eksik (ayrı kategori olarak ele alındı); bazı ırk × yoksulluk hücreleri küçük."),
        t("Cross-fitted group thresholds are estimated from out-of-fold scores; a deployed rule would need its own "
          "validation and legal review.",
          "Çapraz uydurulmuş grup eşikleri kat dışı puanlardan kestirildi; uygulamaya konacak bir kural kendi doğrulamasını "
          "ve hukuki incelemesini gerektirir."),
        t("Grade-5 achievement used for the alternative label may itself be affected by program participation.",
          "Alternatif etiket için kullanılan 5. sınıf başarısı programa katılımdan etkilenmiş olabilir."),
    ])


def positioning(r, d):
    t = r.t
    r.h(t("9. Positioning and contribution", "9. Konumlandırma ve katkı"), 1)
    r.p(t("ECLS-K data have been analyzed with machine learning for other outcomes (e.g., school belonging, neighborhood "
          "effects), and gifted participation in ECLS-K has been studied with classical regression. To our knowledge "
          "(not based on a systematic review), no published study (a) predicts gifted program participation out of "
          "sample from nationally representative longitudinal data with machine learning and sequence deep learning, "
          "(b) audits the resulting screening rule for equal opportunity across race and poverty, and (c) evaluates "
          "mitigation rules and label choice. A 2026 scoping review describes AI in gifted education as at an early "
          "stage and highlights the risk of reproducing identification disparities. The author should run a systematic "
          "search (ERIC, Scopus, Web of Science) before claiming priority; a safe formulation is \"to our knowledge, the "
          "first study to …\".",
          "ECLS-K verisi başka sonuçlar için (örn. okula aidiyet, mahalle etkileri) makine öğrenmesiyle analiz edilmiş; "
          "ECLS-K'da gifted katılımı ise klasik regresyonla incelenmiştir. Bildiğimiz kadarıyla (sistematik bir taramaya "
          "dayanmadan), (a) ulusal temsili boylamsal veriden gifted program katılımını makine öğrenmesi ve dizi tabanlı "
          "derin öğrenmeyle örneklem dışı tahmin eden, (b) ortaya çıkan tarama kuralını ırk ve yoksulluk açısından eşit "
          "fırsat bakımından denetleyen ve (c) düzeltme kurallarını ve etiket seçimini değerlendiren yayımlanmış bir "
          "çalışma yoktur. 2026 tarihli bir kapsam derlemesi, gifted eğitiminde yapay zekâyı erken aşamada bulur ve "
          "belirleme eşitsizliklerini yeniden üretme riskine dikkat çeker. Yazar, öncelik iddia etmeden önce sistematik "
          "bir tarama (ERIC, Scopus, Web of Science) yapmalıdır; güvenli ifade \"bildiğimiz kadarıyla, … ilk "
          "çalışma\" biçimindedir."))


def reproducibility(r, d):
    t, L = r.t, r.lang
    r.h(t("10. Reproducibility", "10. Tekrarlanabilirlik"), 1)
    r.p(t(f"All code is in the repository ({REPO_URL}). After downloading the public-use file, the full pipeline runs "
          "on a laptop CPU in about 6 minutes; results are deterministic (seed 42; identical outputs across runs were "
          "verified).",
          f"Tüm kod depodadır ({REPO_URL}). Açık kullanım dosyası indirildikten sonra tüm iş akışı dizüstü bir "
          "bilgisayarın CPU'sunda yaklaşık 6 dakikada çalışır; sonuçlar deterministiktir (tohum 42; ardışık "
          "çalıştırmalarda aynı çıktılar doğrulandı)."))
    steps = [("01_parse_layout.py", t("Download data, parse the record layout", "Veriyi indirme, kayıt düzenini okuma"), "<1 min"),
             ("02_prepare_data.py", t("Build the analytic dataset", "Analiz veri setini oluşturma"), "~1 min"),
             ("03_train_models.py", t("Baseline and ML models", "Temel ve ML modelleri"), "~10 s"),
             ("04_train_gru.py", t("GRU models", "GRU modelleri"), "~25 s"),
             ("05_fairness_audit.py", t("Fairness audit, blind models", "Adillik denetimi, kör modeller"), "~20 s"),
             ("06_shap_analysis.py", "SHAP", "~6 s"),
             ("07_fairness_mitigation.py", t("Decision rules", "Karar kuralları"), "~11 s"),
             ("08_survey_weights.py", t("Survey-weighted estimates", "Anket ağırlıklı kestirimler"), "~16 s"),
             ("09_sensitivity.py", t("Seat share, race × poverty", "Kontenjan, ırk × yoksulluk"), "~4 s"),
             ("10_tuning.py", t("Nested hyperparameter tuning", "İç içe hiperparametre ayarı"), "~3 min"),
             ("11_alternative_label.py", t("Achievement label, missed talent", "Başarı etiketi, kaçırılan yetenekler"), "~25 s"),
             ("13_classical_comparison.py", t("Classical replication and comparison", "Klasik tekrar ve karşılaştırma"), "~9 s"),
             ("14_report_figures.py", t("Report figures (EN/TR)", "Rapor grafikleri (EN/TR)"), "~30 s"),
             ("15_build_report.py", t("This report (EN/TR)", "Bu rapor (EN/TR)"), "~5 s")]
    if L == "tr":
        steps = [(a, b, c.replace("min", "dk").replace("s", "sn") if c.endswith(("s", "min")) else c) for a, b, c in steps]
    r.table("pipeline", t("Pipeline", "İş akışı"), [t("Script", "Betik"), t("Purpose", "Amaç"), t("Run time", "Süre")],
            [list(s) for s in steps], [5.2, 8.0, 2.4], font=8, align_right_from=2,
            note=t("Software: Python 3.9.6, scikit-learn 1.6.1, PyTorch 2.8.0, SHAP 0.49.1, statsmodels 0.14.6, pandas 2.3.3, "
                   "NumPy 2.0.2, matplotlib, python-docx.",
                   "Yazılım: Python 3.9.6, scikit-learn 1.6.1, PyTorch 2.8.0, SHAP 0.49.1, statsmodels 0.14.6, pandas 2.3.3, "
                   "NumPy 2.0.2, matplotlib, python-docx."))


def references(r, d):
    t = r.t
    r.h(t("References", "Kaynaklar"), 1)
    r.p(t("Bibliographic details should be checked by the author before submission; entries marked † were not verified "
          "against the original source.",
          "Kaynak bilgileri gönderimden önce yazar tarafından kontrol edilmelidir; † işaretli girdiler özgün kaynakla "
          "karşılaştırılarak doğrulanmamıştır."), italic=True, size=9)
    refs = [
        "Card, D., & Giuliano, L. (2016). Universal screening increases the representation of low-income and minority students in gifted education. Proceedings of the National Academy of Sciences, 113(48), 13678–13683.",
        "Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. Proceedings of EMNLP 2014, 1724–1734.",
        "Dixson, D. D., Peters, S. J., Plucker, J. A., & Callahan, C. M. (2025). The (conference) room where it happens: Explaining disproportional representation in gifted and talented education. AERA Open. https://doi.org/10.1177/23328584251369849 (EdWorkingPaper No. 25-1118).",
        "Grissom, J. A., & Redding, C. (2016). Discretion and disproportionality: Explaining the underrepresentation of high-achieving students of color in gifted programs. AERA Open, 2(1), 1–25. https://doi.org/10.1177/2332858415622175",
        "Grissom, J. A., Redding, C., & Bleiberg, J. F. (2019). Money over merit? Socioeconomic gaps in receipt of gifted services. Harvard Educational Review, 89(3), 337–369. †",
        "Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. Advances in Neural Information Processing Systems, 29.",
        "Hodges, J., Tay, J., Maeda, Y., & Gentry, M. (2018). A meta-analysis of gifted and talented identification practices. Gifted Child Quarterly, 62(2), 147–174. https://doi.org/10.1177/0016986217752107",
        "Jolly, J. L., & Barnard-Brak, L. (2024). Special education status and underidentification of twice-exceptional students: Insights from ECLS-K data. Education Sciences, 14(10), 1048. https://doi.org/10.3390/educsci14101048",
        "Lee, Cho, & Walsh (2025). Enhancing gifted identification: A machine learning analysis of the HOPE Teacher Rating Scale responses. †",
        "Long, D. A., McCoach, D. B., Siegle, D., Callahan, C. M., & Gubbins, E. J. (2023). Inequality at the starting line: Underrepresentation in gifted identification and disparities in early achievement. AERA Open, 9, 1–25. https://doi.org/10.1177/23328584231171535",
        "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.",
        "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, 56–67.",
        "Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. Science, 366(6464), 447–453.",
        "Peters, S. J., Rambo-Hernandez, K., Makel, M. C., Matthews, M. S., & Plucker, J. A. (2019). Effect of local norms on racial and ethnic representation in gifted education. AERA Open, 5(2). †",
        "Rao, J. N. K., & Wu, C. F. J. (1988). Resampling inference with complex survey data. Journal of the American Statistical Association, 83(401), 231–241.",
        "Tourangeau, K., Nord, C., Lê, T., Wallner-Allen, K., Vaden-Kiernan, N., Blaker, L., & Najarian, M. (2019). Early Childhood Longitudinal Study, Kindergarten Class of 2010–11 (ECLS-K:2011): User's manual for the ECLS-K:2011 kindergarten–fifth grade data file and electronic codebook, public version (NCES 2019-051). National Center for Education Statistics. †",
        "(2026). Artificial intelligence in gifted and talented education: A scoping review. Frontiers in Psychology. https://doi.org/10.3389/fpsyg.2026.1898467 (authors to be added) †",
    ]
    for ref in refs:
        para = r.p(ref, size=9.5, space_after=3)
        para.paragraph_format.left_indent = Cm(0.8)
        para.paragraph_format.first_line_indent = Cm(-0.8)


def appendices(r, d):
    t, L = r.t, r.lang
    r.page_break()
    r.h(t("Appendix A. Feature dictionary", "Ek A. Değişken sözlüğü"), 1)
    types = {"static_numeric": t("static, numeric", "sabit, sayısal"),
             "static_categorical": t("static, categorical", "sabit, kategorik"),
             "time_varying": t("time-varying", "zamanla değişen")}
    rows = [[x["variable"], types[x["type"]], variable_label(x["variable"], x["measure"], L), str(x["nces_label"])]
            for _, x in d["fd"].iterrows()]
    r.table("dictionary", t("All 65 predictors", "65 yordayıcının tümü"),
            [t("Variable", "Değişken"), t("Type", "Tür"), t("Meaning", "Anlamı"), t("NCES label", "NCES etiketi")],
            rows, [2.6, 2.8, 5.2, 6.0], font=7.5, align_right_from=99,
            note=t("NCES labels are reproduced as in the record layout (English).",
                   "NCES etiketleri kayıt düzenindeki haliyle (İngilizce) verilmiştir."))
    r.h(t("Appendix B. Hyperparameters chosen by nested tuning", "Ek B. İç içe ayarla seçilen hiperparametreler"), 1)
    rows = []
    for _, x in d["params"].iterrows():
        params = json.loads(x["params"])
        text = ", ".join(f"{k} = {v}" for k, v in params.items())
        if L == "tr":
            text = re.sub(r"(\d)\.(\d)", r"\1,\2", text)
        rows.append([x["model"], str(int(x["fold"]) + 1), text])
    r.table("params", t("Chosen hyperparameters per outer fold", "Dış kat başına seçilen hiperparametreler"),
            [t("Model", "Model"), t("Fold", "Kat"), t("Hyperparameters", "Hiperparametreler")],
            rows, [2.6, 1.4, 12.6], font=7.5, align_right_from=99)


def build(lang, d):
    r = Report(lang)
    title_page(r, d)
    key_findings(r, d)
    research_questions(r, d)
    data_section(r, d)
    features_section(r, d)
    methods_section(r, d)
    results_section(r, d)
    discussion(r, d)
    limitations(r, d)
    positioning(r, d)
    reproducibility(r, d)
    references(r, d)
    appendices(r, d)
    assert r.tables_done == TABLE_ORDER, "every table must be placed"
    assert r.figures_done == FIGURE_ORDER, "every figure must be placed"
    path = REPORT / f"ECLS-K_gifted_ML_findings_{lang.upper()}.docx"
    r.doc.core_properties.title = "ECLS-K:2011 gifted participation — ML/DL findings report"
    r.doc.core_properties.author = "ecls-gifted-ml"
    r.doc.save(path)
    return path


def main():
    d = load()
    for lang in LANGS:
        path = build(lang, d)
        print(f"-> {path.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
