"""English/Turkish labels and number formatting shared by the report scripts (14, 15)."""

LANGS = ["en", "tr"]
MINUS = "−"

GROUPS = {
    "All": ("All children", "Tüm çocuklar"),
    "White": ("White", "Beyaz"),
    "Black": ("Black", "Siyah"),
    "Hispanic": ("Hispanic", "Hispanik"),
    "Asian": ("Asian", "Asyalı"),
    "Two or more": ("Two or more races", "İki veya daha fazla ırk"),
    "Other": ("Other", "Diğer"),
    ">=200% poverty": (">=200% of poverty line", "Yoksulluk sınırının ≥%200'ü"),
    "100-199% poverty": ("100–199% of poverty line", "Yoksulluk sınırının %100–199'u"),
    "Below poverty": ("Below poverty line", "Yoksulluk sınırının altı"),
    "Missing": ("Missing", "Eksik"),
    "Male": ("Male", "Erkek"),
    "Female": ("Female", "Kız"),
}
SHORT_GROUPS = {  # for crowded figure axes
    ">=200% poverty": (">=200% poverty", "≥%200 yoksulluk"),
    "100-199% poverty": ("100–199% poverty", "%100–199 yoksulluk"),
    "Below poverty": ("Below poverty", "Yoksulluk altı"),
    "Two or more": ("Two or more", "İki+ ırk"),
}
ATTRIBUTES = {"race": ("Race/ethnicity", "Irk/etnisite"), "poverty": ("Poverty level", "Yoksulluk düzeyi"),
              "sex": ("Sex", "Cinsiyet"), "all": ("All", "Tümü")}
STRATEGIES = {
    "single_threshold": ("One cut-off", "Tek eşik"),
    "equal_tpr_poverty": ("Equal TPR by poverty", "Yoksulluğa göre eşit TPR"),
    "equal_tpr_race": ("Equal TPR by race", "Irka göre eşit TPR"),
    "context_norms": ("School-context norms", "Okul bağlamı normları"),
}
MEASURES = {
    "reading_theta": ("Reading score", "Okuma puanı"),
    "math_theta": ("Math score", "Matematik puanı"),
    "science_theta": ("Science score", "Fen puanı"),
    "working_memory": ("Working memory", "Çalışma belleği"),
    "teacher_approaches_to_learning": ("Teacher: approaches to learning", "Öğretmen: öğrenmeye yaklaşım"),
    "teacher_self_control": ("Teacher: self-control", "Öğretmen: öz denetim"),
    "teacher_interpersonal": ("Teacher: interpersonal skills", "Öğretmen: kişilerarası beceriler"),
    "teacher_externalizing": ("Teacher: externalizing problems", "Öğretmen: dışsallaştırma sorunları"),
    "teacher_internalizing": ("Teacher: internalizing problems", "Öğretmen: içselleştirme sorunları"),
    "teacher_attentional_focus": ("Teacher: attentional focus", "Öğretmen: dikkat odağı"),
    "teacher_inhibitory_control": ("Teacher: inhibitory control", "Öğretmen: ketleyici kontrol"),
    "parent_approaches_to_learning": ("Parent: approaches to learning", "Ebeveyn: öğrenmeye yaklaşım"),
    "parent_self_control": ("Parent: self-control", "Ebeveyn: öz denetim"),
    "parent_social_interaction": ("Parent: social interaction", "Ebeveyn: sosyal etkileşim"),
}
WAVES = {"1": ("fall K", "anaokulu güz"), "2": ("spring K", "anaokulu bahar"),
         "4": ("grade 1", "1. sınıf"), "6": ("grade 2", "2. sınıf")}
STATIC = {
    "X1KAGE_R": ("Age at kindergarten entry", "Anaokuluna başlama yaşı"),
    "X12SESL": ("Family SES", "Aile SES"),
    "X2FLCH2_I": ("School % free lunch", "Okulda ücretsiz yemek %"),
    "X2KRCETH": ("School % non-white", "Okulda beyaz olmayan öğrenci %"),
    "X1DCCSTOT": ("Card sort, fall K", "Kart sıralama, anaokulu güz"),
    "X2DCCSTOT": ("Card sort, spring K", "Kart sıralama, anaokulu bahar"),
    "X4DCCSTOT": ("Card sort, grade 1", "Kart sıralama, 1. sınıf"),
    "X_CHSEX_R": ("Sex", "Cinsiyet"),
    "X_RACETH_R": ("Race/ethnicity", "Irk/etnisite"),
    "X2POVTY": ("Poverty level", "Yoksulluk düzeyi"),
    "X12PAR1ED_I": ("Parent education", "Ebeveyn eğitimi"),
    "X12LANGST": ("Home language", "Evde konuşulan dil"),
    "X1PUBPRI": ("Public/private school", "Devlet/özel okul"),
    "X1LOCALE": ("School locale", "Okul yerleşim türü"),
    "X2DISABL": ("Disability (parent report)", "Engel durumu (ebeveyn beyanı)"),
}
VARIABLE_GROUPS = {
    "achievement scores": ("Achievement scores", "Başarı puanları"),
    "teacher ratings": ("Teacher ratings", "Öğretmen değerlendirmeleri"),
    "school context": ("School context", "Okul bağlamı"),
    "parent ratings": ("Parent ratings", "Ebeveyn değerlendirmeleri"),
    "executive function": ("Executive function", "Yürütücü işlevler"),
    "family SES & home": ("Family SES & home", "Aile SES ve ev ortamı"),
    "child age": ("Child age", "Çocuğun yaşı"),
    "demographics (race, sex)": ("Race and sex", "Irk ve cinsiyet"),
}


def pick(pair, lang):
    return pair[0] if lang == "en" else pair[1]


def group(name, lang, short=False):
    table = SHORT_GROUPS if short and name in SHORT_GROUPS else GROUPS
    return pick(table.get(name, (name, name)), lang)


def variable_label(variable, measure, lang):
    """Readable label for a feature: static variable or 'measure@waveN'."""
    if isinstance(measure, str) and "@wave" in measure:
        m, w = measure.split("@wave")
        return f"{pick(MEASURES[m], lang)}, {pick(WAVES[w], lang)}"
    return pick(STATIC.get(variable, (variable, variable)), lang)


def num(x, lang, digits=3, signed=False):
    """0.858 / 0,858; signed values use a true minus sign."""
    if x is None or x != x:
        return "–"
    text = f"{abs(x):.{digits}f}" if signed else f"{x:.{digits}f}"
    if lang == "tr":
        text = text.replace(".", ",")
    if signed:
        text = ("+" if x >= 0 else MINUS) + text
    elif text.startswith("-"):
        text = MINUS + text[1:]
    return text


def pct(x, lang, digits=1):
    """14.4% / %14,4."""
    if x is None or x != x:
        return "–"
    body = f"{100 * x:.{digits}f}"
    return f"{body}%" if lang == "en" else "%" + body.replace(".", ",")


def integer(n, lang):
    """8,416 / 8.416."""
    text = f"{int(n):,}"
    return text if lang == "en" else text.replace(",", ".")
