"""Bilingual, conservative explanations for model-explanation feature names.

The glossary decodes the descriptor families used by the current predictive
model without changing any numerical explanation values.  Definitions are
kept deliberately descriptive: SHAP may report model reliance under its stated
setup, while a PCA loading describes component construction rather than feature
attribution.  Neither establishes a causal material mechanism.
"""

from __future__ import annotations

import re


MORDRED_DESCRIPTORS_URL = (
    "https://mordred-descriptor.github.io/documentation/master/descriptors.html"
)
MORDRED_AUTOCORRELATION_URL = (
    "https://mordred-descriptor.github.io/documentation/master/"
    "api/mordred.Autocorrelation.html"
)
MORDRED_BARYSZ_URL = (
    "https://mordred-descriptor.github.io/documentation/master/"
    "api/mordred.BaryszMatrix.html"
)
MORDRED_CHI_URL = (
    "https://mordred-descriptor.github.io/documentation/master/api/mordred.Chi.html"
)
MORDRED_INFORMATION_URL = (
    "https://mordred-descriptor.github.io/documentation/master/"
    "api/mordred.InformationContent.html"
)
MULTIWFN_QUICK_START_URL = (
    "https://sobereva.com/multiwfn/misc/Multiwfn%20quick%20start.pdf"
)
RDKIT_DESCRIPTORS_URL = "https://www.rdkit.org/docs/GettingStartedInPython.html"
XTB_PROPERTIES_URL = "https://xtb-docs.readthedocs.io/en/latest/properties.html"

_FIELDS = (
    "name",
    "label_zh",
    "label_en",
    "description_zh",
    "description_en",
    "unit_zh",
    "unit_en",
    "source_url",
    "caveat_zh",
    "caveat_en",
)

_MODEL_CAVEAT_ZH = (
    "该量是模型输入描述符。SHAP 值可表示特定解释设置下的模型依赖; "
    "PCA 载荷只描述原始变量如何构成主成分, 不是特征归因。二者都不能单独证明"
    "材料机理、因果关系或实验性能变化。"
)
_MODEL_CAVEAT_EN = (
    "This is a model-input descriptor. A SHAP value can express model reliance "
    "under its stated explanation setup; a PCA loading only describes how raw "
    "variables form a component and is not feature attribution. Neither alone "
    "establishes a material mechanism, causality, or an experimental performance change."
)


def _entry(
    name: str,
    label_zh: str,
    label_en: str,
    description_zh: str,
    description_en: str,
    unit_zh: str = "无量纲或描述符标度",
    unit_en: str = "dimensionless or descriptor scale",
    source_url: str = MORDRED_DESCRIPTORS_URL,
    caveat_zh: str = _MODEL_CAVEAT_ZH,
    caveat_en: str = _MODEL_CAVEAT_EN,
) -> dict[str, str]:
    result = {
        "name": name,
        "label_zh": label_zh,
        "label_en": label_en,
        "description_zh": description_zh,
        "description_en": description_en,
        "unit_zh": unit_zh,
        "unit_en": unit_en,
        "source_url": source_url,
        "caveat_zh": caveat_zh,
        "caveat_en": caveat_en,
    }
    assert tuple(result) == _FIELDS
    return result


_ATOMIC_WEIGHTS = {
    "c": ("Gasteiger 部分电荷", "Gasteiger partial charge"),
    "dv": ("价电子数", "valence-electron count"),
    "d": ("sigma 电子数", "sigma-electron count"),
    "s": ("内禀态指数", "intrinsic-state index"),
    "Z": ("原子序数", "atomic number"),
    "m": ("原子质量", "atomic mass"),
    "v": ("范德华体积", "van der Waals volume"),
    "se": ("Sanderson 电负性", "Sanderson electronegativity"),
    "pe": ("Pauling 电负性", "Pauling electronegativity"),
    "are": ("Allred-Rochow 电负性", "Allred-Rochow electronegativity"),
    "p": ("原子极化率", "atomic polarizability"),
    "i": ("原子电离势", "atomic ionization potential"),
}

_AUTOCORRELATION_NAMES = {
    "ATS": ("Moreau-Broto 拓扑自相关", "Moreau-Broto topological autocorrelation"),
    "AATS": ("平均 Moreau-Broto 拓扑自相关", "averaged Moreau-Broto topological autocorrelation"),
    "ATSC": ("中心化 Moreau-Broto 拓扑自相关", "centered Moreau-Broto topological autocorrelation"),
    "AATSC": ("平均中心化 Moreau-Broto 拓扑自相关", "averaged centered Moreau-Broto topological autocorrelation"),
    "MATS": ("Moran 拓扑自相关", "Moran topological autocorrelation"),
    "GATS": ("Geary 拓扑自相关", "Geary topological autocorrelation"),
}

_VSA_BINS = {
    "PEOE": (-float("inf"), -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, float("inf")),
    "SlogP": (-float("inf"), -0.40, -0.20, 0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, float("inf")),
    "SMR": (-float("inf"), 1.29, 1.82, 2.24, 2.45, 2.75, 3.05, 3.63, 3.80, 4.00, float("inf")),
    "EState": (-float("inf"), -0.39, 0.29, 0.717, 1.165, 1.54, 1.807, 2.05, 4.69, 9.17, 15.0, float("inf")),
    "VSA": (-float("inf"), 4.78, 5.00, 5.41, 5.74, 6.00, 6.07, 6.45, 7.00, 11.0, float("inf")),
}


def _interval(family: str, one_based_bin: int) -> str:
    edges = _VSA_BINS[family]
    lower, upper = edges[one_based_bin - 1], edges[one_based_bin]
    if lower == -float("inf"):
        return f"x < {upper:g}"
    if upper == float("inf"):
        return f"x >= {lower:g}"
    return f"{lower:g} <= x < {upper:g}"


def _autocorrelation(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"(AATSC|AATS|ATSC|ATS|MATS|GATS)(\d+)(are|se|pe|dv|[cdsZmvpi])", name)
    if match is None:
        return None
    family, lag_text, prop = match.groups()
    prop = prop.strip()
    weight_zh, weight_en = _ATOMIC_WEIGHTS.get(prop, (prop, prop))
    family_zh, family_en = _AUTOCORRELATION_NAMES[family]
    lag = int(lag_text)
    return _entry(
        name,
        f"{family_zh}, 键距 {lag}, {weight_zh}加权",
        f"{family_en}, bond lag {lag}, weighted by {weight_en}",
        f"按分子图中最短路径相隔 {lag} 个键的原子对汇总{weight_zh}, "
        "用于编码原子性质沿二维成键网络的分布。",
        f"Aggregates {weight_en} over atom pairs separated by {lag} bonds "
        "along the molecular graph, encoding how that property is distributed "
        "over the two-dimensional bonding network.",
        source_url=MORDRED_AUTOCORRELATION_URL,
        caveat_zh=(
            f"这里的距离是最短键数 {lag}, 不是三维空间距离。" + _MODEL_CAVEAT_ZH
        ),
        caveat_en=(
            f"The distance is a shortest-path count of {lag} bonds, not a "
            "three-dimensional distance. " + _MODEL_CAVEAT_EN
        ),
    )


def _principal_component(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"PC(\d+)", name, re.IGNORECASE)
    if match is None:
        return None
    index = int(match.group(1))
    return _entry(
        name,
        f"主成分 {index}",
        f"Principal component {index}",
        "由训练时保存的标准化原始描述符线性组合形成的坐标。它压缩相关特征, "
        "本身不是一种可直接测量的分子性质。",
        "A coordinate formed as a linear combination of standardized raw "
        "descriptors in the saved training preprocessor. It compresses "
        "correlated features and is not itself a directly measurable property.",
        caveat_zh=(
            "主成分的化学含义必须结合当前模型保存的载荷解释; 主成分编号不能跨模型版本直接比较。"
            + _MODEL_CAVEAT_ZH
        ),
        caveat_en=(
            "Its chemical meaning must be read from the loadings saved with this "
            "model; component numbers are not directly comparable across model versions. "
            + _MODEL_CAVEAT_EN
        ),
    )


def _multiwfn(name: str) -> dict[str, str] | None:
    if not name.startswith("SUP_mwfn_"):
        return None
    key = name.removeprefix("SUP_mwfn_")
    if key.startswith("ESP_"):
        field = key.removeprefix("ESP_")
        details = {
            "Vs_min": ("表面静电势最小值", "minimum surface electrostatic potential", "kcal/mol"),
            "Vs_max": ("表面静电势最大值", "maximum surface electrostatic potential", "kcal/mol"),
            "Vbar": ("表面静电势平均值", "mean surface electrostatic potential", "kcal/mol"),
            "sigma2_tot": ("表面静电势总方差", "total variance of surface electrostatic potential", "(kcal/mol)^2"),
            "sigma2_plus": ("正静电势区域方差", "variance over the positive-potential region", "(kcal/mol)^2"),
            "sigma2_minus": ("负静电势区域方差", "variance over the negative-potential region", "(kcal/mol)^2"),
            "nu": ("表面正负静电势平衡度", "balance between positive and negative surface potential", "无量纲"),
            "Pi": ("分子极性指数", "molecular polarity index", "eV"),
            "S_plus": ("正静电势表面积", "positive-potential surface area", "Bohr^2"),
            "S_minus": ("负静电势表面积", "negative-potential surface area", "Bohr^2"),
            "S_plus_ratio": ("正静电势表面积占比", "positive-potential surface-area fraction", "无量纲"),
        }
        zh, en, unit = details.get(field, (f"表面静电势量 {field}", f"surface electrostatic-potential quantity {field}", "程序输出标度"))
        return _entry(
            name,
            zh,
            en,
            "Multiwfn 在分子表面上统计的静电势分布量, 描述分子外部正负静电环境。",
            "A Multiwfn statistic of electrostatic potential over the molecular "
            "surface, describing the positive and negative electrostatic environment outside the molecule.",
            unit,
            unit,
            MULTIWFN_QUICK_START_URL,
        )
    if key.startswith("ALIE_"):
        field = key.removeprefix("ALIE_")
        labels = {
            "Is_min": ("表面平均局域电离能最小值", "minimum surface average local ionization energy"),
            "Is_max": ("表面平均局域电离能最大值", "maximum surface average local ionization energy"),
            "Ibar": ("表面平均局域电离能均值", "mean surface average local ionization energy"),
        }
        zh, en = labels.get(field, (f"平均局域电离能量 {field}", f"average-local-ionization-energy quantity {field}"))
        return _entry(
            name,
            zh,
            en,
            "Multiwfn 在分子表面统计的平均局域电离能。较低的局部值表示该处电子相对较易移除, "
            "但不等同于实测反应速率。",
            "A Multiwfn statistic of average local ionization energy on the "
            "molecular surface. A lower local value indicates relatively less "
            "tightly held electrons, but is not a measured reaction rate.",
            "eV",
            "eV",
            MULTIWFN_QUICK_START_URL,
        )
    match = re.fullmatch(r"(Vol|Pol)_(head|tail|total|head_fraction)", key)
    if match:
        quantity, region = match.groups()
        quantity_zh, quantity_en, unit = (
            ("有效原子体积", "effective atomic volume", "Bohr^3")
            if quantity == "Vol"
            else ("原子极化率", "atomic polarizability", "a.u.")
        )
        region_zh = {"head": "头基", "tail": "尾基", "total": "全分子", "head_fraction": "头基占比"}[region]
        region_en = {"head": "head-group", "tail": "tail", "total": "whole-molecule", "head_fraction": "head-group fraction"}[region]
        if region == "head_fraction":
            unit = "无量纲"
        return _entry(
            name,
            f"{region_zh}{quantity_zh}",
            f"{region_en} {quantity_en}",
            f"根据项目的头基/尾基原子划分, 汇总 Multiwfn 模糊原子空间分析得到的{quantity_zh}。",
            f"Aggregates Multiwfn fuzzy-atomic-space {quantity_en} using the project's "
            "head-group/tail atom partition.",
            unit,
            "dimensionless" if unit == "无量纲" else unit,
            MULTIWFN_QUICK_START_URL,
            caveat_zh="结果依赖波函数、原子参考和项目的头基/尾基划分。" + _MODEL_CAVEAT_ZH,
            caveat_en="The result depends on the wavefunction, atomic references, and the project's head/tail partition. " + _MODEL_CAVEAT_EN,
        )
    match = re.fullmatch(r"ADCH_(head|tail)_(sum|max|min)", key)
    if match:
        region, statistic = match.groups()
        return _entry(
            name,
            f"{region} 区域 ADCH 电荷{statistic}",
            f"{region} ADCH charge {statistic}",
            "按项目头基/尾基划分汇总的原子偶极矩校正 Hirshfeld 电荷。",
            "Atomic-dipole-corrected Hirshfeld charges summarized over the project's head/tail partition.",
            "基本电荷 e",
            "elementary charge e",
            MULTIWFN_QUICK_START_URL,
        )
    match = re.fullmatch(r"(f_plus|f_minus|f_zero|Dualf)_(head|tail)_(max|sum)", key)
    if match:
        function, region, statistic = match.groups()
        meanings = {
            "f_plus": ("电子接受 Fukui 函数", "electron-acceptance Fukui function"),
            "f_minus": ("电子移除 Fukui 函数", "electron-removal Fukui function"),
            "f_zero": ("自由基 Fukui 函数", "radical Fukui function"),
            "Dualf": ("双描述符绝对值", "absolute dual descriptor"),
        }
        quantity_zh, quantity_en = meanings[function]
        displayed_statistic_zh = statistic
        displayed_statistic_en = statistic
        if function == "f_minus" and region == "head" and statistic == "max":
            # The max field stores np.min over head atoms.
            displayed_statistic_zh = "最小值（最负值，对应字段 max）"
            displayed_statistic_en = "minimum (most negative value, stored in the max field)"
        return _entry(
            name,
            f"{region} 区域{quantity_zh}{displayed_statistic_zh}",
            f"{region} {quantity_en} {displayed_statistic_en}",
            "Multiwfn 概念密度泛函理论分析得到的轨道加权凝聚反应性指数, "
            "在项目定义的头基或尾基原子上取极值或求和。",
            "An orbital-weighted condensed reactivity index from Multiwfn "
            "conceptual density-functional-theory analysis, reduced by an extremum "
            "or sum over project-defined head or tail atoms.",
            "无量纲",
            "dimensionless",
            MULTIWFN_QUICK_START_URL,
            caveat_zh="这是量子化学反应性指标, 不是实测界面反应速率或结合强度。" + _MODEL_CAVEAT_ZH,
            caveat_en="This is a quantum-chemical reactivity index, not a measured interface reaction rate or binding strength. " + _MODEL_CAVEAT_EN,
        )
    return _entry(
        name,
        f"Multiwfn 描述符 {key}",
        f"Multiwfn descriptor {key}",
        "由项目的 Multiwfn 波函数分析流程生成的量子化学描述符。",
        "A quantum-chemical descriptor generated by the project's Multiwfn wavefunction-analysis workflow.",
        "程序输出标度",
        "program-output scale",
        MULTIWFN_QUICK_START_URL,
        caveat_zh="名称未匹配到更细的已知子类型, 因而不推断额外物理含义。" + _MODEL_CAVEAT_ZH,
        caveat_en="The name did not match a more specific known subtype, so no additional physical meaning is inferred. " + _MODEL_CAVEAT_EN,
    )


def _xtb(name: str) -> dict[str, str] | None:
    if not name.startswith("SUP_xtb_"):
        return None
    key = name.removeprefix("SUP_xtb_")
    orbital = re.fullmatch(r"(HOMO|LUMO)(?:_([mp])(\d+))?", key)
    if orbital:
        base, direction, offset = orbital.groups()
        offset_text = ""
        if direction and offset:
            sign = "-" if direction == "m" else "+"
            offset_text = f"{sign}{offset}"
        expanded = "highest occupied molecular orbital" if base == "HOMO" else "lowest unoccupied molecular orbital"
        expanded_zh = "最高占据分子轨道" if base == "HOMO" else "最低未占据分子轨道"
        return _entry(
            name,
            f"{expanded_zh}{offset_text}能量",
            f"{expanded}{offset_text} energy",
            "GFN2-xTB 输出的前线或邻近分子轨道能量。",
            "A frontier or neighboring molecular-orbital energy reported by GFN2-xTB.",
            "eV",
            "eV",
            XTB_PROPERTIES_URL,
            caveat_zh="轨道能量来自近似半经验计算, 不是实测能级或界面能级对齐。" + _MODEL_CAVEAT_ZH,
            caveat_en="The orbital energy comes from an approximate semiempirical calculation, not a measured level or interface alignment. " + _MODEL_CAVEAT_EN,
        )
    from pool_bo.paths import NATIVE_QUANTUM
    scalar = {
        "Gap": ("最高占据与最低未占据分子轨道能隙", "highest-occupied to lowest-unoccupied molecular-orbital gap", "eV"),
        "Fermi": ("项目定义的负前线轨道中点", "project-defined negative frontier-orbital midpoint", "eV"),
        "Electrophilicity": ("由前线轨道能量推导的亲电指数", "electrophilicity index derived from frontier-orbital energies", "eV"),
        "Dipole": (("几何中心处的总偶极矩大小", "full dipole magnitude at the centroid", "Debye")
                   if NATIVE_QUANTUM else
                   ("所存三个分量的范数", "norm of the tabulated components", "e Bohr")),
        "Dipole_x": ("偶极矩 x 分量", "dipole x component", "e Bohr"),
        "Dipole_y": ("偶极矩 y 分量", "dipole y component", "e Bohr"),
        "Dipole_z": ("偶极矩 z 分量", "dipole z component", "e Bohr"),
        "WBO_CN_avg": ("碳-氮 Wiberg 键级平均值", "mean carbon-nitrogen Wiberg bond order", "无量纲"),
        "WBO_CN_sum": ("碳-氮 Wiberg 键级总和", "sum of carbon-nitrogen Wiberg bond orders", "无量纲"),
        "WBO_NH_avg": ("氮-氢 Wiberg 键级平均值", "mean nitrogen-hydrogen Wiberg bond order", "无量纲"),
        "WBO_NH_sum": ("氮-氢 Wiberg 键级总和", "sum of nitrogen-hydrogen Wiberg bond orders", "无量纲"),
        "Charge_min": ("原子部分电荷最小值", "minimum atomic partial charge", "基本电荷 e"),
        "Charge_max": ("原子部分电荷最大值", "maximum atomic partial charge", "基本电荷 e"),
        "Charge_tail_sum": ("尾基原子部分电荷总和", "sum of tail-atom partial charges", "基本电荷 e"),
    }
    if key in scalar:
        zh, en, unit = scalar[key]
        quantity_description_zh = "由项目的 GFN2-xTB 计算或其输出解析得到的电子结构量。"
        quantity_description_en = "An electronic-structure quantity computed by GFN2-xTB or parsed from its output in this project."
        if key.startswith("Charge_"):
            quantity_description_zh = "由项目 GFN2-xTB 结果汇总的 Mulliken 原子部分电荷。"
            quantity_description_en = "Mulliken atomic partial charges summarized from the project's GFN2-xTB result."
        elif key == "Fermi":
            quantity_description_zh = "由最高占据和最低未占据分子轨道能量 H、L 按 -(H + L) / 2 计算, 不是独立解析的费米能级。"
            quantity_description_en = "Computed from highest-occupied and lowest-unoccupied molecular-orbital energies H and L as -(H + L) / 2; it is not an independently parsed Fermi level."
        return _entry(
            name,
            zh,
            en,
            quantity_description_zh,
            quantity_description_en,
            unit,
            "dimensionless" if unit == "无量纲" else unit,
            XTB_PROPERTIES_URL,
            caveat_zh="这是近似半经验量子化学结果, 不是实验测量或材料界面中的直接观测。" + _MODEL_CAVEAT_ZH,
            caveat_en="This is an approximate semiempirical quantum-chemical result, not an experimental measurement or direct observation at a material interface. " + _MODEL_CAVEAT_EN,
        )
    return _entry(
        name,
        f"xTB 描述符 {key}",
        f"xTB descriptor {key}",
        "由项目的 GFN2-xTB 计算流程生成的量子化学描述符。",
        "A quantum-chemical descriptor generated by the project's GFN2-xTB workflow.",
        "程序输出标度",
        "program-output scale",
        XTB_PROPERTIES_URL,
        caveat_zh="名称未匹配到更细的已知子类型, 因而不推断额外物理含义。" + _MODEL_CAVEAT_ZH,
        caveat_en="The name did not match a more specific known subtype, so no additional physical meaning is inferred. " + _MODEL_CAVEAT_EN,
    )


def _supplementary(name: str) -> dict[str, str] | None:
    if not name.startswith("SUP_"):
        return None
    key = name.removeprefix("SUP_")
    match = re.fullmatch(r"(PEOE|SlogP|SMR)_VSA(\d+|_total)", key)
    if match:
        family, bin_name = match.groups()
        weighting = {
            "PEOE": ("部分电荷", "partial charge"),
            "SlogP": ("原子疏水性贡献", "atomic hydrophobicity contribution"),
            "SMR": ("原子摩尔折射率贡献", "atomic molar-refractivity contribution"),
        }[family]
        interval = (
            "全部区间"
            if bin_name == "_total"
            else _interval(family, int(bin_name))
        )
        return _entry(
            name,
            f"{weighting[0]}区间 {interval} 的近似表面积之和",
            f"sum of approximate surface area for {weighting[1]} interval {interval}",
            f"选取{weighting[0]}落入 {interval} 的原子, 对其近似范德华表面积贡献求和。",
            f"Selects atoms whose {weighting[1]} falls in {interval}, then sums "
            "their approximate van der Waals surface-area contributions.",
            "A^2",
            "A^2",
            RDKIT_DESCRIPTORS_URL,
            caveat_zh="分箱编号代表预定义数值区间, 不是空间区域。" + _MODEL_CAVEAT_ZH,
            caveat_en="The bin number denotes a predefined value interval, not a spatial region. " + _MODEL_CAVEAT_EN,
        )
    charge = re.fullmatch(r"(?:(heavy|N|C|O)_)?charge_(mean|std|min|max|range|neg_frac)", key)
    if charge:
        atom_set, statistic = charge.groups()
        atom_zh = {None: "全部原子", "heavy": "重原子", "N": "氮原子", "C": "碳原子", "O": "氧原子"}[atom_set]
        atom_en = {None: "all atoms", "heavy": "heavy atoms", "N": "nitrogen atoms", "C": "carbon atoms", "O": "oxygen atoms"}[atom_set]
        return _entry(
            name,
            f"{atom_zh} Gasteiger 电荷统计量 {statistic}",
            f"Gasteiger-charge statistic {statistic} over {atom_en}",
            f"RDKit 计算的 Gasteiger 部分电荷在{atom_zh}上的 {statistic} 统计量。",
            f"The {statistic} statistic of RDKit Gasteiger partial charges over {atom_en}.",
            "无量纲" if statistic == "neg_frac" else "基本电荷 e",
            "dimensionless" if statistic == "neg_frac" else "elementary charge e",
            RDKIT_DESCRIPTORS_URL,
        )
    bcut = re.fullmatch(r"BCUT2D_(MW|CHG|LOGP|MR)(HI|LO|LOW)", key)
    if bcut:
        prop, end = bcut.groups()
        prop_names = {
            "MW": ("原子质量", "atomic mass"),
            "CHG": ("Gasteiger 电荷", "Gasteiger charge"),
            "LOGP": ("原子疏水性贡献", "atomic hydrophobicity contribution"),
            "MR": ("原子摩尔折射率贡献", "atomic molar-refractivity contribution"),
        }
        end_zh, end_en = (("最高", "highest") if end == "HI" else ("最低", "lowest"))
        return _entry(
            name,
            f"二维 BCUT {prop_names[prop][0]}矩阵{end_zh}特征值",
            f"{end_en} eigenvalue of the two-dimensional BCUT matrix weighted by {prop_names[prop][1]}",
            "由成键连接矩阵及原子属性构造的 Burden 矩阵极端特征值, "
            "综合编码分子连接关系和原子属性分布。",
            "An extreme eigenvalue of a Burden matrix built from bonding connectivity "
            "and an atomic property, jointly encoding molecular connectivity and property distribution.",
            source_url=RDKIT_DESCRIPTORS_URL,
        )
    exact = {
        "fragment_tail_present": ("是否存在尾基", "tail-fragment presence flag", "项目头基识别后是否仍有非头基原子。", "Whether non-head-group atoms remain after the project's head-group assignment.", "无量纲"),
        "PMI1": ("第一主惯性矩", "first principal moment of inertia", "三维构象的最小主惯性矩。", "Smallest principal moment of inertia of the three-dimensional conformer.", "质量长度平方标度"),
        "PMI3": ("第三主惯性矩", "third principal moment of inertia", "三维构象的最大主惯性矩。", "Largest principal moment of inertia of the three-dimensional conformer.", "质量长度平方标度"),
        "NPR1": ("归一化主惯性矩 1", "normalized principal moment ratio 1", "最小主惯性矩与最大主惯性矩之比, 表征三维形状。", "Ratio of the smallest to largest principal moment, describing three-dimensional shape.", "无量纲"),
        "NPR2": ("归一化主惯性矩 2", "normalized principal moment ratio 2", "中间主惯性矩与最大主惯性矩之比, 表征三维形状。", "Ratio of the middle to largest principal moment, describing three-dimensional shape.", "无量纲"),
        "Asphericity": ("非球形度", "asphericity", "由三维主惯性矩计算的形状偏离球形程度。", "Deviation from spherical shape computed from the three principal moments.", "无量纲"),
        "InertialShapeFactor": ("惯性形状因子", "inertial shape factor", "由三维主惯性矩组合得到的形状描述符。", "A three-dimensional shape descriptor combining principal moments of inertia.", "逆质量长度平方标度"),
        "3D_max_pair_dist": ("最大原子对三维距离", "maximum three-dimensional atom-pair distance", "当前三维构象中任意两原子间的最大欧氏距离。", "Largest Euclidean distance between any two atoms in the current three-dimensional conformer.", "A"),
        "BalabanJ": ("Balaban J 拓扑指数", "Balaban J topological index", "基于分子图距离和成键数的二维连接性指数。", "A two-dimensional connectivity index based on graph distances and bond count.", "无量纲"),
        "MaxEStateIndex": ("最大电拓扑态指数", "maximum electrotopological-state index", "分子中原子电拓扑态指数的最大值。", "Maximum atomic electrotopological-state index in the molecule.", "描述符标度"),
        "MinAbsEStateIndex": ("最小绝对电拓扑态指数", "minimum absolute electrotopological-state index", "分子中原子电拓扑态指数绝对值的最小值。", "Minimum absolute atomic electrotopological-state index in the molecule.", "描述符标度"),
        "NumRotatableBonds": ("可旋转键数", "rotatable-bond count", "RDKit 规则识别的可旋转键数量。", "Number of bonds classified as rotatable by RDKit rules.", "计数"),
        "NumAmideBonds": ("酰胺键数", "amide-bond count", "RDKit 规则识别的酰胺键数量。", "Number of bonds classified as amide bonds by RDKit rules.", "计数"),
        "NHOHCount": ("氮氢和氧氢基团数", "nitrogen-hydrogen and oxygen-hydrogen group count", "含氮氢或氧氢的原子位点数量。", "Count of sites bearing a nitrogen-hydrogen or oxygen-hydrogen group.", "计数"),
        "MolLogP": ("辛醇/水分配系数对数估计", "estimated octanol/water partition-coefficient logarithm", "RDKit Crippen 片段法估计的分子疏水性。", "Molecular hydrophobicity estimated by the RDKit Crippen fragment method.", "无量纲"),
        "QED": ("类药性综合评分", "quantitative estimate of drug-likeness", "由多项分子性质组合的类药性评分; 在本项目中仅作为结构描述符。", "A composite drug-likeness score; in this project it is used only as a structural descriptor.", "无量纲"),
    }
    if key in exact:
        label_zh, label_en, desc_zh, desc_en, unit = exact[key]
        return _entry(name, label_zh, label_en, desc_zh, desc_en, unit, "dimensionless" if unit == "无量纲" else unit, RDKIT_DESCRIPTORS_URL)
    return _entry(
        name,
        f"项目补充描述符 {key}",
        f"project supplementary descriptor {key}",
        "由项目的 RDKit 或自定义特征提取流程产生的补充结构描述符。",
        "A supplementary structural descriptor produced by the project's RDKit or custom feature-extraction workflow.",
        "描述符标度",
        "descriptor scale",
        RDKIT_DESCRIPTORS_URL,
        caveat_zh="名称未匹配到更细的已知子类型, 因而不推断额外物理含义。" + _MODEL_CAVEAT_ZH,
        caveat_en="The name did not match a more specific known subtype, so no additional physical meaning is inferred. " + _MODEL_CAVEAT_EN,
    )


def _mordred_matrix(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"(SM1|SpMAD)_Dz(are|se|pe|dv|[cdsZmvpi])", name)
    if match:
        aggregation, prop = match.groups()
        weight_zh, weight_en = _ATOMIC_WEIGHTS[prop]
        if aggregation == "SM1":
            metric_zh = "第一谱矩(全部特征值之和)"
            metric_en = "first spectral moment (sum of all eigenvalues)"
        else:
            metric_zh = "谱平均绝对偏差"
            metric_en = "spectral mean absolute deviation"
        return _entry(
            name,
            f"{weight_zh}加权 Barysz 矩阵的{metric_zh}",
            f"{metric_en} of the Barysz matrix weighted by {weight_en}",
            f"先用分子图距离、成键关系和{weight_zh}构造 Barysz 矩阵, "
            f"再从其特征值计算{metric_zh}, 因而同时编码连接关系与原子组成。",
            f"Builds a Barysz matrix from graph distances, bonding, and {weight_en}, "
            f"then calculates its {metric_en}; it therefore combines connectivity and atomic composition.",
            source_url=MORDRED_BARYSZ_URL,
        )
    return None


def _mordred_bcut(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"BCUT(are|se|pe|dv|[cdsZmvpi])-1([hl])", name)
    if match is None:
        return None
    prop, end = match.groups()
    weight_zh, weight_en = _ATOMIC_WEIGHTS[prop]
    extreme_zh, extreme_en = (("最高", "highest") if end == "h" else ("最低", "lowest"))
    return _entry(
        name,
        f"{weight_zh}加权 Burden 矩阵的{extreme_zh}特征值",
        f"{extreme_en} eigenvalue of the Burden matrix weighted by {weight_en}",
        f"以{weight_zh}作为对角原子属性构造 BCUT Burden 矩阵, 取其{extreme_zh}特征值, "
        "综合编码成键连接和该原子属性的分布。",
        f"Builds a BCUT Burden matrix using {weight_en} as the diagonal atomic "
        f"property and takes its {extreme_en} eigenvalue, jointly encoding bonding connectivity and property distribution.",
        source_url="https://mordred-descriptor.github.io/documentation/master/api/mordred.BCUT.html",
    )


def _mordred_chi(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"(AXp|Xpc|Xch|Xc|Xp)-(\d+)(dv|d)", name)
    if match is None:
        return None
    prefix, order_text, prop = match.groups()
    averaged = prefix.startswith("A")
    kind_code = prefix[1:] if averaged else prefix
    kind_zh, kind_en = {
        "Xp": ("路径", "path"),
        "Xc": ("簇", "cluster"),
        "Xpc": ("路径-簇", "path-cluster"),
        "Xch": ("链", "chain"),
    }[kind_code]
    weight_zh, weight_en = _ATOMIC_WEIGHTS[prop]
    order = int(order_text)
    average_zh = "平均" if averaged else ""
    average_en = "averaged " if averaged else ""
    return _entry(
        name,
        f"{order} 阶{average_zh} Chi {kind_zh}连接指数, {weight_zh}加权",
        f"order-{order} {average_en}Chi {kind_en} connectivity index weighted by {weight_en}",
        f"枚举分子图中含 {order} 条键的{kind_zh}型子图, 用各原子的{weight_zh}构造 Chi 连接性贡献。",
        f"Enumerates {kind_en}-type subgraphs containing {order} bonds and builds "
        f"their Chi connectivity contributions from each atom's {weight_en}.",
        source_url=MORDRED_CHI_URL,
        caveat_zh="阶数指子图中的键数, 不是三维尺寸。" + _MODEL_CAVEAT_ZH,
        caveat_en="The order is the number of bonds in the subgraph, not a three-dimensional size. " + _MODEL_CAVEAT_EN,
    )


def _mordred_information(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"(ZMIC|MIC|TIC|SIC|BIC|CIC|IC)(\d+)", name)
    if match is None:
        return None
    family, order_text = match.groups()
    order = int(order_text)
    labels = {
        "IC": ("邻域信息含量", "neighborhood information content"),
        "TIC": ("邻域总信息含量", "total neighborhood information content"),
        "SIC": ("结构归一化信息含量", "structurally normalized information content"),
        "BIC": ("成键归一化信息含量", "bonding-normalized information content"),
        "CIC": ("互补信息含量", "complementary information content"),
        "MIC": ("原子质量修正信息含量", "atomic-mass-modified information content"),
        "ZMIC": ("原子序数修正信息含量", "atomic-number-modified information content"),
    }
    label_zh, label_en = labels[family]
    if family == "IC":
        detail_zh = "对该阶原子邻域等价类的出现比例计算以 2 为底的 Shannon 熵"
        detail_en = "calculates base-2 Shannon entropy from the proportions of atomic-neighborhood equivalence classes"
    elif family == "ZMIC":
        detail_zh = "在该阶邻域等价类中加入原子序数权重后计算 Shannon 熵"
        detail_en = "calculates Shannon entropy after weighting the neighborhood classes by atomic number"
    else:
        detail_zh = f"由同阶邻域 Shannon 信息量按 {label_zh} 的定义变换或归一化"
        detail_en = f"transforms or normalizes same-order neighborhood Shannon information according to the {label_en} definition"
    if family in {"IC", "TIC", "CIC"}:
        unit_zh, unit_en = "bit", "bits"
    elif family in {"SIC", "BIC"}:
        unit_zh, unit_en = "无量纲", "dimensionless"
    else:
        unit_zh, unit_en = "加权信息描述符标度", "weighted information-descriptor scale"
    return _entry(
        name,
        f"{order} 阶{label_zh}",
        f"order-{order} {label_en}",
        f"{detail_zh}。零阶只比较原子自身类别; 更高阶逐步加入相邻键环境。",
        f"It {detail_en}. Order zero compares atom classes themselves; higher orders progressively include neighboring-bond environments.",
        unit_zh,
        unit_en,
        MORDRED_INFORMATION_URL,
    )


def _mordred_estate_atom_type(name: str) -> dict[str, str] | None:
    exact = {
        "SdNH": (
            "双键连接且带一个氢的氮原子电拓扑态总和",
            "sum of electrotopological-state indices for nitrogen atoms with one double bond and one hydrogen",
            "dNH 表示带一个氢、并通过一个双键连接的氮原子类型。",
            "dNH denotes a nitrogen atom bearing one hydrogen and connected through one double bond.",
        ),
        "SssO": (
            "两个单键连接的氧原子电拓扑态总和",
            "sum of electrotopological-state indices for oxygen atoms with two single bonds",
            "ssO 表示通过两个单键连接且不带氢的氧原子类型, 常见于醚氧, 但类型定义不等同于特定官能团。",
            "ssO denotes an oxygen atom with two single bonds and no hydrogen, often an ether oxygen but not restricted to a named functional group.",
        ),
    }
    if name not in exact:
        return None
    label_zh, label_en, detail_zh, detail_en = exact[name]
    return _entry(
        name,
        label_zh,
        label_en,
        f"{detail_zh} 描述符对分子中所有该类型原子的电拓扑态指数求和。",
        f"{detail_en} The descriptor sums electrotopological-state indices over all atoms of that type in the molecule.",
        "电拓扑态描述符标度",
        "electrotopological-state descriptor scale",
    )


def _mordred_vsa(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"(PEOE|SlogP|SMR)_VSA(\d+)", name)
    if match:
        family, bin_text = match.groups()
        bin_number = int(bin_text)
        property_zh, property_en = {
            "PEOE": ("Gasteiger 部分电荷", "Gasteiger partial charge"),
            "SlogP": ("原子疏水性贡献", "atomic hydrophobicity contribution"),
            "SMR": ("原子摩尔折射率贡献", "atomic molar-refractivity contribution"),
        }[family]
        interval = _interval(family, bin_number)
        return _entry(
            name,
            f"{property_zh}区间 {interval} 的近似表面积之和",
            f"sum of approximate surface area for {property_en} interval {interval}",
            f"选取{property_zh}落入 {interval} 的原子, 对其近似范德华表面积贡献求和。",
            f"Selects atoms whose {property_en} falls in {interval}, then sums their approximate van der Waals surface-area contributions.",
            "A^2",
            "A^2",
        )
    match = re.fullmatch(r"(EState_VSA|VSA_EState)(\d+)", name)
    if match:
        family, bin_text = match.groups()
        bin_number = int(bin_text)
        if family == "EState_VSA":
            interval = _interval("EState", bin_number)
            return _entry(
                name,
                f"电拓扑态区间 {interval} 的近似表面积之和",
                f"sum of approximate surface area for electrotopological-state interval {interval}",
                f"选取原子电拓扑态指数落入 {interval} 的原子, 对其近似范德华表面积贡献求和。",
                f"Selects atoms whose electrotopological-state index falls in {interval}, then sums their approximate van der Waals surface-area contributions.",
                "A^2",
                "A^2",
                RDKIT_DESCRIPTORS_URL,
            )
        interval = _interval("VSA", bin_number)
        return _entry(
            name,
            f"原子近似表面积区间 {interval} 的电拓扑态总和",
            f"sum of electrotopological-state indices for atomic surface-area interval {interval}",
            f"选取原子近似范德华表面积贡献落入 {interval} A^2 的原子, 对其电拓扑态指数求和。",
            f"Selects atoms whose approximate van der Waals surface-area contribution falls in {interval} A^2, then sums their electrotopological-state indices.",
            "电拓扑态描述符标度",
            "electrotopological-state descriptor scale",
            RDKIT_DESCRIPTORS_URL,
        )
    return None


def _mordred_path_count(name: str) -> dict[str, str] | None:
    match = re.fullmatch(r"(MPC|piPC)(\d+)", name)
    if match is None:
        return None
    family, order_text = match.groups()
    order = int(order_text)
    is_pi = family == "piPC"
    return _entry(
        name,
        f"{order} 阶{'pi 加权对数' if is_pi else '分子'}路径计数",
        f"order-{order} {'pi-weighted logarithmic ' if is_pi else 'molecular '}path count",
        f"统计分子图中由 {order} 条连续键组成的路径{'并按键级加权后取对数' if is_pi else ''}, "
        "反映该长度连接片段的数量。",
        f"Counts molecular-graph paths made of {order} consecutive bonds"
        f"{' with bond-order weighting and logarithmic scaling' if is_pi else ''}, describing the number of connected fragments of that length.",
    )


_MORDRED_FAMILIES = (
    (r"(?:PEOE|SlogP|SMR)_VSA\d+", "按原子性质分箱的范德华表面积", "van der Waals surface area binned by atomic property", "按原子部分电荷、疏水性贡献或摩尔折射率贡献区间汇总的原子表面积。", "Atomic surface-area contributions summed within bins of partial charge, hydrophobicity contribution, or molar-refractivity contribution."),
    (r"(?:EState_VSA|VSA_EState)\d+", "电拓扑态与表面积组合描述符", "electrotopological-state and surface-area descriptor", "将原子电拓扑态指数与原子范德华表面积分箱组合的二维描述符。", "A two-dimensional descriptor combining binned atomic electrotopological-state indices and van der Waals surface areas."),
    (r"BCUT(?:are|se|pe|dv|[cdsZm vpi])-1[hl]", "BCUT Burden 矩阵特征值", "BCUT Burden-matrix eigenvalue", "由分子连接关系和指定原子属性构造的 Burden 矩阵最高或最低特征值。", "Highest or lowest eigenvalue of a Burden matrix built from molecular connectivity and a specified atomic property."),
    (r"(?:Xc|Xch|Xp|Xpc|AXp)-\d+(?:dv|d)?", "分子连接性卡帕/Chi 指数", "molecular connectivity Chi index", "按分子图路径、分支或环连接模式计算的二维连接性指数。", "A two-dimensional connectivity index computed from molecular-graph paths, branching, or ring connectivity."),
    (r"(?:IC|CIC|MIC|TIC|SIC)\d+", "分子图信息含量指数", "molecular-graph information-content index", "依据指定阶数下原子环境等价类计算的信息论拓扑指数。", "An information-theoretic topological index based on equivalence classes of atomic environments at the specified order."),
    (r"(?:GGI|JGI)\d+", "Galvez 图电荷指数", "Galvez graph charge index", "由分子图距离矩阵和邻接关系导出的拓扑电荷转移指数。", "A topological charge-transfer index derived from molecular-graph distance and adjacency relations."),
    (r"(?:MPC|piPC)\d+", "分子路径计数指数", "molecular path-count index", "汇总指定长度分子图路径的连接性描述符。", "A connectivity descriptor summarizing molecular-graph paths of the specified length."),
    (r"(?:SRW|TSRW)\d+", "自返回步行计数指数", "self-returning walk-count index", "由分子图邻接矩阵上的闭合步行数量构造的拓扑指数。", "A topological index built from counts of closed walks on the molecular adjacency matrix."),
    (r"(?:SpMAD|SM1|VE2)_(?:Dz[mpvZ]|A)", "矩阵谱分布描述符", "matrix-spectrum distribution descriptor", "由 Barysz 或邻接矩阵的特征值分布构造, 综合编码连接性与原子属性。", "Built from the eigenvalue distribution of a Barysz or adjacency matrix, jointly encoding connectivity and atomic properties."),
    (r"(?:ETA|AETA)_[A-Za-z0-9_]+", "扩展拓扑化学原子指数", "extended topochemical atom index", "基于原子类型、连接关系和参考骨架构造的扩展拓扑化学原子描述符。", "An extended topochemical atom descriptor built from atom types, connectivity, and a reference skeleton."),
    (r"(?:AMID|MID)(?:_[A-Za-z]+)?", "分子识别数指数", "molecular identification-number index", "由原子识别数及分子图距离构造的全分子或元素特定拓扑指数。", "A whole-molecule or element-specific topological index built from atomic identification numbers and graph distances."),
    (r"MDEC-\d+", "分子距离边计数指数", "molecular distance-edge count index", "统计指定原子度数组合在分子图中的距离边贡献。", "Counts distance-edge contributions for a specified pair of atomic degrees in the molecular graph."),
    (r"(?:Kier\d+|TopoShapeIndex|HybRatio)", "拓扑形状与杂化指数", "topological shape and hybridization index", "概括分子图分支、形状或碳原子杂化组成的二维结构指数。", "A two-dimensional structural index summarizing molecular-graph branching, shape, or carbon hybridization composition."),
    (r"(?:n\d+(?:A)?Ring|nARing|nBonds[DS]|RotRatio|C\dSP[23])", "环、键或杂化计数", "ring, bond, or hybridization count", "由分子图直接计数的环、键型、可旋转键比例或特定碳杂化环境。", "A direct molecular-graph count of rings, bond types, rotatable-bond proportion, or a specified carbon hybridization environment."),
    (r"[NS][a-z]{1,5}[A-Z][A-Za-z0-9]*", "原子型电拓扑态描述符", "atom-type electrotopological-state descriptor", "按特定元素、成键和氢连接环境汇总的原子电拓扑态指数。", "An atomic electrotopological-state index summarized for a specified element, bonding, and hydrogen-connectivity environment."),
)

_MORDRED_EXACT = {
    "TopoPSA": ("拓扑极性表面积", "topological polar surface area", "由氮、氧等极性片段贡献估算的二维极性表面积。", "Two-dimensional polar surface area estimated from contributions of nitrogen-, oxygen-, and other polar fragments.", "A^2"),
    "BalabanJ": ("Balaban J 拓扑指数", "Balaban J topological index", "基于分子图距离和成键数的二维连接性指数。", "A two-dimensional connectivity index based on graph distances and bond count.", "无量纲"),
    "BertzCT": ("Bertz 结构复杂度", "Bertz structural complexity", "同时考虑原子组成和成键拓扑的结构复杂度指数。", "A structural-complexity index combining atomic composition and bonding topology.", "无量纲"),
    "RPCG": ("相对正电荷指数", "relative positive-charge index", "由原子部分电荷中最大正电荷及总正电荷构造的相对电荷集中度。", "Relative concentration of positive charge derived from the largest and total positive atomic partial charges.", "无量纲"),
    "RNCG": ("相对负电荷指数", "relative negative-charge index", "由原子部分电荷中最负电荷及总负电荷构造的相对电荷集中度。", "Relative concentration of negative charge derived from the most negative and total negative atomic partial charges.", "无量纲"),
    "bpol": ("键极化率差总和", "bond polarizability-difference sum", "对所有成键原子对的原子极化率差取绝对值后求和。", "Sum of absolute atomic-polarizability differences over bonded atom pairs.", "描述符标度"),
    "fragCpx": ("片段复杂度", "fragment complexity", "依据分子大小、环和杂原子组成计算的片段复杂度指标。", "A fragment-complexity index based on molecular size, rings, and heteroatom composition.", "无量纲"),
    "fMF": ("分子骨架比例", "molecular-framework fraction", "分子骨架原子数占重原子数的比例。", "Fraction of heavy atoms belonging to the molecular framework.", "无量纲"),
    "AETA_beta_s": ("平均 sigma 价电子可移动数", "averaged sigma contribution to valence-electron mobile count", "扩展拓扑化学原子方法定义的 sigma 成键电子可移动数贡献, 再按重原子数平均。", "The sigma-bond contribution to the valence-electron mobile count defined by the extended topochemical atom method, averaged by heavy-atom count.", "无量纲"),
    "ETA_dBeta": ("价电子可移动数的 sigma 与非 sigma 差值", "difference between sigma and non-sigma valence-electron mobile counts", "扩展拓扑化学原子方法中 sigma 与非 sigma 价电子可移动数贡献的差值。", "Difference between sigma and non-sigma contributions to the extended-topochemical-atom valence-electron mobile count.", "无量纲"),
    "FilterItLogS": ("Filter-it 水溶解度对数估计", "Filter-it aqueous-solubility logarithm estimate", "由二维结构描述符经验估算的水中摩尔溶解度对数。", "An empirical estimate of logarithmic molar aqueous solubility from two-dimensional structure descriptors.", "log10(mol/L)"),
    "GhoseFilter": ("Ghose 类药性规则标志", "Ghose drug-likeness rule flag", "表示分子是否满足 Ghose 规则定义的分子量、疏水性、摩尔折射率和原子数范围。", "Indicates whether the molecule meets the Ghose-rule ranges for molecular weight, hydrophobicity, molar refractivity, and atom count.", "无量纲"),
    "nAcid": ("酸性基团数", "acidic-group count", "Mordred 结构规则识别的酸性基团数量。", "Number of acidic groups recognized by Mordred structural rules.", "计数"),
    "nHBAcc": ("氢键受体数", "hydrogen-bond acceptor count", "Mordred 规则识别的氢键受体数量。", "Number of hydrogen-bond acceptors recognized by Mordred rules.", "计数"),
    "nS": ("硫原子数", "sulfur-atom count", "分子中的硫原子数量。", "Number of sulfur atoms in the molecule.", "计数"),
    "JGT10": ("十阶全局拓扑电荷指数", "order-ten global topological-charge index", "由分子图邻接矩阵与距离矩阵构造的十阶全局拓扑电荷指数。", "The order-ten global topological-charge index constructed from molecular-graph adjacency and distance matrices.", "无量纲"),
    "BIC0": ("零阶键合信息含量指数", "zeroth-order bonding information-content index", "依据零阶原子环境等价类和成键关系构造的信息论拓扑指数。", "An information-theoretic topological index built from zeroth-order atomic-environment equivalence classes and bonding relations.", "无量纲"),
}


def _mordred(name: str) -> dict[str, str] | None:
    if name == "nRot":
        return _entry(
            name, "可旋转键数", "rotatable-bond count",
            "Mordred 调用 RDKit 的 CalcNumRotatableBonds 统计可旋转键数量。",
            "Mordred counts rotatable bonds with RDKit CalcNumRotatableBonds.",
            "计数", "count",
        )
    if name in _MORDRED_EXACT:
        label_zh, label_en, desc_zh, desc_en, unit = _MORDRED_EXACT[name]
        return _entry(name, label_zh, label_en, desc_zh, desc_en, unit, "dimensionless" if unit == "无量纲" else unit)
    for pattern, label_zh, label_en, desc_zh, desc_en in _MORDRED_FAMILIES:
        if re.fullmatch(pattern, name):
            return _entry(name, f"{label_zh} ({name})", f"{label_en} ({name})", desc_zh, desc_en)
    return None


def describe_feature(name: str) -> dict[str, str]:
    """Return a bilingual explanation without altering or normalizing *name*.

    Unknown names receive an explicit generic entry.  The function never
    guesses a chemical meaning from a partial string match.
    """
    original = str(name)
    for decoder in (
        _principal_component,
        _multiwfn,
        _xtb,
        _supplementary,
        _autocorrelation,
        _mordred_matrix,
        _mordred_bcut,
        _mordred_chi,
        _mordred_information,
        _mordred_estate_atom_type,
        _mordred_vsa,
        _mordred_path_count,
        _mordred,
    ):
        result = decoder(original)
        if result is not None:
            return result
    return _entry(
        original,
        f"未识别特征 {original}",
        f"unrecognized feature {original}",
        "当前词汇表没有该名称的可靠定义, 因此保留原名且不推断化学含义。",
        "The current glossary has no reliable definition for this name, so it "
        "preserves the original name and does not infer a chemical meaning.",
        "未知",
        "unknown",
        "",
        caveat_zh="请核对生成该特征的具体代码和版本后再解释。" + _MODEL_CAVEAT_ZH,
        caveat_en="Check the exact feature-generation code and version before interpreting it. " + _MODEL_CAVEAT_EN,
    )


__all__ = ["describe_feature"]
