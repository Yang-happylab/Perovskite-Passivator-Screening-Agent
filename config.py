# -*- coding: utf-8 -*-
"""
池化多目标贝叶斯优化 — 铵/脒/胍/双胍氯盐钙钛矿钝化材料设计
==================================================================

配置模块。 所有可调参数集中于此，通过 dataclass 统一管理。

运行环境: WSL2 (Ubuntu) + Miniconda (BO_env, Python 3.12)

配置依赖关系 (后一项默认隐含前一项为 True，但不会自动强制开启):
  USE_XTB_PROPERTIES → 启用 xTB 半经验量子化学性质计算
      └─ USE_XTB_CALIBRATION → 用 DFT 校准 xTB 描述符 (要求 USE_XTB_PROPERTIES=True)
                                若为 True 但 USE_XTB_PROPERTIES=False，校准值会被忽略

  AIMNET2 (USE_AIMNET2) → 仅用于构象预弛豫，xTB 负责最终优化
      (USE_AIMNET2=False 时退化到 RDKit MMFF，xTB 仍可工作)

  MOLLAMA_ENABLED + RGROUP_TRANSPLANT_ENABLED → 虚拟分子库的两条生成通道
      MOLLAMA 只生成 head1；RGROUP_TRANSPLANT 依赖 MOLLAMA 产物做 head2/3/4

PubChem / ChemSpider 来源缓存不按时间自动过期，只能显式使用 --force 刷新。
MoLlama 生成缓存由 MOLLAMA_CACHE_DAYS 控制: 0 = 每次刷新; >0 = N 天内复用。
"""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _load_chemspider_api_key() -> str:
    """Read the optional ChemSpider credential without tracking it in Git."""
    env_value = os.environ.get("CHEMSPIDER_API_KEY", "").strip()
    if env_value:
        return env_value

    local_config = Path(__file__).with_name("config.local.toml")
    if not local_config.exists():
        return ""
    try:
        data = tomllib.loads(local_config.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RuntimeError(f"Invalid local ChemSpider configuration: {local_config}") from exc

    chemspider = data.get("chemspider", {})
    if not isinstance(chemspider, dict):
        raise RuntimeError("config.local.toml: [chemspider] must be a table")
    value = chemspider.get("api_key", "")
    return str(value).strip()


@dataclass
class Config:
    # ══════════════════════════════════════════════════════════════════════
    # 数据路径与格式
    # ══════════════════════════════════════════════════════════════════════

    # 原始训练数据 CSV 文件路径。器件代理标签在加载时从版本化桥接资产注入，
    # 不写回这个原始输入文件。
    CSV_PATH: str = "data/inputs/training_data.csv"
    TARGET_STATE_PATH: Optional[str] = None
    # CSV 文件编码 (带 BOM 的 UTF-8)
    CSV_ENCODING: str = "utf-8-sig"
    # CSV 中各列的列名
    SMILES_COL: str = "smiles"
    HEAD_COL: str = "head"                      # Head 类型: 1=铵, 2=脒, 3=胍, 4=双胍
    ID_COL: str = "ID"

    # 优化目标列名
    OBJ_COLS: List[str] = field(default_factory=lambda: [
        "Strength",       # 目标 1: 器件初始PCE相对REF提升的校正代理 (最大化)
        "Stability_AUC",  # 目标 2: 器件相对REF归一化AUC的校正代理 (最大化)
    ])
    # 优化方向: "maximize" 或 "minimize"
    OBJ_DIRECTIONS: Dict[str, str] = field(default_factory=lambda: {
        "Strength": "maximize",
        "Stability_AUC": "maximize",
    })
    # 目标资产、模型目录和预测列的稳定短名称。不要用旧gain/retention命名。
    TARGET_KEYS: List[str] = field(default_factory=lambda: ["strength", "stability"])
    # Head 类型映射
    HEAD_MAP: Dict[int, str] = field(default_factory=lambda: {
        1: "ammonium",           # 铵盐
        2: "amidinium",          # 脒盐
        3: "guanidinium",        # 胍盐
        4: "biguanidinium",      # 双胍盐
    })

    # ══════════════════════════════════════════════════════════════════════
    # Head SMARTS 模式 (用于分子分类和子结构搜索)
    # ══════════════════════════════════════════════════════════════════════

    HEAD_SMARTS: Dict[int, str] = field(default_factory=lambda: {
        1: "[$([N+;X4;!$([N+]-[!#6]);$([N+]-[#6])]),"
           "$([N+;H0;D3](=[#6])([#6])[#6]),"
           "$([NH2+;D1]=[#6]),"
           "$([n+])]",                                # 铵盐、亚胺鎓和芳香 N 正离子
        2: "[N+;!H0;!a]~[C](~[N])",                   # 脒盐: 含 H 的正氮与 C-N 中心相连，覆盖取代共振式
        3: "[N;+1;!a]~C(~[N])~[N]",                  # 胍盐；芳香 N+ 保持 head1
        4: "N~C(~N)~N~C(~N)~N",                    # 双胍盐骨架 (~ 表示任意键型,涵盖所有共振式)
    })

    # PubChem 子结构搜索用最小 SMILES (阳离子形式)
    HEAD_SUBSTRUCTURE_SMILES: Dict[int, str] = field(default_factory=lambda: {
        1: "[NH4+]",                                  # 铵
        2: "[NH2+]=CN",                               # 甲脒
        3: "NC(=[NH2+])N",                            # 胍
        4: "N=C(N)NC(=[NH2+])N",                      # 双胍 (形式 1)
    })

    # 补充子结构查询 (覆盖多质子化位点及 N-取代变体)
    HEAD_SUBSTRUCTURE_SMILES_EXTRA: Dict[int, List[str]] = field(default_factory=lambda: {
        1: [
            "[N+](C)(C)(C)C",                          # C-only 季铵
            "C=[N+](C)C",                              # 不可逆 C-only 亚胺鎓
            "C=[NH2+]",                                # 可逆亚胺鎓
            "C[n+]1ccccc1",                            # N-取代吡啶鎓
            "[nH+]1ccccc1",                            # 质子化吡啶
        ],
        2: [
            "CC(=[NH2+])N",                            # 乙脒 (甲基在 C 上)
            "c1ccccc1C(=[NH2+])N",                     # 苯甲脒 (苯基在 C 上)
            "C1CCCCC1C(=[NH2+])N",                     # 环己基甲脒
            "CC(C)C(=[NH2+])N",                        # 异丁脒
            "CCCC(=[NH2+])N",                          # 丁脒
        ],
        3: [
            "CNC(=[NH2+])N",                           # N-甲基胍
            "CCNC(=[NH2+])N",                          # N-乙基胍
            "NC(=[NH2+])NC",                           # N'-甲基胍
            "c1ccccc1NC(=[NH2+])N",                    # N-苯基胍
            "CC(C)NC(=[NH2+])N",                       # N-异丙基胍
            "NC(=[NH2+])Nc1ccccc1",                    # N'-苯基胍
            "NC(=[NH2+])NCC",                          # N'-乙基胍
        ],
        4: [
            "[NH2+]=C(N)NC(=N)N",                    # 双胍 (形式 2, 电荷在另一 C 上)
            "NC(=N)NC(=[NH2+])N",                     # 双胍 (形式 3, 另一共振式)
            # ── N-取代双胍阳离子 ──
            "CNC(=[NH2+])NC(=N)N",                    # N-甲基
            "CCNC(=[NH2+])NC(=N)N",                   # N-乙基
            "NC(=[NH2+])NC(=N)NC",                    # N'-甲基
            "NC(=[NH2+])NC(=N)NCC",                   # N'-乙基
            "NC(=[NH2+])N(C)C(=N)N",                   # N''-甲基
            "CCCNC(=[NH2+])NC(=N)N",                   # N-丙基
        ],
    })

    # 中性形式子结构查询 (填补阳离子查询遗漏的分子)
    HEAD_SUBSTRUCTURE_NEUTRAL_SMILES: Dict[int, List[str]] = field(default_factory=lambda: {
        1: ["[NH2]C"],                                # 伯胺
        2: [
            "N=C(N)",                                  # 甲脒 (中性)
            "CC(=N)N",                                 # 乙脒 (中性, 甲基在 C 上)
            "c1ccccc1C(=N)N",                          # 苯甲脒 (中性)
            "CCC(=N)N",                                # 丙脒 (中性)
            "CC(C)C(=N)N",                             # 异丁脒 (中性)
            "C1CCCCC1C(=N)N",                          # 环己基甲脒 (中性)
        ],
        3: [
            "NC(=N)N",                                 # 胍 (中性)
            "CNC(=N)N",                                # N-甲基胍 (中性)
            "CCNC(=N)N",                               # N-乙基胍 (中性)
            "NC(=N)NC",                                # N'-甲基胍 (中性)
            "NC(=N)Nc1ccccc1",                         # N'-苯基胍 (中性)
            "C1CC1NC(=N)N",                            # N-环丙基胍 (中性)
            "NC(=N)NCC",                               # N'-乙基胍 (中性)
            "CC(C)NC(=N)N",                            # N-异丙基胍 (中性)
        ],
        4: [
            "NC(=N)NC(=N)N",                           # 中性双胍 (形式 1)
            "N=C(N)NC(=N)N",                           # 中性双胍 (形式 2)
            "NC(=N)NC(N)=N",                           # 中性双胍 (形式 3)
            "NC(N)=NC(=N)N",                           # 中性双胍 (形式 4)
            # ── N-取代中性双胍 ──
            "CNC(=N)NC(=N)N",                          # N-甲基
            "CN(C)C(=N)NC(=N)N",                       # N,N-二甲基 (二甲双胍)
            "CCNC(=N)NC(=N)N",                         # N-乙基
            "NC(=N)NC(=N)NC",                          # N'-甲基
            "NC(=N)N(C)C(=N)N",                        # N''-甲基
            "CCCNC(=N)NC(=N)N",                        # N-丙基
            "C=CCNC(=N)NC(=N)N",                       # N-烯丙基
            "CCCCNC(=N)NC(=N)N",                        # N-丁基
        ],
    })

    # ══════════════════════════════════════════════════════════════════════
    # 输出路径
    # ══════════════════════════════════════════════════════════════════════

    # run_pipeline 默认输出根目录。相对路径会按 pool_bo/ 项目根目录解析。
    OUTPUT_ROOT: str = "outputs/predictions"

    # ══════════════════════════════════════════════════════════════════════
    # 特征提取与预处理
    # ══════════════════════════════════════════════════════════════════════

    # 缺失率阈值: 仅由保存的 adaptive-PCA 预处理合同拟合。
    MISSING_THRESH: float = 0.20
    # 低方差阈值: 方差低于此值的列被丢弃, 用于消除近常量描述符。
    LOW_VARIANCE_THRESH: float = 1e-6
    # Pool prediction measures missingness only in saved PCA input features.
    # Rows at or below this fraction are imputed by the fold-fitted median.
    PREDICTION_MAX_REQUIRED_FEATURE_MISSING: float = 0.20
    # Strict-OOF model-scale spans allowed before a numerical prediction is
    # excluded from ranking and plotting as an overflow safeguard.
    PREDICTION_NUMERIC_GUARD_SPANS: float = 10.0
    # Mordred 使用有界进程池；每个进程内部限制为单线程，避免 BLAS/RDKit 过度订阅。
    MORDRED_PROCESS_WORKERS: int = 12
    # RDKit supplementary 使用有界线程池。RDKit 的 C++ 热点可释放 GIL。
    FEATURE_N_JOBS: int = 8
    # 已有 xTB cache 时，RDKit supplementary 特征达到此分子数后按 FEATURE_N_JOBS 分块线程并行。
    # 未缓存分子保持串行，避免在此路径并发启动 xTB/AIMNet2。
    SUPPLEMENTARY_PARALLEL_MIN_BATCH: int = 128
    # 单分子 pickle 导入 SQLite，以及批量编解码时的线程数。
    DESCRIPTOR_CACHE_IO_WORKERS: int = 8
    # 是否缓存单分子的原始描述符行 (Mordred/RDKit supplementary/xTB-derived)。
    # v3 使用稳定槽位：DFT 校正不参与键，raw 量化内容变化原位覆盖 supplementary。
    # 缓存命中后仍由当前保存的 adaptive-PCA 合同执行预处理。
    FEATURE_CACHE_ENABLED: bool = True

    # ══════════════════════════════════════════════════════════════════════
    # Pareto 推荐
    # ══════════════════════════════════════════════════════════════════════

    # 稳健型按 mean - K * sigma 划分 Pareto 层。
    PARETO_SIGMA_K: float = 1.0
    # optimistic objective: mean + K * sigma (用于探索参考)
    PARETO_EXPLORE_K: float = 0.25
    # 商业库和虚拟库各自将名额平分给稳健型和探索型。
    # 每组从前 N 个 Pareto 层中选择，候选不足时报告缺额。
    RECOMMENDATION_MAX_PARETO_LAYER: int = 3
    # 每个来源库、每个风险层保存的备用候选数量。
    RECOMMENDATION_RESERVE_PER_TIER: int = 6
    # 同一来源库正式推荐中的 Morgan 指纹最大 Tanimoto 相似度。
    RECOMMENDATION_MAX_TANIMOTO: float = 0.85

    # ══════════════════════════════════════════════════════════════════════
    # AIMNet2 神经网络势 (GPU 加速构象预弛豫)
    # ══════════════════════════════════════════════════════════════════════

    USE_AIMNET2: bool = True                  # 是否启用 AIMNet2 神经网络势用于构象预筛/弛豫
    AIMNET2_DEVICE: str = "cuda"              # AIMNet2 计算设备: "cuda" 或 "cpu"

    # ══════════════════════════════════════════════════════════════════════
    # 构象搜索 (ETKDG + AIMNet2 能量预筛 + 聚类)
    # ══════════════════════════════════════════════════════════════════════

    # ETKDG 初始构象总数 (分散到多个 seed)。主要影响构象覆盖和耗时。
    CONFORMER_SEARCH_N: int = 1000
    # 多 seed 列表 (不同随机起点覆盖构象空间)
    CONFORMER_SEEDS: List[int] = field(default_factory=lambda: [42, 142, 242, 342])
    # ETKDG 内部线程数: 0 = 让 RDKit 使用可用线程。只影响速度, 不降低构象搜索精度。
    CONFORMER_ETKDG_NUM_THREADS: int = 0
    # ETKDG 单个 seed 的超时秒数; 0 = 禁用。RDKit 版本不支持 timeout 时自动忽略。
    CONFORMER_ETKDG_TIMEOUT_PER_SEED: int = 180
    # 是否枚举 head 3/4 共轭体系的二面角翻转
    ENUMERATE_HEAD_TORSIONS: bool = True
    # 是否枚举所有 C-N 键的转动异构体 (±180°, ±90°)
    ENUMERATE_CN_ROTAMERS: bool = True
    # C-N 转动角度 (度)
    CN_ROTAMER_ANGLES: List[float] = field(default_factory=lambda: [180, 90])
    # C-N 旋转异构体枚举: 仅从 AIMNet2 能量最低的前 K 个构象出发枚举。
    # 调低可加速, 但可能漏掉重要 C-N 扭转构象。
    CN_ROTAMER_ENUMERATE_FROM_TOP: int = 100
    # 枚举出的新构象中，保留 AIMNet2 能量最低的数量 = n_screen × 此倍数
    CN_ROTAMER_ENUMERATED_KEEP_MULT: int = 10
    # AIMNet2 能量预筛: 保留能量最低的比例 (1.0 = 全部保留)
    AIMNET2_PRE_SCREEN_RATIO: float = 1.0
    # AIMNet2 批推理分块大小 (构象数/块), 0=不分块。显存不足时调低。
    AIMNET2_BATCH_CHUNK_SIZE: int = 1200
    # RMSD 构象聚类阈值 (Å), 0 = 禁用
    CONFORMER_RMSD_DEDUP: float = 0.3
    # TFD 扭转指纹阈值, 0 = 禁用
    CONFORMER_TFD_THRESH: float = 0.1
    # AIMNet2 快速弛豫最大步数 (仅消除空间冲突, 不做全优化)
    AIMNET2_RELAX_STEPS: int = 100
    # AIMNet2 快速弛豫力收敛判据 (宽松, 不追求高精度)
    AIMNET2_RELAX_FMAX: float = 0.05

    # ══════════════════════════════════════════════════════════════════════
    # Multiwfn 波函数分析 (自动检测 Linux/Windows 二进制)
    # ══════════════════════════════════════════════════════════════════════

    # Multiwfn 二进制路径 (可通过环境变量 MULTIWFN_EXE 覆盖)
    # 自动检测顺序: ~/bin/Multiwfn (Linux) → ~/Multiwfn → /usr/local/bin/Multiwfn
    # 机器专属路径统一由 paths.py 和环境变量解析
    MULTIWFN_EXE: str = ""
    # xTB 单原子参考文件目录 (用于 Hirshfeld 体积/极化率计算)
    XTB_ATOM_REFS_DIR: str = ""               # 运行时自动设置

    # ══════════════════════════════════════════════════════════════════════
    # xTB GFN2 电子性质 (半经验量子化学)
    # ══════════════════════════════════════════════════════════════════════

    # 是否启用 xTB 性质计算
    USE_XTB_PROPERTIES: bool = True
    # xTB 方法: "gfn2" (推荐) 或 "gfn1"
    XTB_METHOD: str = "gfn2"
    # xTB 单进程并行线程数。总线程约为 XTB_N_CORES * XTB_PARALLEL_WORKERS。
    XTB_N_CORES: int = 7
    # xTB 优化并行工作数 (ThreadPoolExecutor, 每个子进程使用 XTB_N_CORES 线程)。
    XTB_PARALLEL_WORKERS: int = 4
    # xTB SP 预筛后进入 vtight 全优化的构象数。越大越稳, 但耗时近似线性增加。
    XTB_SCREEN_TOP_K: int = 8
    # 是否启用 xTB→DFT 校准
    USE_XTB_CALIBRATION: bool = True
    # 校准参数文件路径 (运行时从 data/state/calibration/ 自动加载)
    XTB_CALIBRATION_PATH: str = ""

    # ══════════════════════════════════════════════════════════════════════
    # 虚拟分子库 (PubChem + ChemSpider + Fragment + MoLlama)
    # ══════════════════════════════════════════════════════════════════════

    # PubChem 子结构搜索: 每个 head 类型最大结果数
    PUBCHEM_MAX_PER_HEAD: int = 5000
    # ChemSpider RSC API 密钥。优先环境变量，其次为未跟踪 config.local.toml。
    CHEMSPIDER_API_KEY: str = field(default_factory=_load_chemspider_api_key)
    # ChemSpider 每个 head 最大分子数
    CHEMSPIDER_MAX_PER_HEAD: int = 5000
    # ChemSpider 搜索用中性 SMARTS (ChemSpider 存储游离碱形式)
    CHEMSPIDER_SEARCH_SMARTS: Dict[int, str] = field(default_factory=lambda: {
        1: "[NX3;H2,H3;!$(NC=O)]",              # 伯/仲胺, 排除酰胺
        2: "N=C(N)",                              # 脒核心 (中性)
        3: "NC(=N)N",                             # 胍核心 (中性)
        4: "[NX3]~C(~[NX3])~[NX3]~C(~[NX3])~[NX3]",     # 双胍核心 (中性, 任意键型)
    })
    # 分子量范围 (Da)
    MW_MIN: float = 50.0
    MW_MAX: float = 600.0
    # 最终候选结构门使用有界进程池，按输入顺序合并结果以保证审计可复现。
    FINAL_STRUCTURE_VALIDATION_WORKERS: int = 12
    FINAL_STRUCTURE_VALIDATION_PARALLEL_MIN_BATCH: int = 256
    # 最大 N+ 原子数 (1 = 单盐, 3 = 至多三盐)
    MAX_N_PLUS: int = 1
    # Fragment 拼接库: 每 head 目标生成数 (按头分别设置, head4 较少故加大)
    GENERATED_MAX_PER_HEAD: Dict[int, int] = field(default_factory=lambda: {
        1: 200,    # 铵
        2: 300,    # 脒
        3: 1000,   # 胍 (加大拼接量以平衡训练集)
        4: 2000,   # 双胍 (稀少, 进一步加大拼接量)
    })
    # 是否过滤 PubChem 中的非目标反离子 (只保留 Cl⁻/Br⁻/I⁻)
    FILTER_PUBCHEM_COUNTERION: bool = True
    # Fragment 间隔基团长度 (C 原子数)
    FRAGMENT_SPACER_LENGTHS: List[int] = field(default_factory=lambda: [0, 1, 2, 3])

    # ══════════════════════════════════════════════════════════════════════
    # MoLlama (NExT-Mol) LoRA 微调分子生成
    #
    # 对预训练 MoLlama 模型进行 LoRA 微调，用 PubChem/ChemSpider SMILES
    # 训练，生成与头型匹配的新颖有机阳离子结构。
    # ══════════════════════════════════════════════════════════════════════

    # 是否启用 MoLlama 生成
    MOLLAMA_ENABLED: bool = True
    # 是否将 Fragment 拼接库分子加入 MoLlama 训练集 (扩充训练数据多样性)
    MOLLAMA_USE_FRAGMENTS: bool = True
    # HuggingFace 模型 ID
    MOLLAMA_MODEL_NAME: str = "acharkq/MoLlama"
    # LoRA 适配器路径 (运行时自动设置)
    MOLLAMA_ADAPTER_PATH: str = ""
    # Active production adapter trained on the cleaned corpus.
    MOLLAMA_ADAPTER_NAME: str = "mollama_lora_adapter"
    MOLLAMA_MODEL_VERSION: str = "production"
    # LoRA 秩 (4-16, 越低越不容易过拟合)
    MOLLAMA_LORA_R: int = 16
    # LoRA 缩放因子
    MOLLAMA_LORA_ALPHA: int = 32
    # LoRA dropout 正则化
    MOLLAMA_LORA_DROPOUT: float = 0.1
    # LoRA 目标模块 (Transformer 中哪些层应用适配器, 含 MLP 层可增强学习能力)
    MOLLAMA_LORA_TARGET_MODULES: List[str] = field(default_factory=lambda: [
        "q_proj", "v_proj", "k_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    # 学习率
    MOLLAMA_LR: float = 3e-4
    # 训练轮数 (~3500 分子时 3-5 轮即可)
    MOLLAMA_EPOCHS: int = 5
    # 梯度累积步数
    MOLLAMA_GRAD_ACCUM: int = 4
    # SELFIES 最大 token 长度
    MOLLAMA_MAX_SEQ_LENGTH: int = 256
    # 生成温度 (>1 增加多样性, <1 更保守)
    MOLLAMA_TEMPERATURE: float = 1.0
    # 虚拟库总目标数。以当前有效的 PubChem、ChemSpider、片段库作为基础，
    # 将缺口向上均分为四个 head 的生成配额。
    POOL_TARGET_TOTAL: int = 20000
    # MoLlama 仅生成铵盐 (head1)。R-group 由 rgroup_transplant.py 移植到 head2/3/4。
    # MoLlama 生成缓存有效期 (天), 0 = 每次刷新
    MOLLAMA_CACHE_DAYS: int = 60

    # ══════════════════════════════════════════════════════════════════════
    # R-group 移植 (从 MoLlama head1 R-group 组装 head2/3/4)
    #
    # MoLlama 生成的铵盐分子中提取 R-group 取代基，通过模板替换组装
    # 脒/胍/双胍阳离子。不需新模型训练。
    # ══════════════════════════════════════════════════════════════════════

    # 是否启用 R-group 移植
    RGROUP_TRANSPLANT_ENABLED: bool = True
    # R-group 片段最大 MW (Da), 替换 [*]→H 后计算
    RGROUP_MAX_MW: float = 300.0
    # 双位点模板最大 R1×R2 组合采样数 (防止 N² 爆炸)
    RGROUP_MAX_PAIR_SAMPLES: int = 20000

    # ══════════════════════════════════════════════════════════════════════
    # Head 核心模板 (dummy atom [*] 表示取代基接入点)
    # ══════════════════════════════════════════════════════════════════════

    HEAD_CORE_TEMPLATES: Dict[int, str] = field(default_factory=lambda: {
        1: "[*][NH3+]",                              # 铵: R-NH3+
        2: "[NH2+]=C([*])N",                         # 脒: R 在中心 C 上
        3: "[*]NC(=[NH2+])N",                        # 胍: R 在一个 N 上
        4: "[*]NC(=[NH2+])NC(=N)N",                  # 双胍: R 在 N1 上
    })

    # 补充模板 (覆盖多质子化位点 + 多位点取代)
    HEAD_CORE_TEMPLATES_EXTRA: Dict[int, List[str]] = field(default_factory=lambda: {
        2: [
            "[NH2+]=CN[*]",                            # 脒: R 在末端 N 上
        ],
        3: [
            "NC(=[NH2+])N[*]",                         # 胍: R 在 N3 (另一末端 N) 上
            "[*]NC(=[NH2+])N[*]",                      # 胍: R 在 N1 + N3 双取代
        ],
        4: [
            "[*]NC(=N)NC(=[NH2+])N",                 # 双胍: 电荷在另一 C 上, N1 取代
            # ── 不同取代位点 (单取代) ──
            "NC(=[NH2+])N([*])C(=N)N",               # N3 (中间 N) 取代
            "NC(=[NH2+])NC(=N)N[*]",                 # N5 (末端 N) 取代
            # ── 对称双取代 ──
            "[*]NC(=[NH2+])N([*])C(=N)N",            # N1 + N3 双取代
            "[*]NC(=[NH2+])NC(=N)N[*]",              # N1 + N5 双取代
        ],
    })

    # ══════════════════════════════════════════════════════════════════════
    # R 基团片段库 (Fragment 拼接用)
    #
    # 分类: 直链烷基 / 支链烷基 / 环烷基 / 芳基 / 取代芳基 / 功能化烷基
    # ══════════════════════════════════════════════════════════════════════

    R_GROUPS: Dict[str, List[str]] = field(default_factory=lambda: {
        # ── 直链烷基 ──
        "alkyl_linear":  ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC",
                          "CCCCCCC", "CCCCCCCC", "CCCCCCCCC", "CCCCCCCCCC",
                          "CCCCCCCCCCC", "CCCCCCCCCCCC"],
        # ── 支链烷基 ──
        "alkyl_branched": ["CC(C)", "CC(C)C", "C(C)(C)C", "CC(C)CC",
                           "CCC(C)C", "CC(C)(C)CC", "CC(C)CCC",
                           "CC(C)(C)CCC", "CCC(C)CC", "CCC(C)(C)C",
                           "CCC(CC)CC", "CC(CC)CC"],
        # ── 环烷基 ──
        "cycloalkyl":    ["C1CC1", "C1CCC1", "C1CCCC1", "C1CCCCC1",
                          "CC1CC1", "CC1CCC1", "CC1CCCC1",
                          "CC1CCCCC1", "CCC1CCCC1", "CCC1CCCCC1",
                          "CCCC1CCCC1"],
        # ── 苯基/苄基/苯乙基 ──
        "aryl_phenyl":   ["c1ccccc1",
                          "Cc1ccccc1",
                          "CCc1ccccc1",
                          "CCCc1ccccc1",
                          "CCCCc1ccccc1",
                          "CCCCCc1ccccc1"],
        # ── 取代芳基 (卤素、羟基、甲氧基、氰基等) ──
        "aryl_substituted": [
            "c1ccc(F)cc1", "c1ccc(Cl)cc1", "c1ccc(Br)cc1", "c1ccc(I)cc1",
            "c1ccc(O)cc1", "c1ccc(OC)cc1", "c1ccc(C(F)(F)F)cc1", "c1ccc(C#N)cc1",
            "c1ccc(C(=O)O)cc1", "c1ccc(C)cc1",
            "c1ccc(S(=O)(=O)F)cc1", "c1ccc(SC)cc1",
            "c1ccc(OC(F)(F)F)cc1", "c1ccc(C(=O)N)cc1",
            "c1cccc(F)c1", "c1cccc(OC)c1", "c1cccc(C(F)(F)F)c1",
            "c1cccc(C#N)c1", "c1cccc(O)c1", "c1cccc(Br)c1",
            "c1cc(F)ccc1F", "c1cc(F)cc(OC)c1",
            "c1cc(Cl)cc(Cl)c1", "c1ccc(CC)cc1",
            "c1ccc(OC(F)F)cc1", "c1ccc(S(C)(=O)=O)cc1",
        ],
        # ── 功能化烷基 (羟基、氟代、氰基、羧基等) ──
        "functional_alkyl": [
            "CCO", "CCCO", "CCCCO", "CCCCCO",
            "CCF", "CCCF", "CCCCF",
            "C(F)(F)F", "CC(F)(F)F", "CCC(F)(F)F", "CCCC(F)(F)F",
            "C#N", "CC#N", "CCC#N", "CCCC#N",
            "CC(=O)O", "CCC(=O)O", "CCCC(=O)O", "CCCCC(=O)O",
            "CC(=O)N", "CCC(=O)N", "CCCC(=O)N",
            "CCS", "CCCS", "CCCCS",
            "CCOC", "CCCOC", "CCCCOC",
            "CCS(=O)(=O)F",
            "COC(F)(F)F",
            "CS(=O)(=O)N",
            "CCCCS(=O)(=O)F",
            "CC=C", "CCC=C", "CCCC=C",
            "CC#C", "CCC#C",
        ],
    })

    # ══════════════════════════════════════════════════════════════════════
    # Head4 (双胍盐) 专属 R 基团库 — 避免质子转移位点 (无 COOH/SO3H/酚 OH)
    #
    # 双胍盐带 N+ 电荷, 通用 R-group 中羧酸/磺酸等会质子转移导致验证失败。
    # 此库专为双胍盐设计, 覆盖已知药物取代模式 (二甲双胍/氯胍/氯己定等)。
    # ══════════════════════════════════════════════════════════════════════

    R_GROUPS_BIGUANIDE: Dict[str, List[str]] = field(default_factory=lambda: {
        # ── 小烷基 ──
        "bg_small_alkyl":      ["C", "CC"],
        # ── 支链烷基 ──
        "bg_branched_alkyl":   ["CC(C)", "C(C)C", "C(C)(C)C", "CC(C)C",
                                 "CC(C)(C)CC", "CC(C)CC", "CCC(C)C"],
        # ── 环烷基 ──
        "bg_cycloalkyl":       ["C1CC1", "C1CCC1", "C1CCCC1",
                                 "CC1CC1", "CC1CCC1", "CC1CCCC1"],
        # ── 苄基/苯乙基 linker ──
        "bg_aryl_linker":      ["Cc1ccccc1", "CCc1ccccc1",
                                 "CCc1ccc(Cl)cc1", "CCc1ccc(F)cc1",
                                 "CCc1ccc(C(F)(F)F)cc1", "CCc1ccc(OC)cc1"],
        # ── 氟代 ──
        "bg_fluoro":           ["C(F)(F)F", "CC(F)(F)F", "C(F)F"],
        # ── 氰基 ──
        "bg_cyano":            ["C#N", "CC#N"],
        # ── 醚 ──
        "bg_ether":            ["COC", "CCOC"],
        # ── 砜 ──
        "bg_sulfone":          ["S(=O)(=O)C", "CCS(=O)(=O)C"],
        # ── 二甲胺基 ──
        "bg_amino":            ["N(C)C", "N(CC)CC", "CCN", "CCCN",
                                  "C1CCNCC1", "C1COCCN1"],
        # ── 延长烷基 ──
        "bg_extended_alkyl":   ["CCC", "CCCC", "CCCCC", "CCCCCC",
                                  "CCC(C)C", "CC(C)CCC"],
        # ── 环烷基扩展 ──
        "bg_extended_cyclo":   ["C1CCCCC1", "CC1CCCCC1",
                                  "CCC1CCCC1", "CCCC1CCCC1"],
        # ── 氟代扩展 ──
        "bg_extended_fluoro":  ["CCC(F)(F)F", "C(F)(F)CF",
                                  "CC(F)(F)CC", "CC(F)F"],
        # ── 氰基/醚扩展 ──
        "bg_extended_polar":   ["CCC#N", "CCCOC", "CCS",
                                  "CCO", "CCCO"],
        # ── 芳基 linker 扩展 ──
        "bg_extended_aryl":    ["CCCc1ccccc1", "CCc1ccc(Br)cc1",
                                  "CCc1ccc(O)cc1", "CCc1ccc(C#N)cc1",
                                  "CCc1cccc(F)c1", "CCc1ccc(CC)cc1",
                                  "CCc1ccc(C(=O)N)cc1"],
        # ── 其他极性基团 ──
        "bg_misc":             ["CC(=O)N", "CCC(=O)N",
                                  "CS(=O)(=O)N", "CCS(=O)(=O)N",
                                  "CC(=O)OC", "CCC(=O)OC",
                                  "CC(N)=O", "CCC(N)=O",
                                  "CCOC(=O)", "CCCOC(=O)",
                                  "CCSC", "CC(C)OC",
                                  "CC(=O)CC", "CCC(=O)CC"],
    })

    # ══════════════════════════════════════════════════════════════════════
    # Head3 (胍盐) 专属 R 基团库
    #
    # 胍阳离子骨架 N-C(=NH2+)N 不会发生羧酸/磺酸/酚 OH 的质子转移,
    # 因此 R 基团选择更自由, 覆盖芳酸、磺酸、酚、杂环等药化常用片段。
    # ══════════════════════════════════════════════════════════════════════

    R_GROUPS_GUANIDINIUM: Dict[str, List[str]] = field(default_factory=lambda: {
        # ── 小烷基 ──
        "gn_small_alkyl":        ["C", "CC", "CCC", "CCCC"],
        # ── 支链烷基 ──
        "gn_branched_alkyl":     ["CC(C)", "C(C)C", "C(C)(C)C", "CC(C)C",
                                   "CC(C)CC", "CCC(C)C", "CC(C)(C)CC",
                                   "CC(C)CCC"],
        # ── 环烷基 ──
        "gn_cycloalkyl":         ["C1CC1", "C1CCC1", "C1CCCC1", "C1CCCCC1",
                                   "CC1CC1", "CC1CCC1", "CC1CCCC1"],
        # ── 苄基/苯乙基 linker ──
        "gn_aryl_linker":        ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1",
                                   "CCc1ccc(F)cc1", "CCc1ccc(Cl)cc1",
                                   "CCc1ccc(OC)cc1", "CCc1ccc(C(F)(F)F)cc1",
                                   "CCc1ccc(O)cc1"],
        # ── 氟代 ──
        "gn_fluoro":             ["C(F)(F)F", "CC(F)(F)F", "C(F)F",
                                   "CCF", "CCCF", "C(F)(F)CF"],
        # ── 氰基 ──
        "gn_cyano":              ["C#N", "CC#N", "CCC#N"],
        # ── 醚 ──
        "gn_ether":              ["COC", "CCOC", "CCCOC", "COCCOC"],
        # ── 砜/磺酰胺 ──
        "gn_sulfone":            ["S(=O)(=O)C", "CCS(=O)(=O)C",
                                   "CS(=O)(=O)N", "CCS(=O)(=O)N"],
        # ── 羟基 ──
        "gn_hydroxy":            ["CCO", "CCCO", "CCCCO", "CC(O)CO"],
        # ── 羧基 (胍不会质子转移) ──
        "gn_carboxyl":           ["CC(=O)O", "CCC(=O)O", "CCCC(=O)O"],
        # ── 酰胺 ──
        "gn_amide":              ["CC(=O)N", "CCC(=O)N"],
        # ── 氨基 ──
        "gn_amino":              ["N(C)C", "N(CC)CC", "CCN"],
        # ── 芳基 (直接连接) ──
        "gn_aryl_direct":        ["c1ccccc1", "c1ccc(F)cc1", "c1ccc(Cl)cc1",
                                   "c1ccc(Br)cc1", "c1ccc(O)cc1",
                                   "c1ccc(OC)cc1", "c1ccc(C(F)(F)F)cc1",
                                   "c1ccc(C#N)cc1", "c1ccc(C(=O)O)cc1",
                                   "c1ccc(S(=O)(=O)O)cc1", "c1ccc(C)cc1",
                                   "c1cccc(F)c1", "c1cccc(O)c1"],
        # ── 烯基/炔基 ──
        "gn_alkenyl":            ["CC=C", "CCC=C", "CC=CC",
                                   "CC#C", "CCC#C"],
        # ── 杂环 ──
        "gn_heterocycle":        ["C1CCNCC1", "C1COCCN1",
                                   "c1ccncc1", "c1cnccn1",
                                   "C1CN1", "C1COC1"],
    })

    # ══════════════════════════════════════════════════════════════════════
    # 绘图参数
    # ══════════════════════════════════════════════════════════════════════

    PLOT_DPI: int = 300                        # 图片分辨率
    PLOT_FEAT_IMP_TOP_N: int = 20               # 特征重要性图中显示多少个
    TRAIN_COLOR: str = "steelblue"              # 训练集颜色
    TEST_COLOR: str = "coral"                   # 测试集颜色
    TRAIN_ALPHA: float = 0.6                    # 训练点透明度
    TEST_ALPHA: float = 0.8                     # 测试点透明度
    SCATTER_SIZE: int = 50                      # 散点大小
    RANDOM_STATE: int = 42                      # 全局随机种子

    # Active predictive path: PCA dimension is selected inside each fold from the
    # fixed 1..cap grid. This is a safety cap, not a fixed descriptor count.
    PCA_MAX_COMPONENTS: int = 20
    PCA_SELECTION_FOLDS: int = 4
    PCA_SELECTION_REPEATS: int = 3
    # Fixed repeated KFold validation. The 50 seeds are the formal production
    # protocol; smoke tests may override this value from the CLI.
    PCA_OUTER_FOLDS: int = 5
    PCA_OUTER_REPEATS: int = 50
    PCA_INNER_FOLDS: int = 3
    PCA_INNER_REPEATS: int = 1
    # A family is deployed directly only when it has an overwhelming repeat-
    # level consensus.  Each outer repeat contributes at most one unique modal
    # family vote; tied repeats abstain.  Otherwise deployment uses the simple
    # R2-guarded fallback below instead of treating a fragmented plurality as
    # evidence of superiority.
    DEPLOYMENT_OUTER_FAMILY_SUPPORT: float = 0.60
    DEPLOYMENT_OUTER_FAMILY_MARGIN: float = 0.15
    # A modal q must have this much support inside the selected family.  If it
    # does not, choose only among q values observed in a meaningful fraction of
    # outer folds, using the full fixed-seed candidate trace as a tiebreaker.
    DEPLOYMENT_OUTER_Q_SUPPORT: float = 0.30
    DEPLOYMENT_OUTER_Q_CANDIDATE_SUPPORT: float = 0.10
    # Numerical predictions remain essential for BO.  No deployment fallback
    # may trade away quantitative value for rank alone.  When outer families do
    # not reach consensus, the default retains a narrow R2/Spearman-noninferior
    # set and chooses the least compressed prediction scale.
    DEPLOYMENT_MIN_R2: float = 0.03
    DEPLOYMENT_MIN_SPEARMAN: float = 0.20
    DEPLOYMENT_MIN_STD_RATIO: float = 0.25
    DEPLOYMENT_R2_NONINFERIOR_MARGIN: float = 0.01
    DEPLOYMENT_SPEARMAN_NONINFERIOR_MARGIN: float = 0.02
    # Deployment means must remain useful for BO, not merely retain a positive
    # cross-validation score.  Every candidate is audited on the unlabeled
    # prediction pool in bins normalized by the measured target standard
    # deviation.  A plateaued candidate is skipped in favor of the next
    # near-optimal strict-OOF candidate; if none pass, no recommendation run is
    # published.
    PREDICTION_DIVERSITY_BIN_WIDTH_TARGET_STD: float = 0.02
    PREDICTION_DIVERSITY_MAX_BIN_SHARE: float = 0.10
    PREDICTION_DIVERSITY_MAX_BIN_SHARE_STABILITY: float = 0.10
    PREDICTION_DIVERSITY_MIN_DISTINCT_BINS: int = 10
    PREDICTION_DIVERSITY_MIN_ROWS: int = 200
    DEPLOYMENT_DIVERSITY_FALLBACK_LIMIT: int = 4
    DEPLOYMENT_DIVERSITY_R2_NONINFERIOR_MARGIN: float = 0.02
    DEPLOYMENT_DIVERSITY_SPEARMAN_NONINFERIOR_MARGIN: float = 0.02
    # Current model-family committees. Ridge/PLS are deterministic and therefore
    # intentionally small; LGBM receives 50 fixed stochastic members. Residual
    # GP families are evaluated as mean candidates; their native sigma is only
    # a diagnostic and never gates selection or deployment uncertainty.
    LINEAR_COMMITTEE_MEMBERS: int = 3
    LGBM_COMMITTEE_MEMBERS: int = 50
    LGBM_CV_COMMITTEE_MEMBERS: int = 5
    # One fixed blend remains one ordinary candidate: 75% LGBM keeps nonlinear
    # fit, while 25% Ridge can break tree plateaus and supplies an auditable
    # cross-family disagreement term. It receives no selection preference.
    LGBM_RIDGE_BLEND_WEIGHT: float = 0.75
    # Within a target, only independent LGBM committee members run concurrently.
    # Each member stays single-threaded to prevent oversubscription.
    LGBM_COMMITTEE_WORKERS: int = 8
    # Strength and Stability_AUC are independent.  Target-level concurrency is
    # used only when the outer-fold pool is disabled; production uses the latter
    # because it keeps more independent jobs available to the CPU.
    PCA_TARGET_WORKERS: int = 1
    # Number of independent strict-OOF outer-fold processes.  Every worker is
    # fold-isolated and single-threaded internally, so this is the primary CPU
    # parallel frontier.  Set to 1 for a serial parity/debug run.
    PCA_OUTER_FOLD_WORKERS: int = 12
    # A family may enter exploration if it improves the mean balanced score or
    # wins over the Ridge baseline in more than half of repeated seeds.
    EXPLORATION_MIN_SPEARMAN: float = 0.20
    EXPLORATION_MIN_STD_RATIO: float = 0.25
    # GP residual targets are normalized; this fixed noise is intentionally
    # comparable to their normalized variance so the GP smooths rather than
    # interpolates residuals on the 132-molecule calibration set.
    RESIDUAL_GP_SIGNAL_VARIANCE: float = 0.5
    RESIDUAL_GP_WHITE_NOISE: float = 1.0
    # The GP residual stage receives only cross-fitted Ridge-ensemble residuals.
    # It sees at most four PCA coordinates.  Its correction strength is chosen
    # only from this small, fixed positive set inside nested OOF selection.
    # The separate PCA-Ridge family is the explicit zero-correction baseline.
    RESIDUAL_GP_INNER_FOLDS: int = 3
    RESIDUAL_GP_MAX_COMPONENTS: int = 4
    RESIDUAL_GP_BLEND_CANDIDATES: Tuple[float, ...] = (0.25, 0.5)
    # GP candidates are independent inside a prepared validation fold.  This
    # is the per-target budget for serial target training.
    PCA_GP_CANDIDATE_WORKERS: int = 3
    # With two independent targets active, this is a shared total GP-candidate
    # budget, split evenly between target workers.  It keeps useful GP work
    # concurrent without enabling fold-level parallelism or oversubscription.
    PCA_TOTAL_GP_CANDIDATE_WORKERS: int = 8


# 默认配置实例 (可直接导入使用)
CFG = Config()
